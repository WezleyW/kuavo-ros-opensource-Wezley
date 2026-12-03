"""Fixed-denominator evaluation and lifecycle tests, without running a simulator."""
import io
import json
import math
import os
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_sort_box import EpisodeGate, hand_back_worker_outputs, parse_args, run_trials
from bimanual_grasp_data_repair.src.eval.checkpoints import describe_checkpoint, evaluation_directory, training_dataset
from bimanual_grasp_data_repair.src.eval.auto_eval import write_client_config
from bimanual_grasp_data_repair.src.eval import auto_eval
from bimanual_grasp_data_repair.src.eval.trials import MAX_ATTEMPTS, TrialUnavailable


class OutputDirectoryTests(unittest.TestCase):
    def test_permission_handoff_touches_only_this_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            historic_files = ('run_002/summary.json', 'notes.txt', 'round_0001/ros.log',
                              'round_0001/my-note', 'round_0002/ros.log', 'roscore.log')
            for name in historic_files:
                path = output/name
                path.parent.mkdir(exist_ok=True)
                path.touch(mode=0o600)
            def worker(attempt, seed, gui, gate, save_initial):
                for name in ('episode_scene.xml', 'ros.log', 'my-note'):
                    (attempt/name).touch(mode=0o600)
                return dict(status='success')
            written = set()
            with redirect_stdout(io.StringIO()):
                run_trials(parse_args(['--rounds','1']), output, Mock(), worker,
                           numbers=[1], written=written)
            hand_back_worker_outputs(written, os.getuid(), os.getgid())
            retry = output/'round_0001/retry_02'
            for path in (output/'summary.json', output/'round_0001/result.json',
                         retry/'episode_scene.xml', retry/'ros.log'):
                self.assertEqual(path.stat().st_mode & 0o777, 0o664)
            self.assertEqual(retry.stat().st_mode & 0o777, 0o775)
            for name in (*historic_files, 'round_0001/retry_02/my-note'):
                self.assertEqual((output/name).stat().st_mode & 0o777, 0o600)

    def test_workspace_uses_the_shared_bind_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            results = workspace/'selected results'
            results.mkdir()
            paths = auto_eval.SessionOutput(results, workspace, workspace)
            self.assertEqual(results, paths.worker)
            paths.sync_progress()
            paths.finish()
            self.assertEqual(list(results.iterdir()), [])

    def test_external_drive_preserves_prior_rounds_and_publishes_new_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)/'workspace'
            scratch = workspace/'scratch'
            scratch.mkdir(parents=True)
            results = Path(tmp)/'external output'
            first = results/'round_0001'
            (first/'retry_02').mkdir(parents=True)
            (first/'result.json').write_text('previous result')
            (first/'ros.log').write_text('historic log')
            (results/'letools.log').write_text('host log')
            (results/'summary.json').write_text('one round')

            paths = auto_eval.SessionOutput(results, workspace, scratch)
            self.assertEqual((paths.worker/'round_0001/result.json').read_text(), 'previous result')
            self.assertTrue((paths.worker/'round_0001/retry_02').is_dir())
            self.assertFalse((paths.worker/'round_0001/ros.log').exists())
            second = paths.worker/'round_0002'
            second.mkdir()
            (second/'result.json').write_text('second result')
            (paths.worker/'summary.json').write_text('two rounds')
            paths.sync_progress()
            self.assertEqual((results/'round_0002/result.json').read_text(), 'second result')
            self.assertEqual((results/'summary.json').read_text(), 'two rounds')
            (second/'ros.log').write_text('last output')
            paths.finish()
            self.assertEqual((results/'round_0002/ros.log').read_text(), 'last output')
            self.assertEqual((first/'ros.log').read_text(), 'historic log')
            self.assertEqual((results/'letools.log').read_text(), 'host log')


class GateTests(unittest.TestCase):
    def setUp(self):
        gate = object.__new__(EpisodeGate)
        gate.lock = threading.Lock()
        gate.client_seen = threading.Event()
        gate.start = threading.Event()
        gate.reset = threading.Event()
        gate.phase, gate.start_caller, gate.client_caller = 'setup', None, None
        gate.client_error, gate.last_client_probe = None, 0.
        gate.ros, gate.trigger = Mock(), Mock()
        gate.ros.is_shutdown.return_value = False
        gate.success = Mock()
        gate.response = lambda ok, message: ok
        self.gate = gate
        self.caller = SimpleNamespace(_connection_header={'callerid': '/policy'})
        self.assertTrue(gate.on_reset(self.caller))

    def test_first_start_opens_action_gate_before_ack(self):
        gate, caller = self.gate, self.caller
        gate.phase = 'ready'
        gate.arm_actions = Mock()
        self.assertTrue(gate.on_start(caller))
        self.assertTrue(gate.start.is_set())
        self.assertTrue(gate.on_start(caller))
        self.assertFalse(gate.on_start(SimpleNamespace(_connection_header={'callerid': '/other'})))
        gate.arm_actions.assert_called_once_with('/policy')

    def test_stock_client_clears_first_init_after_reset(self):
        gate = self.gate
        calls = []
        arm = Mock()

        def client_init():
            calls.append(1)
            if len(calls) == 2:
                self.assertTrue(gate.on_start(self.caller))
            return SimpleNamespace(success=True)

        gate.ros.ServiceProxy.return_value = client_init
        gate.ready(on_start=arm)
        self.assertEqual(len(calls), 2)
        arm.assert_called_once_with('/policy')

    def test_stock_failure_waits_for_reset_without_publishing_success(self):
        gate = self.gate
        gate.phase = 'running'
        self.assertFalse(gate.on_reset(SimpleNamespace(_connection_header={'callerid': '/stranger'})))
        gate.finish(dict(status='task_failure', reason='Gym 步数耗尽'), lambda: gate.on_reset(self.caller))
        gate.success.publish.assert_not_called()
        self.assertTrue(gate.reset_requested())

    def test_client_initialization_error_is_not_a_scored_round(self):
        self.gate.phase = 'ready'
        self.gate.on_reset(self.caller)
        with self.assertRaisesRegex(RuntimeError, '开始本轮前'):
            self.gate.check_client()

    def test_managed_model_load_finishes_before_wbc_handoff(self):
        gate = self.gate
        gate.client_seen.clear()
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp)/'sdk_ready'
            def load_model(*args):
                self.assertTrue(marker.is_file())
                self.assertEqual(gate.phase, 'setup')
                self.assertTrue(gate.on_reset(self.caller))
            with patch.dict(os.environ, KUAVO_EVAL_CLIENT_START_FILE=str(marker)), \
                    patch.object(gate, 'wait', side_effect=load_model) as wait:
                gate.wait_for_model(Mock())
                gate.wait_for_model(Mock())  # Next round uses the already loaded client.
                wait.assert_called_once()


class ColdStartTests(unittest.TestCase):
    def test_service_can_register_after_ten_seconds_and_a_dead_launch_fails_promptly(self):
        from evaluate_sort_box_round import verify_sdk_control
        ros = Mock()
        ros.ROSException = TimeoutError
        ros.is_shutdown.return_value = False
        times = []
        def wait_service(service, timeout):
            times.append(service)
            if len(times) < 35:
                raise TimeoutError(service)
        ros.wait_for_service.side_effect = wait_service
        ros.ServiceProxy.return_value.return_value = SimpleNamespace(result=True, mode=2)
        launch = Mock()
        launch.poll.return_value = None
        with patch.dict(sys.modules, {'rospy': ros, 'kuavo_msgs.srv': Mock()}), \
                patch('evaluate_sort_box_round.time.monotonic', side_effect=lambda: .5*len(times)):
            verify_sdk_control(launch)
            self.assertEqual(times[-1], '/wheel_arm_change_arm_ctrl_mode')
            launch.poll.return_value = 1
            with self.assertRaisesRegex(TrialUnavailable, '仿真已退出'):
                verify_sdk_control(launch)


class PlacementUnitsTests(unittest.TestCase):
    def test_scene_rebuilds_from_seed_in_independent_output_directories(self):
        from evaluate_sort_box import EVALUATION_PLACEMENT
        from evaluate_sort_box_round import prepare_scene
        args = parse_args([])
        self.assertEqual(args.box_position_std[2], math.radians(3))
        self.assertEqual(args.box_position_threshold[2], math.radians(9))
        placement = {k: getattr(args, k) for k in EVALUATION_PLACEMENT}
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            scene_a, first = prepare_scene(Path(a), 888, placement)
            scene_b, second = prepare_scene(Path(b), 888, placement)
            self.assertEqual(first['box_yaw_deg'], second['box_yaw_deg'])
            self.assertEqual(scene_a.read_bytes(), scene_b.read_bytes())
            self.assertEqual(list(Path(a).iterdir()), [scene_a])
        self.assertEqual(placement['box_position_std'][2], math.radians(3))


class DeploySettingsTests(unittest.TestCase):
    def test_evaluation_uses_collection_stamp_and_keeps_each_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root/'results'
            deploy = root/'configs/deploy/deploy.yaml'
            deploy.parent.mkdir(parents=True)
            deploy.write_text('inference: {policy_type: act, pretrained_path: weights}')
            model = root/'weights'
            model.mkdir()
            (model/'config.json').touch()
            (model/'model.safetensors').touch()
            for variant in ('original', 'repaired'):
                name = f'lerobot_20261117_173610_{variant}'
                config = model/'train_config.json'
                for dataset in (dict(root=f'/data/{name}', repo_id='team/sort_box'),
                                dict(root=f'/data/{name}/lerobot', repo_id='team/sort_box'),
                                dict(root='/data/cache', repo_id='team/'+name)):
                    config.write_text(json.dumps(dict(dataset=dataset)))
                    info = training_dataset(deploy)
                    self.assertEqual(info['name'], name)
                first = evaluation_directory(output, info)
                self.assertEqual(first, output/f'eval_20261117_173610_{variant}')
                (first/'summary.json').write_text('first run')
                second = evaluation_directory(output, info)
                self.assertEqual(second, first/'run_002')
                (second/'summary.json').write_text('second run')
                self.assertEqual(evaluation_directory(output, info), first/'run_003')
                self.assertEqual((first/'summary.json').read_text(), 'first run')
                self.assertEqual((second/'summary.json').read_text(), 'second run')

    def test_legacy_checkpoint_requires_a_dataset_name_and_accepts_run_sidecar(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            deploy = root/'configs/deploy/deploy.yaml'
            deploy.parent.mkdir(parents=True)
            run = root/'outputs/train/example'
            original = 'lerobot_20261117_173610_original'
            repaired = 'lerobot_20261117_173610_repaired'
            for step, batch in [('020000', 'data'), ('022000', repaired)]:
                model = run/'checkpoints'/step/'pretrained_model'
                model.mkdir(parents=True)
                for filename in ('config.json','model.safetensors'):
                    (model/filename).touch()
                (model/'train_config.json').write_text(json.dumps(
                    dict(dataset=dict(root=f'/training/{batch}/lerobot', repo_id='team/sort_box'))))
            output = root/'results'
            deploy.write_text('inference: {policy_type: act, pretrained_path: outputs/train/example/checkpoints/020000}')
            with self.assertRaises((ValueError, RuntimeError)):
                evaluation_directory(output, training_dataset(deploy))
            self.assertFalse(output.exists())
            self.assertEqual(training_dataset(deploy, declared_name=original)['name'], original)

            (run/'training_dataset_name.txt').write_text(original + '\n')
            for suffix, expected in [('', repaired), ('/checkpoints/020000', original),
                                     ('/checkpoints/022000/pretrained_model', repaired)]:
                deploy.write_text(f'inference: {{policy_type: act, pretrained_path: outputs/train/example{suffix}}}')
                self.assertEqual(training_dataset(deploy)['name'], expected)
            with self.assertRaises((ValueError, RuntimeError)):
                training_dataset(deploy, declared_name=original)

    def test_standalone_model_sidecar_and_remote_client_declaration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            deploy = root/'configs/deploy/deploy.yaml'
            deploy.parent.mkdir(parents=True)
            name = 'lerobot_20261117_173610_original'
            model = root/'weights'
            model.mkdir()
            for filename in ('config.json', 'model.safetensors'):
                (model/filename).touch()
            (model/'training_dataset_name.txt').write_text(name)
            deploy.write_text('inference: {policy_type: act, pretrained_path: weights}')
            self.assertEqual(training_dataset(deploy)['name'], name)
            output = root/'results'
            deploy.write_text('inference: {policy_type: client, pretrained_path: outputs/train/example}')
            for invalid in (None, 'sort_box', '../lerobot_20261117_173610_original'):
                with self.subTest(invalid=invalid), self.assertRaises((ValueError, RuntimeError)):
                    evaluation_directory(output, training_dataset(deploy, declared_name=invalid))
            self.assertFalse(output.exists())
            info = training_dataset(deploy, declared_name=name)
            self.assertEqual(evaluation_directory(output, info), output/'eval_20261117_173610_original')

    def test_multi_checkpoint_identity_and_private_deploy_settings(self):
        import yaml
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            deploy = repo/'configs/deploy/deploy.yaml'
            deploy.parent.mkdir(parents=True)
            original = ("env: {inference_env: sim}\n"
                        "inference: {policy_type: act, eval_episodes: 10, seed: 88, "
                        "max_episode_steps: 400, pretrained_path: previous}  # operator note\n")
            deploy.write_text(original)
            args = parse_args(['--rounds', '2', '--seed', '91'])
            result = repo/'results'
            for variant in ('original', 'repaired_endpoint_preserve_pinch'):
                run = repo/f'act_20261126_192857_{variant}_20261127_181200'
                model = run/'checkpoints/050000/pretrained_model'
                model.mkdir(parents=True)
                (model/'config.json').write_text('{"type": "act"}')
                (model/'model.safetensors').touch()
                (run/'checkpoints/last').symlink_to('050000')
                (model/'train_config.json').write_text(json.dumps(dict(dataset={
                    'root': '/data/lerobot_20261126_192857_repaired_endpoint_preserve_pinch/lerobot'})))
                info = describe_checkpoint(deploy, str(run/'checkpoints/last'), 'act')
                self.assertEqual(info['evaluation_name'], f'act_20261126_192857_{variant}_050000')
                self.assertEqual(info['checkpoint_directory'], str(model.parent))
                self.assertEqual('dataset_warning' in info, variant == 'original')
                output = evaluation_directory(result, info)
                self.assertEqual(output.name, info['evaluation_name'])
                self.assertEqual(evaluation_directory(result, info), output/'run_002')
                destination = output/'deploy.yaml'
                base = yaml.safe_load(original)
                write_client_config(destination, base, info, args)
                expected = yaml.safe_load(original)
                expected['inference'].update(pretrained_path=str(model.parent), eval_episodes=2, seed=91)
                self.assertEqual(yaml.safe_load(destination.read_text()), expected)
                write_client_config(destination, base, info, args, round_count=1)
                resumed = yaml.safe_load(destination.read_text())['inference']
                self.assertEqual((resumed['eval_episodes'], resumed['seed']), (1, 91))
                self.assertEqual(deploy.read_text(), original)
                self.assertEqual(base, yaml.safe_load(original))
                with self.assertRaisesRegex(ValueError, 'policy_type'):
                    describe_checkpoint(deploy, str(model), 'diffusion')
                (model/'config.json').write_text('{"type": "diffusion"}')
                with self.assertRaisesRegex(ValueError, 'policy_type'):
                    describe_checkpoint(deploy, str(model.parent), 'act')


class CheckpointQueueTests(unittest.TestCase):
    def test_yaml_defaults_cli_overrides_and_mismatch_in_second_checkpoint(self):
        import yaml
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            deploy = root/'configs/deploy/deploy.yaml'
            deploy.parent.mkdir(parents=True)
            deploy.write_text('inference: {policy_type: act, pretrained_path: unused}')
            run = root/'outputs/train/act_20261126_192857_original_20261127_181200'
            paths = []
            for step in ('010000', '050000'):
                model = run/'checkpoints'/step/'pretrained_model'
                model.mkdir(parents=True)
                (model/'model.safetensors').touch()
                (model/'config.json').write_text('{"type": "act"}')
                paths.append(str(model.parent.relative_to(root)))
            config = root/'auto_eval.yaml'
            options = dict(gui=True, rounds=50, seed=1000, pretrained_path=paths)
            placement = dict(box_position_std=[.025, .025, .05], box_position_threshold=[.05, .05, .15],
                             target_position_std=[0, 0], target_position_threshold=[0, 0])
            config.write_text(yaml.safe_dump(dict(options, **placement)))
            effective = SimpleNamespace(env=SimpleNamespace(inference_env='sim'),
                                        inference=SimpleNamespace(policy_type='act', max_episode_steps=400))
            module = SimpleNamespace(load_kuavo_config=Mock(return_value=effective))
            with patch.object(auto_eval, 'LETOOLS', root), patch.dict(sys.modules, {'kuavo_deploy.config': module}), \
                    patch.object(auto_eval, 'run_batch') as run_batch:
                args, _, steps, models = auto_eval.settings_and_models(['--config', str(config)])
                self.assertEqual((args.gui, args.rounds, args.seed, steps), ('true', 50, 1000, 400))
                self.assertEqual((args.output_dir, args.resume), (auto_eval.RESULTS, False))
                self.assertEqual([m['checkpoint_number'] for m in models], ['010000', '050000'])
                self.assertEqual({key: getattr(args, key) for key in placement}, placement)
                config.write_text(yaml.safe_dump(dict(options, pretrained_path=paths[0], resume=True,
                                                     output_dir='my_results', **placement)))
                args, _, _, _ = auto_eval.settings_and_models(['--config', str(config)])
                self.assertEqual((args.output_dir, args.resume), (auto_eval.WORKSPACE/'my_results', True))
                args, _, _, models = auto_eval.settings_and_models(
                    ['--config', str(config), '--rounds', '1', '--gui', 'false', '--seed', '3',
                     '--box_position_std', '0.01', '0.02', '0.03', '--resume', 'false', '--output_dir', str(root)])
                self.assertEqual((args.output_dir, args.resume), (root, False))
                self.assertEqual((args.gui, args.rounds, args.seed, len(models)), ('false', 1, 3, 1))
                self.assertEqual(args.box_position_std, [.01, .02, .03])
                self.assertEqual(args.box_position_threshold, placement['box_position_threshold'])
                (model/'config.json').write_text('{"type":"diffusion"}')
                config.write_text(yaml.safe_dump(options))
                with self.assertRaisesRegex(ValueError, 'diffusion.*act'):
                    auto_eval.main(['--config', str(config)])
                run_batch.assert_not_called()


class BatchTests(unittest.TestCase):
    def evaluate(self, statuses, rounds=2):
        output = Path(self.enter_temp())
        self.gate = Mock(phase='setup', client_error=None)
        self.gate.ros.is_shutdown.return_value = False
        self.seeds = []
        outcomes = iter(statuses)
        def worker(directory, seed, gui, gate, save_initial):
            self.seeds.append(seed)
            proof = dict(seed=seed, initial_state_hash='frozen')
            save_initial(proof)
            result = output/f'round_{seed-999:04d}'/'result.json'
            self.assertEqual(json.loads(result.read_text())['initial_state'], proof)
            self.assertFalse(gui)
            outcome = next(outcomes)
            if isinstance(outcome, Exception):
                raise outcome
            gate.phase = 'finished'
            return dict(status=outcome, reason='test')
        self.printed = io.StringIO()
        with redirect_stdout(self.printed):
            try:
                run_trials(parse_args(['--rounds', str(rounds), '--seed', '1000', '--gui', 'false']),
                           output, self.gate, worker, training={'name': 'repaired_batch'})
            except RuntimeError:
                pass
        return json.loads((output/'summary.json').read_text())

    def enter_temp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return temp.name

    def test_failure_counts_in_fixed_number_of_trials(self):
        summary = self.evaluate(['task_failure', 'success'])
        self.assertEqual(self.seeds, [1000, 1001])
        self.assertEqual((summary['completed'], summary['success_rate']), (2, .5))
        self.assertEqual(summary['training_dataset']['name'], 'repaired_batch')
        self.assertEqual(summary['box_position_yaw_unit'], 'rad')
        self.assertEqual(summary['placement']['box_position_std'][2], math.radians(3))
        self.assertIn('[1/2] seed=1000  失败', self.printed.getvalue())
        self.assertIn('[2/2] seed=1001  成功', self.printed.getvalue())
        self.assertIn('50.0%', self.printed.getvalue())

    def test_retry_does_not_change_scene_or_count_extra_trial(self):
        summary = self.evaluate([RuntimeError('startup'), 'success', 'success'])
        self.assertEqual(self.seeds, [1000, 1000, 1001])
        self.assertEqual(summary['success_rate'], 1)
        self.assertEqual(summary['episodes'][0]['startup_retry_reason'], 'startup')

    def test_infrastructure_error_leaves_final_rate_unset(self):
        summary = self.evaluate([RuntimeError('no camera'), RuntimeError('no camera')])
        self.assertEqual(self.seeds, [1000, 1000])
        self.assertEqual((summary['status'], summary['completed'], summary['failures']), ('incomplete', 0, 0))
        self.assertIsNone(summary['success_rate'])
        self.assertEqual(summary['episodes'][0]['status'], 'error')


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.args = parse_args(['--rounds', '3', '--seed', '1000', '--gui', 'false'])
        self.sessions = []
        self.attempts = []

    def run_managed(self, outcomes):
        outcomes = iter(outcomes)
        def session(args, base, model, steps, container, output, numbers, index):
            self.sessions.append(list(numbers))
            gate = Mock(phase='setup', client_error=None)
            gate.ros.is_shutdown.return_value = False
            def round_worker(directory, seed, gui, gate, save_initial):
                self.attempts.append(seed)
                (directory/'ros.log').write_text(str(seed))
                gate.phase = 'running'
                outcome = next(outcomes)
                if isinstance(outcome, BaseException):
                    raise outcome
                return dict(status=outcome, reason='裁判已给出物理判定')
            run_trials(args, output, gate, round_worker, training=model, numbers=numbers)

        with patch.object(auto_eval, 'run_session', side_effect=session), redirect_stdout(io.StringIO()):
            auto_eval.run_checkpoint(self.args, {}, {'name':'test'}, 1000, 'sim', self.output)

    def test_restarts_both_sides_at_same_seed_preserving_scored_failures_and_logs(self):
        self.run_managed(['task_failure', TrialUnavailable('WBC epoch 1'), 'success', 'task_failure'])
        self.assertEqual(self.sessions, [[1, 2, 3], [2, 3]])
        self.assertEqual(self.attempts, [1000, 1001, 1001, 1002])
        summary = json.loads((self.output/'summary.json').read_text())
        self.assertEqual((summary['status'],summary['completed'],summary['successes']), ('complete',3,1))
        self.assertEqual(summary['success_rate'], 1/3)
        retried = summary['episodes'][1]
        self.assertEqual(retried['previous_attempts'], [dict(directory='round_0002', reason='WBC epoch 1')])
        for path in ['round_0002', retried['attempt_directory']]:
            self.assertEqual((self.output/path/'ros.log').read_text(), '1001')

    def test_exhausted_seed_does_not_block_later_seeds_or_enter_denominator(self):
        with self.assertRaisesRegex(RuntimeError, '1001'):
            self.run_managed(['success'] + [TrialUnavailable('nodelet exited')]*MAX_ATTEMPTS + ['task_failure'])
        self.assertEqual(self.attempts, [1000] + [1001]*MAX_ATTEMPTS + [1002])
        summary = json.loads((self.output/'summary.json').read_text())
        self.assertEqual([r['status'] for r in summary['episodes']], ['success','error','task_failure'])
        self.assertEqual((summary['status'],summary['completed'],summary['failures']), ('incomplete',2,1))
        self.assertIsNone(summary['success_rate'])

    def test_user_interrupt_and_invalid_paired_state_are_not_retried(self):
        for exc in [KeyboardInterrupt(), ValueError('Invalid initial-state checksum')]:
            with self.subTest(exc=exc), self.assertRaises(type(exc)):
                self.run_managed([exc])
        self.assertEqual(self.sessions, [[1, 2, 3], [1, 2, 3]])


if __name__ == '__main__':
    unittest.main()
