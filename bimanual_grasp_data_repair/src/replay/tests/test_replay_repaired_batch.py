"""Run paired scheduling without ROS; the worker stub produces the real output layout."""
import io
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .. import replay_repaired_batch as batch, worker_runtime
from episode_initial_state import physics_digest


class ReplayWindowTests(unittest.TestCase):
    def test_brake_identifies_pending_and_ongoing_late_publications(self):
        try:
            from .. import replay_repaired_round as worker
        except ModuleNotFoundError as exc:
            self.skipTest(f'run with the Kuavo ROS workspace sourced: {exc}')
        message = SimpleNamespace(producer_instance='test', session_id=1, valid=True,
                                  execution_epoch=1, authority_state=3, AUTHORITY_ACTIVE=2,
                                  safety_braking=True, execution_owner_instance='wbc')
        for ongoing, late_seq, late_gap, ack, retry in (
                (.0583, 0, 0., 10, True),       # Brake arrives before the next publish.
                (.002, 12, .0583, 10, True),   # Producer resumed, controller never accepted it.
                (.002, 12, .0583, 12, False),  # An old gap had already recovered.
                (.002, 0, 0., 10, False)):     # Controller rejection without a timing fault.
            with self.subTest(ongoing=ongoing, late_seq=late_seq, ack=ack):
                player = worker.Replay.__new__(worker.Replay)
                player.producer, player.session, player.active, player.owned = 'test', 1, True, True
                player.error, player.ack, player.last_index_ack = None, ack, 14873
                player.last_publication, player.reference_timeout_s = 10. - ongoing, .05
                player.late_publication, player.max_publish_gap = (late_seq, late_gap), late_gap
                with patch.object(worker.time, 'monotonic', return_value=10.):
                    player.feedback(message)
                self.assertIsInstance(player.error, RuntimeError)
                self.assertEqual(isinstance(player.error, batch.ReferencePublishTimeout), retry)

    def test_docker_worker_receives_gui_flag_and_active_host_display(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', DISPLAY=':42'):
            root = Path(tmp)
            scene = root/'round_0001'
            scene.mkdir()
            for filename in ('episode.bag', 'episode_scene.xml', 'plan.json'):
                (scene/filename).touch()
            destination = root/'recording'
            destination.mkdir()
            (destination/'results.json').write_text('{"status":"success"}')
            with patch.object(batch, 'WORKSPACE', root), patch.object(worker_runtime, 'WORKSPACE', root), \
                    patch.object(batch.subprocess, 'Popen') as launch:
                launch.return_value.wait.return_value = 0
                for gui in (False, True):
                    batch.replay_one(scene/'episode.bag', scene, destination, root, 'gpu', 11479, root/'initial.json', gui)
                    cmd = launch.call_args.args[0]
                    self.assertEqual(cmd[cmd.index('--gui') + 1], str(gui).lower())
                    self.assertEqual(cmd[:cmd.index('gpu')], ['docker', 'exec'] + (['-e', 'DISPLAY=:42'] if gui else []))
                    self.assertNotIn('--trace-joints', cmd)
                for mode in ('measured_path_v1', 'smooth_grasp_v1', 'endpoint_grasp_v1', 'endpoint_grasp_new_v2',
                             'fitted_path_grasp_v1', 'endpoint_fixed_grasp_v2', 'endpoint_preserve_pinch_v2'):
                    (scene/'report.json').write_text(json.dumps({'method': mode}))
                    batch.replay_one(scene/'episode.bag', scene, destination, root, 'gpu', 11479, root/'initial.json')
                    self.assertIn('--trace-joints', launch.call_args.args[0])


class ReplayBatchTests(unittest.TestCase):
    EMPTY_SUCCESS = ('原始任务成功0条', '修复失败0条，修复后数据回放成功0条，失败0条',
                     '修复失败数据为无', '修复后失败的数据为无')
    EMPTY_FAILURE = ('原始任务失败0条', '修复失败0条，修复后数据回放成功0条，失败0条',
                     '修复失败数据为无', '修复后成功的数据为无')
    stamp = '20261117_155536'

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / 'results/repaired_results' / ('auto_sort_box_' + self.stamp + '_repaired')
        self.output = self.root / 'results/replay_results' / ('replay_after_repair__' + self.stamp + '_relative_pose_correction')
        self.calls = []
        self.errors = set()
        self.task_failures = set()
        rows = []
        for group, name, state in [('success', 'round_0012', 'repaired'), ('failure', 'round_0019', 'repaired'),
                                   ('failure', 'round_0024', 'no_edit')]:
            key = group + '/' + name
            directory = self.dataset / key
            directory.mkdir(parents=True)
            for file in ('episode.bag', 'episode_repaired.bag', 'episode_scene.xml', 'plan.json'):
                (directory/file).write_text(name + '/' + file)
            (directory/'initial_state.json').write_text(json.dumps(self.checkpoint(directory)))
            (directory/'simulation.log').write_text('collection log')
            (directory/'result.json').write_text(json.dumps({'success': group == 'success', 'physical_success': group == 'success', 'videos': {'complete': True},
                                                            'placement_protocol': batch.PLACEMENT_PROTOCOL}))
            for view in batch.TRACKS:
                (directory/(view+'.mp4')).write_bytes(b'collected footage')
            rows.append(dict(source_group=group, episode=name, directory=key, status=state))
        (self.dataset/'manifest.json').write_text(json.dumps(
            dict(collection_timestamp=self.stamp, method='relative_pose_correction_v4', layout_version=2, episodes=rows)))
        self.addCleanup(patch.stopall)
        patch.object(batch, 'RESEARCH', self.root).start()
        self.runtime = patch.object(batch, 'check_runtime', return_value=None).start()
        self.replay_worker = patch.object(batch, 'replay_one', side_effect=self.worker).start()
        self.ensure_strip = patch.object(batch, 'ensure_overview_strip').start()
        self.composer = patch.object(batch, 'write_overview_comparison', side_effect=self.compose).start()

    @staticmethod
    def checkpoint(scene):
        physics = dict(schema_version=1, mujoco_version=301, model_sha256='test', timestep=.002,
                       state_spec=1, state=[0.], actuator_state={}, sim_time=1., stamp=2.)
        return dict(protocol=batch.INITIAL_STATE_PROTOCOL, physics_sha256=physics_digest(physics), physics=physics,
                     boundary_sim_s=1., boundary_ros_s=2.,
                     scene_sha256=hashlib.sha256((scene/'episode_scene.xml').read_bytes()).hexdigest())

    def test_discovery_prefers_default_profile_for_same_collection_timestamp(self):
        root = self.dataset.parent
        default = batch.repair_output(root, self.stamp, batch.DEFAULT_PROFILE)
        other = batch.repair_output(root, self.stamp, 'endpoint_fixed_grasp')
        for directory in (default, other):
            directory.mkdir()
            (directory / 'manifest.json').write_text('{}')
        with patch.object(batch, 'RESEARCH', self.root):
            self.assertEqual(batch.default_dataset(), default)
            later = batch.repair_output(root, '20261118_010000', 'endpoint_preserve_pinch')
            later.mkdir()
            (later / 'manifest.json').write_text('{}')
            self.assertEqual(batch.default_dataset(), later)

    def compose(self, directory):
        for variant in batch.VARIANTS:
            self.assertTrue((directory/variant/'overview.mp4').is_file())
        (directory/'overview_comparison.mp4').write_bytes(b'stacked')

    def worker(self, bag, scene, destination, scratch, container, port, paired, gui=False):
        self.calls.append((scene.name, bag.name))
        if (scene.name, bag.name) in self.errors:
            raise RuntimeError('simulator startup failed')
        self.assertEqual(bag.parent.name, scene.name)
        self.assertTrue((scene/'episode_scene.xml').is_file())
        destination.mkdir()
        (destination/'ros.log').write_text('simulation log')
        for name in batch.TRACKS:
            (destination / (name + '.mp4')).write_bytes(b'video data')
        proof = self.checkpoint(scene)
        if not (scene/'initial_state.json').exists() and not paired.exists():
            paired.write_text(json.dumps(proof))
        failed = (scene.name, bag.name) in self.task_failures
        return dict(success=not failed, status='task_failure' if failed else 'success', reason='test judgement',
                    initial_state=proof, videos={'complete': True})

    def invoke(self, *args):
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()
        with patch('sys.argv', ['replay', *args]), redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return batch.main()

    def assert_terminal(self, *lines):
        self.assertEqual(self.stdout.getvalue().splitlines(), list(lines))
        self.assertEqual(self.stderr.getvalue(), '')

    def external_original(self, layout):
        origin = self.root/'raw'/('auto_sort_box_' + self.stamp)
        manifest_path = self.dataset/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        for row in manifest['episodes']:
            edited = self.dataset/row['directory']
            raw = origin/row['directory']
            raw.mkdir(parents=True)
            for file in list(edited.iterdir()):
                if file.name != 'episode_repaired.bag':
                    if layout == 3:
                        file.rename(raw/file.name)
                    else:
                        shutil.copy2(file, raw/file.name)
            if layout == 3:
                row['source_sha256'] = batch.repair_source_digest(raw/'episode.bag')
        manifest['layout_version'] = layout
        manifest_path.write_text(json.dumps(manifest))
        return origin

    def test_compact_replay_pairs_raw_video_and_scene_with_separate_action_bag(self):
        raw = self.external_original(3)
        args = ('--round', 'round_0012', '--origin_data_path', str(raw))
        with self.assertRaises(SystemExit):
            self.invoke('--list')
        self.assertEqual(self.invoke(*args), 0)
        key = 'success/round_0012'
        edited = self.dataset/key/'episode_repaired.bag'
        self.assertEqual(self.replay_worker.call_args.args[:2], (edited, raw/key))
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(self.replay_worker.call_count, 1)
        for variant, bag in [('original', raw/key/'episode.bag'), ('repaired', edited)]:
            stored = json.loads((self.output/key/variant/'results.json').read_text())
            self.assertEqual(stored['input_sha256'], batch.input_digest(bag, raw/key))
            self.assertEqual({p.name for p in (self.output/key/variant).glob('*.mp4')},
                             {name+'.mp4' for name in batch.TRACKS})
        self.assertTrue((self.output/key/'overview_comparison.mp4').is_file())
        self.assertEqual(self.invoke('--round','round_0024', '--origin_data_path', str(raw)), 2)
        self.assertEqual(self.calls[-1], ('round_0024', 'episode_repaired.bag'))

    def test_same_name_different_input_is_rejected_before_using_a_result(self):
        raw = self.external_original(3)
        key = 'success/round_0012'
        args = ('--round', 'round_0012', '--origin_data_path', str(raw))
        for name in ('episode.bag', 'plan.json', 'result.json', 'initial_state.json'):
            path = raw/key/name
            content = path.read_bytes()
            path.write_bytes(content + b' ')
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'SHA-256'):
                self.invoke(*args)
            self.replay_worker.assert_not_called()
            self.assertFalse((self.output/key/'original').exists())
            path.write_bytes(content)
        wrong = raw.with_name('auto_sort_box_20000101_010001')
        raw.rename(wrong)
        with self.assertRaisesRegex(ValueError, '时间戳'):
            self.invoke('--list','--origin_data_path',str(wrong))

    def test_paired_legacy_archive_prefers_explicit_source_footage(self):
        raw = self.external_original(2)
        key = 'success/round_0012'
        (raw/key/'cam_h.mp4').write_bytes(b'actual collected head view')
        args = ('--round', 'round_0012', '--origin_data_path', str(raw))
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual((self.output/key/'original/cam_h.mp4').read_bytes(), b'actual collected head view')
        self.assertEqual(self.replay_worker.call_args.args[:2],
                         (self.dataset/key/'episode_repaired.bag', raw/key))
        (raw/key/'episode.bag').write_bytes(b'another original')
        with self.assertRaisesRegex(ValueError, '不匹配'):
            self.invoke(*args)
        self.assertEqual(self.replay_worker.call_count, 1)

    def test_hardlinked_legacy_bag_still_checks_the_two_scenes(self):
        raw = self.external_original(2)
        key = 'success/round_0012'
        bag = raw/key/'episode.bag'
        bag.unlink()
        os.link(self.dataset/key/'episode.bag', bag)
        (raw/key/'episode_scene.xml').write_text('a different scene for the same bag')
        with self.assertRaisesRegex(ValueError, '不匹配'):
            self.invoke('--round', 'round_0012', '--origin_data_path', str(raw))
        self.replay_worker.assert_not_called()

    def test_gui_only_applies_when_a_selected_replay_runs(self):
        self.assertEqual(self.invoke('--group', 'success'), 0)
        self.assertFalse(self.replay_worker.call_args.kwargs['gui'])
        self.assertEqual(self.invoke('--group', 'failure', '--gui', 'true'), 2)
        self.assertEqual([call.kwargs['gui'] for call in self.replay_worker.call_args_list], [False, True, True])
        self.assertEqual(self.invoke('--group', 'success', '--gui', 'true'), 0)
        self.assertEqual(self.replay_worker.call_count, 3)

    def test_filter_resume_and_comparison_use_original_clock(self):
        self.assertEqual(self.invoke('--list'), 0)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.calls)
        self.assertEqual(self.invoke('--repaired-only', '--round', 'round_0012'), 0)
        success_output = (
            '[1/1] success/round_0012',
            '  原始任务成功，修复后数据回放成功',
            '原始任务成功1条',
            '修复失败0条，修复后数据回放成功1条，失败0条',
            '修复失败数据为无',
            '修复后失败的数据为无',
            '',
            *self.EMPTY_FAILURE,
        )
        self.assert_terminal(*success_output)
        first = json.loads((self.output/'summary.json').read_text())['by_collection_group']
        self.assertEqual(first['success']['passed'], ['round_0012'])
        self.assertEqual(first['failure']['pending'], ['round_0019', 'round_0024'])
        self.assertFalse((self.output/'success/round_0012/original').exists())
        self.composer.assert_not_called()
        self.assertEqual(self.invoke('--round', 'round_0012'), 0)
        expected = {'results.json', 'ros.log', *(n + '.mp4' for n in batch.TRACKS)}
        for variant, name in [('original','episode.bag'), ('repaired','episode_repaired.bag')]:
            target = self.output/'success/round_0012'/variant
            self.assertEqual({p.name for p in target.iterdir()}, expected)
            self.assertIn(name, json.loads((target/'results.json').read_text())['input_sha256'])
        rd = self.output/'success/round_0012'
        self.assertEqual({p.name for p in rd.iterdir()}, {'original', 'repaired', 'overview_comparison.mp4'})
        self.assertEqual(self.invoke('--round', 'round_0012'), 0)
        self.assert_terminal(*success_output)
        self.composer.assert_called_once_with(rd)
        self.assertEqual(self.runtime.call_count, 1)
        self.assertEqual(self.invoke('--group', 'failure'), 2)
        self.assert_terminal(
            '[1/2] failure/round_0019',
            '  原始任务失败，修复后数据回放成功',
            '[2/2] failure/round_0024',
            '  原始任务失败，修复后数据回放成功',
            *self.EMPTY_SUCCESS,
            '',
            '原始任务失败2条',
            '修复失败0条，修复后数据回放成功2条，失败0条',
            '修复失败数据为无',
            '修复后成功的数据为round_0019、round_0024',
        )
        self.assertEqual(self.calls, [
            ('round_0012','episode_repaired.bag'), ('round_0019','episode_repaired.bag'),
            ('round_0024','episode_repaired.bag')])
        summary = json.loads((self.output/'summary.json').read_text())
        self.assertEqual(summary['rounds'], 3)
        self.assertEqual(summary['variants']['original'], dict(passed=1, failed=2, errors=0, pending=0))
        self.assertEqual(summary['variants']['repaired'], dict(passed=3, failed=0, errors=0, pending=0))
        self.assertEqual(summary['episodes'][-1]['repair_status'], 'no_edit')
        self.assertEqual(summary['by_collection_group']['success']['passed'], ['round_0012'])
        self.assertEqual(summary['by_collection_group']['failure']['passed'], ['round_0019', 'round_0024'])
        self.assertEqual(summary['skipped'], [])
        self.assertTrue(all(row['comparison']['status'] == 'ready' for row in summary['episodes']))
        self.assertTrue((self.output/'failure/round_0019/overview_comparison.mp4').is_file())

    def test_unavailable_runtime_uses_round_format_and_counts_only_attempted_rounds(self):
        self.runtime.side_effect = RuntimeError('docker offline\nretry later')
        self.assertEqual(self.invoke(), 1)
        self.assert_terminal(
            '[1/3] success/round_0012',
            '  原始任务成功，修复后数据回放失败，失败原因：docker offline retry later',
            '原始任务成功1条',
            '修复失败0条，修复后数据回放成功0条，失败1条',
            '修复失败数据为无',
            '修复后失败的数据为round_0012',
            '',
            *self.EMPTY_FAILURE,
        )
        groups = json.loads((self.output/'summary.json').read_text())['by_collection_group']
        self.assertEqual(groups['success']['error'], ['round_0012'])
        self.assertEqual(groups['failure']['pending'], ['round_0019', 'round_0024'])

    def test_rejects_cache_after_initial_state_was_modified(self):
        args = ('--round', 'round_0012')
        self.assertEqual(self.invoke(*args), 0)
        file = self.dataset/'success/round_0012/initial_state.json'
        record = json.loads(file.read_text())
        record['physics']['state'][0] += .01
        file.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.invoke(*args)
        self.assertEqual(len(self.calls), 1)

    def test_runtime_failure_keeps_partner_and_is_retryable(self):
        args = ('--round', 'round_0012')
        self.errors.add(('round_0012','episode_repaired.bag'))
        self.assertEqual(self.invoke(*args), 1)
        self.assert_terminal(
            '[1/1] success/round_0012',
            '  原始任务成功，修复后数据回放失败，失败原因：simulator startup failed',
            '原始任务成功1条',
            '修复失败0条，修复后数据回放成功0条，失败1条',
            '修复失败数据为无',
            '修复后失败的数据为round_0012',
            '',
            *self.EMPTY_FAILURE,
        )
        self.composer.assert_not_called()
        rd = self.output/'success/round_0012'
        self.assertEqual(json.loads((rd/'repaired/results.json').read_text())['status'], 'error')
        self.assertEqual(json.loads((rd/'original/results.json').read_text())['source'], 'collection')
        (rd/'repaired/measured_joints.npz').write_bytes(b'previous joint trace')
        self.errors.clear()
        self.assertEqual(self.invoke(*args), 0)
        self.assertFalse((rd/'repaired/measured_joints.npz').exists())
        (rd/'original/overview.mp4').unlink()
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual((rd/'original/overview.mp4').read_bytes(), b'collected footage')
        self.assertEqual(self.calls, [('round_0012','episode_repaired.bag')]*2)
        self.assertEqual(self.composer.call_count, 2)

    def inject_publication_timeouts(self, count):
        def worker(bag, scene, destination, scratch, container, port, paired, gui=False):
            attempt = self.replay_worker.call_count
            if attempt > count:
                return self.worker(bag, scene, destination, scratch, container, port, paired, gui)
            destination.mkdir()
            (destination/'ros.log').write_text(f'timed out on attempt {attempt}')
            (destination/'overview.mp4').write_bytes(b'interrupted footage')
            return dict(status='error', success=False, error_kind=batch.ReferencePublishTimeout.kind,
                        reason='Controller rejected reference; maximum publisher interval 58.3 ms',
                        max_publish_interval_s=.0583, reference_timeout_s=.05, last_ack_source_index=14873)
        self.replay_worker.side_effect = worker

    def test_publication_timeouts_restart_the_same_bag_and_commit_only_last_attempt(self):
        self.inject_publication_timeouts(2)
        args = ('--round', 'round_0012')
        self.assertEqual(self.invoke(*args), 0)
        calls = self.replay_worker.call_args_list
        self.assertEqual(len(calls), 3)
        for index in (0, 1, 6):  # Action bag, original scene, paired initial state.
            self.assertEqual(len({c.args[index] for c in calls}), 1)
        self.assertEqual(len({c.args[3] for c in calls}), 3)
        rd = self.output/'success/round_0012/repaired'
        result = json.loads((rd/'results.json').read_text())
        self.assertEqual(result['attempt_count'], 3)
        self.assertEqual([t['attempt'] for t in result['publication_timeouts']], [1, 2])
        self.assertEqual((rd/'ros.log').read_text(), 'simulation log')
        self.assertEqual((rd/'overview.mp4').read_bytes(), b'video data')
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(self.replay_worker.call_count, 3)

    def test_three_timeouts_are_one_runtime_failure(self):
        self.inject_publication_timeouts(3)
        self.assertEqual(self.invoke('--round', 'round_0012'), 1)
        rd = self.output/'success/round_0012/repaired'
        result = json.loads((rd/'results.json').read_text())
        self.assertEqual(result['status'], 'error')
        self.assertEqual([t['attempt'] for t in result['publication_timeouts']], [1, 2, 3])
        self.assertEqual(self.replay_worker.call_count, 3)
        self.assertIn('连续 3 次', self.stdout.getvalue())
        self.assertIn('58.3 ms', self.stdout.getvalue())
        self.assertEqual((rd/'ros.log').read_text(), 'timed out on attempt 3')
        self.assertEqual(json.loads((self.output/'summary.json').read_text())
                         ['by_collection_group']['success']['error'], ['round_0012'])

    def test_completed_physical_failure_ends_retries(self):
        self.inject_publication_timeouts(1)
        self.task_failures.add(('round_0019', 'episode_repaired.bag'))
        self.assertEqual(self.invoke('--round', 'round_0019'), 2)
        self.assertEqual(self.replay_worker.call_count, 2)
        result = json.loads((self.output/'failure/round_0019/repaired/results.json').read_text())
        self.assertEqual(result['status'], 'task_failure')
        self.assertEqual(result['attempt_count'], 2)

    def test_repaired_task_failure_and_cache_both_show_the_physical_reason(self):
        args = ('--round', 'round_0019')
        self.task_failures.add(('round_0019', 'episode_repaired.bag'))
        for _ in range(2):
            self.assertEqual(self.invoke(*args), 2)
            self.assert_terminal(
                '[1/1] failure/round_0019',
                '  原始任务失败，修复后数据回放失败，失败原因：test judgement',
                *self.EMPTY_SUCCESS,
                '',
                '原始任务失败1条',
                '修复失败0条，修复后数据回放成功0条，失败1条',
                '修复失败数据为无',
                '修复后成功的数据为无',
            )
        self.assertEqual(self.calls, [('round_0019', 'episode_repaired.bag')])

    def test_legacy_no_source_video_still_tests_repaired_without_resimulating_original(self):
        scene = self.dataset/'success/round_0012'
        (scene/'result.json').unlink()
        (scene/'initial_state.json').unlink()
        self.assertEqual(self.invoke('--round','round_0012'), 1)
        self.assertEqual(self.calls, [('round_0012','episode_repaired.bag')])
        self.composer.assert_not_called()
        self.assertTrue((self.output/'success/round_0012/paired_initial_state.json').is_file())

    def test_recording_failure_without_a_physical_verdict_is_an_error(self):
        scene = self.dataset/'failure/round_0019'
        path = scene/'result.json'
        payload = json.loads(path.read_text())
        payload.pop('physical_success')
        payload['error'] = 'rosbag dropped a topic'
        path.write_text(json.dumps(payload))
        self.assertEqual(self.invoke('--round','round_0019'), 1)
        original = self.output/'failure/round_0019/original'
        self.assertEqual(json.loads((original/'results.json').read_text())['status'], 'error')
        self.assertEqual((original/'overview.mp4').read_bytes(), b'collected footage')
        self.assertTrue((original.parent/'overview_comparison.mp4').is_file())
        self.assertEqual(self.calls, [('round_0019','episode_repaired.bag')])

    def test_historical_repaired_verdict_is_rescored(self):
        args = ('--round', 'round_0012')
        self.assertEqual(self.invoke(*args), 0)
        rd = self.output/'success/round_0012/repaired/results.json'
        report = json.loads(rd.read_text())
        report.pop('placement_protocol')
        rd.write_text(json.dumps(report))
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(self.calls, [('round_0012','episode_repaired.bag')]*2)
        self.assertEqual(json.loads(rd.read_text())['placement_protocol'], batch.REPLAY_PLACEMENT_PROTOCOL)

    def test_previous_flat_floor_success_is_reusable_but_failure_must_be_rescored(self):
        args = ('--round', 'round_0012')
        self.assertEqual(self.invoke(*args), 0)
        rd = self.output/'success/round_0012/repaired/results.json'
        report = json.loads(rd.read_text())
        report['placement_protocol'] = batch.PLACEMENT_PROTOCOL
        rd.write_text(json.dumps(report))
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(self.replay_worker.call_count, 1)
        report.update(status='task_failure', success=False, reason='hand force above release threshold')
        rd.write_text(json.dumps(report))
        self.assertEqual(self.invoke('--round', 'round_0019'), 2)
        groups = json.loads((self.output/'summary.json').read_text())['by_collection_group']
        self.assertEqual(groups['success']['pending'], ['round_0012'])
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(self.replay_worker.call_count, 3)
        self.assertEqual(json.loads(rd.read_text())['placement_protocol'], batch.REPLAY_PLACEMENT_PROTOCOL)

    def test_existing_grid_comparison_is_upgraded_without_running_simulator(self):
        args = ['--round', 'round_0012']
        self.assertEqual(self.invoke(*args), 0)
        summary = self.output / 'summary.json'
        record = json.loads(summary.read_text())
        record['episodes'][0]['comparison'].pop('layout_version')
        summary.write_text(json.dumps(record))
        self.ensure_strip.reset_mock()
        self.assertEqual(self.invoke(*args), 0)
        rd = self.output / 'success/round_0012'
        self.assertEqual([call.args[0] for call in self.ensure_strip.call_args_list],
                         [rd / 'original', rd / 'repaired'])
        self.assertEqual(self.composer.call_count, 2)
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(self.composer.call_count, 2)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.runtime.call_count, 1)

    def test_backfill_and_retry_comparison_without_replaying(self):
        args = ['--round', 'round_0012']
        self.assertEqual(self.invoke(*args), 0)
        rd = self.output/'success/round_0012'
        film = rd/'overview_comparison.mp4'
        # A pre-feature round has both overviews, but no comparison or cache entry.
        film.unlink()
        summary = self.output/'summary.json'
        record = json.loads(summary.read_text())
        for row in record['episodes']:
            row.pop('comparison')
        summary.write_text(json.dumps(record))
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(self.composer.call_count, 2)
        # Replacing a source invalidates the comparison even when its bag is still the same.
        (rd/'repaired/overview.mp4').write_bytes(b'changed overview')
        self.composer.side_effect = RuntimeError('encoding failed')
        self.assertEqual(self.invoke(*args), 1)
        self.assertEqual(self.stderr.getvalue(), '')
        self.assertNotIn('encoding failed', self.stdout.getvalue())
        self.assertFalse(film.exists())
        row = json.loads(summary.read_text())['episodes'][0]
        self.assertEqual(row['comparison'], dict(status='error', reason='encoding failed'))
        self.assertEqual([row[v]['status'] for v in batch.VARIANTS], ['passed', 'passed'])
        self.composer.side_effect = self.compose
        self.assertEqual(self.invoke(*args), 0)
        self.assertTrue(film.exists())
        self.assertEqual(self.runtime.call_count, 1)
        self.assertEqual(len(self.calls), 1)

    def test_refuses_to_mix_changed_inputs_or_concurrent_writers(self):
        self.assertEqual(self.invoke('--round','round_0012'), 0)
        original = self.dataset/'success/round_0012/episode.bag'
        original.write_text('changed measurements')
        with self.assertRaisesRegex(ValueError, '已更换'):
            self.invoke('--round','round_0012')
        summary = json.loads((self.output/'summary.json').read_text())
        self.assertEqual(summary['episodes'][0]['comparison']['status'], 'error')
        with batch.lock_output(self.output), self.assertRaisesRegex(RuntimeError, '已有进程'):
            self.invoke('--round','round_0019')

    def test_different_repair_manifests_use_distinct_resumable_output(self):
        args = ('--repaired-only', '--round', 'round_0019')
        manifest = self.dataset/'manifest.json'
        original = manifest.read_text()
        self.assertEqual(self.invoke(*args), 0)
        first_summary = (self.output/'summary.json').read_bytes()
        revised = json.loads(original)
        revised['revision'] = 2
        manifest.write_text(json.dumps(revised))
        self.assertEqual(self.invoke(*args), 0)
        other, = self.output.parent.glob(self.output.name + '__*')
        report = json.loads((other/'summary.json').read_text())
        self.assertEqual(other.name, self.output.name + '__' + report['manifest_sha256'][:12])
        self.assertEqual((self.output/'summary.json').read_bytes(), first_summary)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.invoke(*args), 0)
        manifest.write_text(original)
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(len(self.calls), 2)
        # Even a preexisting or colliding suffix cannot authorize a mismatched cache.
        report['manifest_sha256'] += 'invalid'
        (other/'summary.json').write_text(json.dumps(report))
        manifest.write_text(json.dumps(revised))
        with self.assertRaisesRegex(ValueError, '不匹配'):
            self.invoke(*args)

    def test_profiles_have_distinct_readable_paths_for_the_same_batch(self):
        manifest_path = self.dataset/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        for profile, method in [('relative_pose_correction', 'relative_pose_correction_v4'),
                                ('fitted_path_grasp', 'fitted_path_grasp_v1'),
                                ('endpoint_fixed_grasp', 'endpoint_grasp_v2'),
                                ('endpoint_preserve_pinch', 'endpoint_preserve_pinch_v2')]:
            with self.subTest(profile=profile):
                manifest['method'] = method
                manifest_path.write_text(json.dumps(manifest))
                args = ('--repaired-only', '--round', 'round_0012')
                self.assertEqual(self.invoke(*args), 0)
                folder = self.output.parent/f'replay_after_repair__{self.stamp}_{profile}'
                summary = json.loads((folder/'summary.json').read_text())
                self.assertEqual(summary['command_profile'], profile)
                self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(len(self.calls), 4)

    def test_resume_old_hashed_archive_only_for_its_own_manifest(self):
        args = ('--repaired-only', '--round', 'round_0012')
        self.assertEqual(self.invoke(*args), 0)
        summary = json.loads((self.output/'summary.json').read_text())
        old = self.output.parent/f"replay_after_repair__{self.stamp}__{summary['manifest_sha256'][:12]}"
        self.output.rename(old)
        self.assertEqual(self.invoke(*args), 0)
        self.assertFalse(self.output.exists())
        self.assertEqual(len(self.calls), 1)
        manifest = self.dataset/'manifest.json'
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), method='endpoint_fixed_grasp_v2')))
        self.assertEqual(self.invoke(*args), 0)
        self.assertEqual(len(self.calls), 2)
        self.assertTrue((old/'summary.json').exists())

    def test_skipped_rounds_in_group_totals(self):
        manifest = self.dataset/'manifest.json'
        revised = json.loads(manifest.read_text())
        revised['episodes'][-1]['status'] = 'ik_rejected'
        manifest.write_text(json.dumps(revised))
        self.assertEqual(self.invoke('--group','failure','--repaired-only'), 0)
        summary = json.loads((self.output/'summary.json').read_text())
        self.assertEqual(summary['by_collection_group']['failure']['rounds'], ['round_0019', 'round_0024'])
        self.assertEqual(summary['by_collection_group']['failure']['passed'], ['round_0019'])
        self.assertEqual(summary['by_collection_group']['failure']['skipped'], ['round_0024'])
        self.assertEqual(summary['skipped'], ['failure/round_0024 (ik_rejected)'])
        self.assert_terminal(
            '[1/1] failure/round_0019',
            '  原始任务失败，修复后数据回放成功',
            *self.EMPTY_SUCCESS,
            '',
            '原始任务失败2条',
            '修复失败1条，修复后数据回放成功1条，失败0条',
            '修复失败数据为round_0024',
            '修复后成功的数据为round_0019',
        )

    def test_selection_with_only_rejected_rounds_reports_both_collection_groups(self):
        manifest = self.dataset / 'manifest.json'
        revised = json.loads(manifest.read_text())
        for row in revised['episodes'][:2]:
            row['status'] = 'ik_rejected'
        manifest.write_text(json.dumps(revised))
        self.assertEqual(self.invoke('--round', 'round_0012', '--round', 'round_0019'), 1)
        self.replay_worker.assert_not_called()
        self.assert_terminal(
            '原始任务成功1条',
            '修复失败1条，修复后数据回放成功0条，失败0条',
            '修复失败数据为round_0012',
            '修复后失败的数据为无',
            '',
            '原始任务失败1条',
            '修复失败1条，修复后数据回放成功0条，失败0条',
            '修复失败数据为round_0019',
            '修复后成功的数据为无',
        )

    def test_prior_alignment_archives_are_preserved(self):
        self.output.mkdir(parents=True)
        historical = self.output/'summary.json'
        historical.write_text('{"initial_state_protocol":"old"}')
        self.assertEqual(self.invoke('--repaired-only', '--round', 'round_0012'), 0)
        aligned = self.output.with_name(self.output.name + '__aligned_v1')
        self.assertTrue((aligned/'summary.json').is_file())
        self.assertEqual(historical.read_text(), '{"initial_state_protocol":"old"}')
        self.assertEqual(self.invoke('--repaired-only', '--round', 'round_0012'), 0)
        self.assertEqual(len(self.calls), 1)

    def test_legacy_round_uses_original_scene_and_its_own_repaired_episode(self):
        episode = self.dataset/'success/round_0012'
        raw = self.root/'source'/('auto_sort_box_'+self.stamp)/'success/round_0012'
        raw.mkdir(parents=True)
        for name in ('episode_scene.xml','plan.json','episode.bag'):
            (raw/name).write_text(name)
        (episode/'report.json').write_text(json.dumps({'source': str(raw/'episode.bag')}))
        self.assertEqual(batch.input_paths('success/round_0012',episode,'original',1), (raw/'episode.bag',raw))
        self.assertEqual(batch.input_paths('success/round_0012',episode,'repaired',1), (episode/'episode.bag',raw))
        legacy = json.loads((self.dataset/'manifest.json').read_text())
        del legacy['layout_version']
        selected, skipped = batch.select_episodes(self.dataset, legacy, 'all', [])
        self.assertEqual(len(selected), 2)
        self.assertEqual(skipped, {'failure/round_0024': 'no_edit'})

    def test_docker_stages_only_external_round_inputs_and_separates_legacy_names(self):
        external = self.dataset/'success/round_0012'
        legacy_bag = self.root/'legacy_repair/episode.bag'
        legacy_bag.parent.mkdir()
        legacy_bag.write_bytes(b'repaired legacy action')
        workspace = self.root/'workspace'
        with patch.object(batch, 'WORKSPACE', workspace), patch.object(worker_runtime, 'WORKSPACE', workspace):
            for index, action in enumerate([external/'episode_repaired.bag', legacy_bag]):
                scratch = workspace/str(index)
                scratch.mkdir(parents=True)
                bag, scene = batch.stage_docker_inputs(action, external, scratch)
                self.assertNotEqual(bag, scene/'episode.bag')
                self.assertEqual(bag.read_bytes(), action.read_bytes())
                self.assertEqual({p.name for p in scene.iterdir()},
                                 {'episode.bag', 'episode_scene.xml', 'plan.json', 'initial_state.json', 'result.json'})
                for p in scene.iterdir():
                    self.assertEqual(p.read_bytes(), (external/p.name).read_bytes())
                self.assertEqual(batch.worker_path(bag, 'gpu'), str(batch.DOCKER_WS/bag.relative_to(workspace)))
                self.assertEqual(batch.worker_path(scene, 'gpu'), str(batch.DOCKER_WS/scene.relative_to(workspace)))
        with patch.object(batch, 'WORKSPACE', self.root):
            action = external/'episode_repaired.bag'
            self.assertEqual(batch.stage_docker_inputs(action, external, self.root/'unused'), (action, external))
            self.assertFalse((self.root/'unused').exists())
