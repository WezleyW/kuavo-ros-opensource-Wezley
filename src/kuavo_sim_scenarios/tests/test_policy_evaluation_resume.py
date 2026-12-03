"""Exercise host resume and simulated worker scoring with real per-round files."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from bimanual_grasp_data_repair.src.eval import auto_eval
from bimanual_grasp_data_repair.src.eval.trials import MAX_ATTEMPTS, TrialUnavailable
from evaluate_sort_box import parse_args, run_trials


class ResumeBatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / 'custom-results'
        self.output.mkdir()
        self.args = parse_args(['--rounds', '4', '--seed', '1000', '--gui', 'false'])
        self.args.resume = True
        self.args.output_dir = self.output
        self.models = []
        for step in ('030000', '050000'):
            checkpoint = Path(temp.name) / 'checkpoints' / step
            self.models.append(dict(evaluation_name=f'act_20261126_192857_original_{step}',
                                    checkpoint_directory=str(checkpoint),
                                    model_directory=str(checkpoint / 'pretrained_model')))
        exists = Path.exists
        self.enter_patch(patch.object(Path, 'exists',
                                      lambda path: path != Path('/.dockerenv') and exists(path)))
        self.enter_patch(patch.object(auto_eval, 'BATCH_LOCK_DIRECTORY', Path(temp.name)))
        self.enter_patch(patch.object(auto_eval, 'check_replay_idle'))
        self.enter_patch(patch.object(auto_eval.time, 'sleep'))
        self.inference = self.enter_patch(patch.object(auto_eval.InferenceContainer, 'connect'))
        self.runtime = self.enter_patch(patch.object(auto_eval, 'check_runtime', return_value='sim'))
        self.docker = self.enter_patch(patch.object(auto_eval.subprocess, 'check_output', return_value='host'))
        self.session = self.enter_patch(patch.object(auto_eval, 'run_session', side_effect=self.simulate))
        self.seeds = []

    def enter_patch(self, context):
        value = context.start()
        self.addCleanup(context.stop)
        return value

    def score(self, args, output, model, numbers):
        gate = Mock()
        gate.ros.is_shutdown.return_value = False
        def trial(directory, seed, gui, gate, save_initial):
            self.seeds.append((model['evaluation_name'], seed))
            return dict(status='success' if seed % 2 else 'task_failure', reason='physical score')
        run_trials(args, output, gate, trial, training=model, numbers=numbers)

    def simulate(self, args, base, model, max_steps, container, output, numbers, session):
        self.score(args, output, model, numbers)

    def make_progress(self, model, numbers):
        output = self.output / model['evaluation_name']
        output.mkdir()
        with redirect_stdout(io.StringIO()):
            self.score(self.args, output, model, numbers)
        self.seeds.clear()
        return output

    def run_batch(self):
        with redirect_stdout(io.StringIO()):
            auto_eval.run_batch(self.args, {}, 1000, self.models)

    def test_resumes_holes_and_each_checkpoint_independently(self):
        first, second = self.models
        first_dir = self.make_progress(first, [1, 3])
        self.make_progress(second, [2])
        scored = first_dir / 'round_0001/result.json'
        snapshot = scored.read_bytes()
        interrupted = first_dir / 'round_0002'
        interrupted.mkdir()
        (interrupted / 'result.json').write_text(json.dumps(dict(
            round=2, seed=1001, directory='round_0002', status='interrupted')))
        self.run_batch()
        self.assertEqual(self.seeds, [(first['evaluation_name'], seed) for seed in (1001, 1003)] +
                         [(second['evaluation_name'], seed) for seed in (1000, 1002, 1003)])
        self.assertEqual(scored.read_bytes(), snapshot)
        for model in self.models:
            summary = json.loads((self.output / model['evaluation_name'] / 'summary.json').read_text())
            self.assertEqual((summary['status'], summary['completed'], summary['successes']),
                             ('complete', 4, 2))

    def test_all_scored_skips_docker_and_inference_even_with_stale_summary(self):
        for model in self.models:
            output = self.make_progress(model, [1, 2, 3, 4])
            path = output / 'summary.json'
            summary = json.loads(path.read_text())
            summary.update(status='running', completed=3)
            path.write_text(json.dumps(summary))
        self.run_batch()
        self.inference.assert_not_called()
        self.runtime.assert_not_called()
        self.docker.assert_not_called()
        self.session.assert_not_called()
        for model in self.models:
            summary = json.loads((self.output / model['evaluation_name'] / 'summary.json').read_text())
            self.assertEqual((summary['status'], summary['completed']), ('complete', 4))

    def test_inference_preflight_precedes_seed_reset_and_simulation(self):
        output = self.make_progress(self.models[0], [1])
        summary = output / 'summary.json'
        previous = summary.read_bytes()
        self.args.seed += 5
        self.inference.return_value.preflight.side_effect = RuntimeError('LeTools: letools 环境尚未就绪')
        with self.assertRaisesRegex(RuntimeError, 'LeTools'):
            self.run_batch()
        self.assertEqual(summary.read_bytes(), previous)
        self.assertTrue((output / 'round_0001/result.json').is_file())
        self.runtime.assert_not_called()
        self.session.assert_not_called()

    def test_retries_unscored_seed_after_other_checkpoint(self):
        self.args.rounds = 1
        attempts = []
        first, second = self.models
        def transient_error(args, base, model, max_steps, container, output, numbers, session):
            attempts.append(model['evaluation_name'])
            if model == first and attempts.count(first['evaluation_name']) <= MAX_ATTEMPTS:
                raise TrialUnavailable('temporary simulator outage')
            self.score(args, output, model, numbers)
        self.session.side_effect = transient_error
        self.run_batch()
        self.assertEqual(attempts, [first['evaluation_name']] * MAX_ATTEMPTS +
                         [second['evaluation_name'], first['evaluation_name']])
        self.assertEqual(self.seeds, [(second['evaluation_name'], 1000), (first['evaluation_name'], 1000)])


if __name__ == '__main__':
    unittest.main()
