"""Verify checkpoint/seed ownership for historical flat and numbered evaluations."""
import json
from pathlib import Path
import tempfile
import unittest

from bimanual_grasp_data_repair.src.eval.checkpoints import prepare_evaluation_directory
from bimanual_grasp_data_repair.src.eval.trials import read_rounds


class ResumeDirectoriesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = {'evaluation_name': 'act_example_050000',
                      'model_directory': '/models/train_a/checkpoints/050000/pretrained_model'}
        self.batch = self.root / self.model['evaluation_name']
        self.placement = {'target_position_std': [0, 0]}

    def select(self, seed=1000, resume=True):
        return prepare_evaluation_directory(self.root, self.model, resume=resume, rounds=4, seed=seed)

    def save(self, directory, seed=1000, model=None, rounds=(), protocol='sort_box_policy_reset_v2'):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'summary.json').write_text(json.dumps(
            dict(training_dataset=model or self.model, seed=seed, placement=self.placement)))
        for number, status in rounds:
            key = f'round_{number:04d}'
            (directory/key).mkdir()
            (directory/key/'result.json').write_text(json.dumps(dict(
                round=number, seed=seed + number - 1, directory=key, status=status,
                initial_state={'protocol': protocol})))

    def test_more_scored_rows_then_newest_wins_across_existing_runs(self):
        complete = [(n, 'success' if n < 3 else 'task_failure') for n in range(1, 5)]
        self.save(self.batch, rounds=complete)
        newer = self.batch / 'run_002'
        self.save(newer, rounds=[(2, 'error'), (3, 'success')])
        (newer/'round_0004').mkdir()
        self.assertEqual(self.select(), (self.batch, 'resume'))
        self.assertEqual(set(read_rounds(newer, 4, 1000)), {2, 3})
        self.save(self.batch/'run_003', rounds=complete)
        self.assertEqual(self.select(), (self.batch/'run_003', 'resume'))

    def test_changed_seed_resets_only_owned_files_in_selected_run(self):
        self.save(self.batch, rounds=[(1, 'success')])
        (self.batch/'log').mkdir()
        (self.batch/'letools.log').touch()
        (self.batch/'my-notes.txt').touch()
        other = dict(self.model, model_directory='/different/model')
        nested = self.batch/'run_002'
        self.save(nested, model=other, rounds=[(1, 'task_failure')])
        old = (nested/'summary.json').read_bytes()
        self.assertEqual(self.select(234), (self.batch, 'reset'))
        self.assertEqual((nested/'summary.json').read_bytes(), old)
        self.assertEqual(sorted(p.name for p in self.batch.iterdir()), ['my-notes.txt', 'run_002'])

    def test_unidentified_results_and_other_checkpoints_are_preserved(self):
        self.batch.mkdir()
        self.assertEqual(self.select(), (self.batch/'run_002', 'new'))
        self.save(self.batch, model=dict(self.model, model_directory='/different/model'))
        self.save(self.batch/'run_002', model=dict(self.model, model_directory='/models/train_b/checkpoints/050000'), rounds=[(4, 'success')])
        self.assertEqual(self.select(), (self.batch/'run_003', 'new'))
        self.assertTrue((self.batch/'run_002/round_0004/result.json').is_file())
        self.assertEqual(self.select(resume=False), (self.batch/'run_004', 'new'))

    def test_same_seed_reuses_historic_results_without_latest_metadata(self):
        self.save(self.batch, rounds=[(1, 'success')], protocol='historic-v1')
        record = json.loads((self.batch/'summary.json').read_text())
        del record['placement']
        step = str(Path(self.model['model_directory']).parent)
        for field, value in [('checkpoint_directory', step), ('pretrained_path', step+'/pretrained_model')]:
            record['training_dataset'] = {field: value}
            (self.batch/'summary.json').write_text(json.dumps(record))
            self.assertEqual(self.select(), (self.batch, 'resume'))
        record['training_dataset'] = {'pretrained_path': '/models/train_a/checkpoints/last'}
        (self.batch/'summary.json').write_text(json.dumps(record))
        self.assertEqual(self.select(5), (self.batch/'run_002', 'new'))
        self.assertTrue((self.batch/'round_0001/result.json').is_file())

    def test_invalid_seed_rows_are_not_carried_forward(self):
        self.save(self.batch, rounds=[(2, 'success')])
        path = self.batch/'round_0002/result.json'
        row = json.loads(path.read_text())
        row['seed'] = 888
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, 'seed'):
            self.select()

    def test_never_follows_a_link_during_resume_or_reset(self):
        outside = self.root/'outside'
        outside.mkdir()
        (outside/'keep').touch()
        self.batch.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.select()
        self.batch.unlink()
        self.save(self.batch)
        (self.batch/'round_0001').symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.select()
        self.assertEqual(self.select(234), (self.batch, 'reset'))
        self.assertTrue((outside/'keep').exists())


if __name__ == '__main__':
    unittest.main()
