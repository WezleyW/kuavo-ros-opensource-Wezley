"""Exercise startup configuration and interrupted commits without launching ROS."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE/'src/kuavo_sim_scenarios/scripts'))
import collect_sort_box as collector
from collection_batch import resume_history, write_json, write_summary


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.batch = self.root/'original_batch'
        self.stage = self.batch/'round_0000'
        self.marker = self.batch/'.pending_attempt.json'
        (self.batch/'success').mkdir(parents=True)
        (self.batch/'failure').mkdir()
        write_summary(self.batch, [])
        self.idle = Mock()
        self.config = self.root/'config.yaml'
        self.config.write_text(yaml.safe_dump(dict(rounds=50, seed=331, resume=True,
                                                 origin_data_path=str(self.batch), pinch_mean=.08)))
        args = collector.parse_args(['--config', str(self.config), '--resume', 'false'])
        snapshot = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        snapshot.update(rounds_semantics='successful_episodes', box_position_yaw_unit='rad')
        write_json(self.batch/'config.json', snapshot)

    def staged_result(self):
        self.stage.mkdir()
        (self.stage/'episode.bag').write_bytes(b'previously validated bag')
        (self.stage/'task_result.txt').write_text('success\n')
        write_json(self.stage/'result.json', dict(success=True, seed=331,
                   directory='success/round_0000', bag_files=['episode.bag']))

    def test_staged_result_can_be_recovered_before_or_after_archive_rename(self):
        self.staged_result()
        rows = resume_history(self.batch, 331, self.idle)
        self.assertTrue(rows[0]['success'])
        archived = self.batch/rows[0]['directory']
        original = (archived/'episode.bag').read_bytes()
        # Emulate death immediately after archive rename but before summary commit.
        write_summary(self.batch, [])
        write_json(self.marker, dict(round=0, seed=331))
        self.assertEqual(resume_history(self.batch, 331, self.idle), rows)
        # Emulate death after summary commit but before removing the marker.
        write_json(self.marker, dict(round=0, seed=331))
        self.assertEqual(resume_history(self.batch, 331, self.idle), rows)
        self.assertFalse(self.marker.exists())
        self.assertEqual((archived/'episode.bag').read_bytes(), original)

    def test_interrupted_partial_round_advances_seed_and_reuses_round(self):
        self.stage.mkdir()
        write_json(self.stage/'randomization.json', {'seed': 331})
        (self.stage/'episode.bag.active').write_bytes(b'partial')
        with self.assertRaises(RuntimeError):
            resume_history(self.batch, 331, Mock(side_effect=RuntimeError('ROS still running')))
        self.assertTrue(self.stage.exists())
        rows = resume_history(self.batch, 331, self.idle)
        self.assertEqual((rows[0]['seed'], rows[0]['round'], rows[0]['directory']), (331, 0, None))
        self.assertFalse(self.stage.exists())
        write_json(self.marker, dict(round=0, seed=332))  # killed before mkdir or after discard
        rows = resume_history(self.batch, 331, self.idle)
        self.assertEqual([r['seed'] for r in rows], [331, 332])
        self.assertEqual(resume_history(self.batch, 331, self.idle), rows)

    def test_missing_archive_fails_without_touching_history(self):
        self.staged_result()
        rows = resume_history(self.batch, 331, self.idle)
        (self.batch/rows[0]['directory']/'episode.bag').unlink()
        with self.assertRaises(ValueError):
            resume_history(self.batch, 331, self.idle)
        self.assertEqual(json.loads((self.batch/'summary.json').read_text()), rows)

    def test_yaml_and_cli_precedence_and_absolute_host_path(self):
        with patch.dict(os.environ, {'KUAVO_HOST_WORKSPACE': '/example/host/checkout'}):
            self.assertEqual(collector.workspace_path('/example/host/checkout/rosbag/a', WORKSPACE),
                             WORKSPACE/'rosbag/a')
        cli = ['--config', str(self.config)]
        self.assertEqual(collector.parse_args(cli + ['--rounds', '60']).rounds, 60)
        self.config.write_text(self.config.read_text().replace('seed: 331', 'seed: 99'))
        self.assertEqual(collector.parse_args(cli).seed, 331)
        fresh = collector.parse_args(cli + ['--resume', 'false', '--pinch_mean', '.09'])
        self.assertEqual((fresh.seed, fresh.pinch_mean), (99, .09))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            collector.parse_args(cli + ['--seed', '99'])
        self.config.write_text('resume: true\norigin_data_path: null\n')
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            collector.parse_args(cli)
        self.assertIn('origin_data_path', err.getvalue())
        self.assertFalse(collector.parse_args(cli + ['--output_dir', str(self.root/'new')]).resume)

    def test_fresh_data_path_resolves_from_workspace_and_cli_overrides_yaml(self):
        self.config.write_text('data_path: bimanual_grasp_data_repair/results/rosbag\nresume: false\n')
        argv = ['--config', str(self.config)]
        self.assertEqual(collector.parse_args(argv).data_path,
                         WORKSPACE/'bimanual_grasp_data_repair/results/rosbag')
        self.assertEqual(collector.parse_args(argv + ['--data_path', 'other']).data_path, WORKSPACE/'other')
        self.assertEqual(collector.parse_args([]).data_path, WORKSPACE/'rosbag')

    def test_target_already_met_exits_before_starting_ros(self):
        self.staged_result()
        resume_history(self.batch, 331, self.idle)
        # An archived batch predating data_path must also be resumable.
        snapshot = json.loads((self.batch/'config.json').read_text())
        snapshot.pop('data_path', None)
        write_json(self.batch/'config.json', snapshot)
        ignored_root = self.root/'unused_new_collection_root'
        with self.config.open('a') as stream:
            stream.write(f'data_path: {ignored_root}\n')
        args = collector.parse_args(['--config', str(self.config), '--rounds', '1'])
        args.workspace = self.root
        before = (self.batch/'config.json').read_bytes(), (self.batch/'summary.json').read_bytes()
        with patch.object(collector, 'parse_args', return_value=args), \
                patch.object(collector, 'collect_episodes', side_effect=AssertionError('started ROS')), \
                patch.object(collector, 'check_simulation_idle', side_effect=AssertionError('probed ROS')):
            self.assertEqual(collector.main(), 0)
        self.assertEqual(before, ((self.batch/'config.json').read_bytes(), (self.batch/'summary.json').read_bytes()))
        self.assertFalse((self.batch/'master.log').exists())
        self.assertFalse(ignored_root.exists())


if __name__ == '__main__':
    unittest.main()
