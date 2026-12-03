import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .. import collection_workflow as workflow, observed_bags


class CollectionWorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.source = root / 'data/auto_sort_box_20261125_125111'
        self.source.mkdir(parents=True)
        self.dataset = root / 'results/repaired_results/auto_sort_box_20261125_125111_repaired_relative_pose_correction'
        self.dataset.mkdir(parents=True)
        (self.dataset/'manifest.json').write_text('{}')
        self.original = ['--origin_data_path', str(self.source)]
        self.repaired = ['--repaired_data_path', str(self.dataset)]
        self.addCleanup(patch.stopall)
        patch.object(workflow, 'REPAIRED_RESULTS', self.dataset.parent).start()
        self.repair = patch.object(observed_bags, 'main', return_value=self.dataset).start()
        self.execute = patch.object(workflow.os, 'execv').start()

    def assert_replay(self, group, gui):
        _, call = self.execute.call_args.args
        self.assertEqual(Path(call[1]).name, 'replay_repaired_batch.py')
        self.assertEqual(call[2:], ['--dataset', str(self.dataset), '--origin_data_path', str(self.source),
                                    '--group', group, '--gui', gui])

    def test_default_runs_both_groups_headless(self):
        workflow.main(['repair_and_replay', *self.original])
        self.repair.assert_called_once_with([str(self.source), '--collector-stages', '--workers', '8',
                                            '--command_profile', 'relative_pose_correction', '--group', 'all'])
        self.assert_replay('all', 'false')

    def test_fitted_path_repair_and_replay_only_use_the_selected_archive(self):
        workflow.main(['repair', *self.original, '--command_profile', 'fitted_path_grasp'])
        self.assertIn('fitted_path_grasp', self.repair.call_args.args[0])
        fitted_archive = self.dataset.with_name('auto_sort_box_20261125_125111_repaired_fitted_path_grasp')
        fitted_archive.mkdir(parents=True)
        (fitted_archive/'manifest.json').write_text('{}')
        workflow.main(['repair_and_replay', *self.original, '--repair_success', 'false', '--repair_failure', 'false',
                       '--command_profile', 'fitted_path_grasp'])
        self.assertEqual(self.execute.call_args.args[1][3], str(fitted_archive))

    def test_only_four_named_profiles_with_separate_flat_archives(self):
        names = ('relative_pose_correction', 'fitted_path_grasp', 'endpoint_fixed_grasp', 'endpoint_preserve_pinch')
        self.assertEqual(workflow.COMMAND_PROFILES, names)
        for name in names:
            workflow.main(['repair', *self.original, '--command_profile', name])
            self.assertIn(name, self.repair.call_args.args[0])
            folder = workflow.repair_output(self.dataset.parent, '20261125_125111', name)
            self.assertEqual(folder, self.dataset.parent / ('auto_sort_box_20261125_125111_repaired_' + name))
            self.assertEqual(workflow.collection_timestamp(folder/'success/round_0001'), '20261125_125111')
        for old in ('rigid_prior','contact_trend','trajectory_trend','measured_path','measured_path_landing',
                    'smooth_grasp','endpoint_grasp','endpoint_grasp_new'):
            with self.subTest(old=old), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                workflow.main(['repair', *self.original, '--command_profile', old])

    def test_standalone_filters_and_gui(self):
        workflow.main(['repair', *self.original, '--repair_success', 'false'])
        self.assertEqual(self.repair.call_args.args[0][-2:], ['--group', 'failure'])
        self.execute.assert_not_called()
        workflow.main(['replay', *self.repaired, *self.original, '--replay_failure', 'FALSE', '--gui', 'TRUE'])
        self.assert_replay('success', 'true')

    def test_combined_independent_groups_and_skipped_stages(self):
        workflow.main(['repair_and_replay', *self.original, '--repair_failure', 'false',
                       '--replay_success', 'false', '--gui', 'true'])
        self.assertEqual(self.repair.call_args.args[0][-2:], ['--group', 'success'])
        self.assert_replay('failure', 'true')
        self.repair.reset_mock()
        workflow.main(['repair_and_replay', *self.original, '--repair_success', 'false', '--repair_failure', 'false'])
        self.repair.assert_not_called()
        self.assert_replay('all', 'false')
        self.execute.reset_mock()
        workflow.main(['repair_and_replay', *self.original, '--replay_success', 'false', '--replay_failure', 'false'])
        self.repair.assert_called_once()
        self.execute.assert_not_called()

    def test_standalone_replay_requires_both_paths(self):
        for incomplete in (self.repaired, self.original):
            with self.subTest(incomplete=incomplete), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                workflow.main(['replay', *incomplete])
        self.repair.assert_not_called()
        self.execute.assert_not_called()

    def test_disabling_all_work_and_invalid_booleans_are_rejected_before_work(self):
        for argv in (['repair', *self.original, '--repair_success', 'false', '--repair_failure', 'false'],
                     ['replay', *self.repaired, *self.original, '--replay_success', 'false', '--replay_failure', 'false'],
                     ['repair_and_replay', *self.original, '--repair_success', 'false', '--repair_failure', 'false',
                      '--replay_success', 'false', '--replay_failure', 'false'],
                     ['replay', *self.repaired, *self.original, '--gui', 'typo']):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                workflow.main(argv)
        self.repair.assert_not_called()
        self.execute.assert_not_called()

    def test_replay_without_repair_requires_existing_manifest(self):
        (self.dataset/'manifest.json').unlink()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            workflow.main(['repair_and_replay', *self.original, '--repair_success', 'false', '--repair_failure', 'false'])
        self.repair.assert_not_called()
        self.execute.assert_not_called()
