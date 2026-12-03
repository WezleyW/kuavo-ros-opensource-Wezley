"""Reports must resolve run settings after success/failure archival."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from report_collection_quality import collection_configuration_path, summarize


class CollectionReportPathTests(unittest.TestCase):
    def make_failed_episode(self, directory):
        directory.mkdir(parents=True)
        (directory/'result.json').write_text(json.dumps(
            dict(success=False,seed=8,error='not inside container')))

    def test_archived_success_and_failure_share_run_configuration(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace=Path(temp)
            run=workspace/'rosbag/auto_sort_box/20261117_120000'
            failure=run/'failure/round_0001'
            self.make_failed_episode(failure)
            config=run/'config.json'
            config.write_text(json.dumps(dict(cumulative_noise_scale=1.7,grasp_std=[.01,.02])))
            # Configuration belongs to the run, not the result-category folder.
            (failure.parent/'config.json').write_text(json.dumps(dict(cumulative_noise_scale=99)))
            for category in ('success','failure'):
                self.assertEqual(collection_configuration_path(run/category/'round_0001'),config)
            summary,trace=summarize(failure,workspace,None)
            self.assertEqual(summary['cumulative_noise_scale'],1.7)
            self.assertEqual(summary['grasp_std'],[.01,.02])
            self.assertEqual(summary['path'],'rosbag/auto_sort_box/20261117_120000/failure/round_0001')
            self.assertIsNone(trace)

    def test_legacy_flat_layout_and_noise_scale_still_load(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace=Path(temp)
            directory=workspace/'legacy/round_0000'
            self.make_failed_episode(directory)
            config=directory.parent/'config.json'
            config.write_text(json.dumps(dict(noise_scale=.5)))
            summary,_=summarize(directory,workspace,None)
            self.assertEqual(collection_configuration_path(directory),config)
            self.assertEqual(summary['cumulative_noise_scale'],.5)

    def test_failed_finalized_and_unfinished_recordings_are_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace=Path(temp)
            directory=workspace/'run/failure/round_0000'
            self.make_failed_episode(directory)
            (directory/'episode.bag').write_bytes(b'preserved failed recording')
            (directory/'episode_2.bag.active').write_bytes(b'unfinished')
            summary,_=summarize(directory,workspace,None)
            self.assertTrue(summary['failed_recording_retained'])
            self.assertEqual(summary['recorded_bag_files'],['episode.bag'])
            self.assertEqual(summary['unfinished_bag_files'],['episode_2.bag.active'])
            self.assertNotIn('failed_bags_deleted',summary)
            self.assertEqual((directory/'episode.bag').read_bytes(),b'preserved failed recording')

    def test_startup_failure_without_bag_does_not_claim_deletion(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace=Path(temp)
            directory=workspace/'run/failure/round_0000'
            self.make_failed_episode(directory)
            summary,_=summarize(directory,workspace,None)
            self.assertFalse(summary['failed_recording_retained'])
            self.assertEqual(summary['recorded_bag_files'],[])
            self.assertEqual(summary['unfinished_bag_files'],[])
            self.assertNotIn('failed_bags_deleted',summary)
            self.assertEqual(summary['cumulative_noise_scale'],0.)


if __name__=='__main__':
    unittest.main()
