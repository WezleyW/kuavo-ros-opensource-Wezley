"""Analysis outputs must use their own directory without overwriting reports."""
import contextlib
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import analyze_collect_demos as demonstrations
import report_collection_quality as quality

WORKSPACE=Path(__file__).resolve().parents[3]


class CollectionAnalysisOutputTests(unittest.TestCase):
    def failed_episode(self,root,name):
        directory=root/name/'failure/round_0000'
        directory.mkdir(parents=True)
        (directory/'result.json').write_text(json.dumps(dict(success=False,seed=3,error='test placement failure')))
        (directory.parent.parent/'config.json').write_text(json.dumps(dict(cumulative_noise_scale=1.2)))
        return directory

    def test_default_paths_use_beijing_date_and_separate_analysis_types(self):
        utc=datetime(2026,11,17,17,8,9,tzinfo=timezone.utc)
        base=Path('/workspace/rosbag/auto_sort_box/analysis/20261118_010809')
        self.assertEqual(demonstrations.default_output_directory('/workspace',utc),base/'human_demonstrations')
        self.assertEqual(quality.default_output_directory('/workspace',utc),base/'quality')

    def test_help_exposes_explicit_output_and_optional_baseline(self):
        for module,option in ((demonstrations,'--output'),(quality,'--output_dir')):
            with contextlib.redirect_stdout(io.StringIO()) as output,self.assertRaises(SystemExit) as raised:
                module.main(['--help'])
            self.assertEqual(raised.exception.code,0)
            self.assertIn(option,output.getvalue())
            self.assertNotIn('dev_validation_03',output.getvalue())

    def test_failed_only_report_works_without_baseline_and_does_not_overwrite_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);episode=self.failed_episode(root,'run');output=root/'analysis/quality'
            # Real MuJoCo Planner initialization; failed-episode reporting must
            # need neither rosbag Python nor a deleted historical baseline.
            with contextlib.redirect_stdout(io.StringIO()):
                code=quality.main(['--workspace',str(WORKSPACE),'--output_dir',str(output),str(episode)])
            self.assertEqual(code,0)
            report=json.loads((output/'report.json').read_text())
            self.assertIsNone(report['baseline'])
            self.assertEqual(report['successful_episodes'],0)
            self.assertEqual(report['attempted_episodes'],1)
            self.assertEqual(report['runs'][0]['cumulative_noise_scale'],1.2)
            self.assertFalse(report['plot_generated'])
            self.assertFalse((output/'motion_and_command_comparison.png').exists())
            self.assertEqual(report['timezone'],'Asia/Shanghai')
            stamp=datetime.fromisoformat(report['generated_at'])
            self.assertEqual(stamp.utcoffset(),timedelta(hours=8))
            self.assertEqual(report['date'],stamp.strftime('%Y-%m-%d'))
            self.assertEqual(sorted(p.name for p in output.iterdir()),['report.json'])
            report_bytes=(output/'report.json').read_bytes()
            with self.assertRaises(FileExistsError):
                quality.main(['--workspace',str(WORKSPACE),'--output_dir',str(output),str(episode)])
            self.assertEqual((output/'report.json').read_bytes(),report_bytes)

    def test_failed_baseline_has_no_trace_and_default_output_path_is_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);baseline=self.failed_episode(root,'baseline');episode=self.failed_episode(root,'run')
            output=root/'rosbag/auto_sort_box/analysis/20261117_150000/quality'
            with patch.object(quality,'default_output_directory',return_value=output) as default_path,\
                    contextlib.redirect_stdout(io.StringIO()):
                quality.main(['--workspace',str(WORKSPACE),'--baseline',str(baseline),str(episode)])
            default_path.assert_called_once()
            report=json.loads((output/'report.json').read_text())
            self.assertFalse(report['baseline']['success'])
            self.assertFalse(report['plot_generated'])
            self.assertFalse((root/'Research').exists())

    def test_demonstration_explicit_output_retained_without_reading_original_bags(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace=Path(tmp);target=workspace/'src/kuavo_sim_scenarios/config/human_teleop_profile.json'
            target.parent.mkdir(parents=True)
            profile={'cumulative_noise_scale':1.,'schema_version':3}
            target.write_text(json.dumps(profile))
            output=workspace/'chosen/human_demonstrations'
            with patch.object(demonstrations,'analyze',return_value=profile) as analyze,\
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(demonstrations.main(['--workspace',str(workspace),'--output',str(output)]),0)
            analyze.assert_called_once_with(workspace,output)
            self.assertEqual(json.loads(target.read_text()),profile)
            self.assertFalse((workspace/'Research').exists())


if __name__=='__main__':
    unittest.main()
