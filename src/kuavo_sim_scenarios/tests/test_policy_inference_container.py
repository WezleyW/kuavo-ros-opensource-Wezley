"""Container-path, result ownership and cancellation regressions for the inference client."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import logging
import os
import subprocess
import sys
import tempfile
import unittest

import yaml

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE))
from bimanual_grasp_data_repair.src.eval import inference_container, letools_client
from bimanual_grasp_data_repair.src.eval.auto_eval import write_client_config
from bimanual_grasp_data_repair.src.eval.inference_container import InferenceContainer, stop_client


class InferenceContainerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.home = self.root/'home'
        self.home.mkdir()
        self.client = InferenceContainer([
            dict(Type='bind', Source=str(self.home), Destination='/root/workspace', RW=True),
            dict(Type='bind', Source=str(WORKSPACE), Destination='/repo', RW=True),
        ])

    def test_private_config_and_client_paths_use_inference_container_mounts(self):
        repo = self.home/'LeTools-Learning'
        runner = repo/'kuavo_deploy/src/scripts/script_auto_test.py'
        runner.parent.mkdir(parents=True)
        runner.touch()
        config = self.home/'deploy.yaml'
        step = repo/'outputs/train/act_run/checkpoints/042000'
        bag = self.home/'data/start position.bag'
        host_settings = dict(inference=dict(go_bag_path=str(bag)))
        model = dict(checkpoint_directory=str(step))
        write_client_config(config, host_settings, model, SimpleNamespace(rounds=10, seed=1000),
                            round_count=4, container=self.client)
        values = yaml.safe_load(config.read_text())['inference']
        self.assertEqual(values['pretrained_path'], '/root/workspace/LeTools-Learning/outputs/train/act_run/checkpoints/042000')
        self.assertEqual(values['go_bag_path'], '/root/workspace/data/start position.bag')
        self.assertEqual((values['eval_episodes'],values['seed']), (4,1000))
        self.assertEqual(host_settings['inference']['go_bag_path'], str(bag))
        self.assertEqual(model['checkpoint_directory'], str(step))
        argv = self.client.command(repo, config, '/root/workspace/reports', 'http://127.0.0.1:11311')
        self.assertIn('LeTools', argv)
        self.assertIn('ROS_MASTER_URI=http://127.0.0.1:11311', argv)
        self.assertEqual(argv[-6], self.client.path(letools_client.__file__))
        self.assertEqual(argv[-5:], [self.client.path(runner),'--task','auto_test','--config','/root/workspace/deploy.yaml'])

    def test_modern_conda_python_uses_native_caller_lookup_in_stock_ros_logger(self):
        class OldRosLogger(logging.Logger):
            def findCaller(self, *args, **kwargs):
                raise AssertionError("Noetic's incompatible stack walk was used")

        roslogging = ModuleType('rosgraph.roslogging')
        roslogging.RospyLogger = OldRosLogger
        with patch.dict(sys.modules, {'rosgraph': ModuleType('rosgraph'), 'rosgraph.roslogging': roslogging}):
            with patch.object(sys, 'version_info', (3, 12)):
                letools_client.configure_ros_logging()
        log = OldRosLogger('stock-client-first-message')
        with self.assertLogs(log, level='WARNING') as records:
            log.warning('starting checkpoint')
        self.assertEqual(records.records[0].funcName, self._testMethodName)

    def test_unmounted_reports_are_copied_back_on_worker_exception(self):
        outside = self.root/'external'
        outside.mkdir()
        with self.assertRaisesRegex(RuntimeError, 'worker stopped'):
            with self.client.reports(outside, self.home) as path:
                self.assertEqual(path, '/root/workspace/client-reports')
                (self.home/'client-reports/evaluation_autotest.log').write_text('last judgement')
                raise RuntimeError('worker stopped')
        self.assertEqual((outside/'evaluation_autotest.log').read_text(), 'last judgement')

    def test_closing_host_pipe_stops_inference_and_its_child(self):
        worker = [sys.executable, '-B', str(Path(inference_container.__file__)),
                  'bash', '-c', 'sleep 60 & echo "$$ $!"; wait']
        proc = subprocess.Popen(worker, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(proc.stdout.close)
        try:
            parent, descendant = [int(i) for i in proc.stdout.readline().split()]
        finally:
            stop_client(proc)
        for pid in (parent, descendant):
            path = Path(f'/proc/{pid}/stat')
            if path.exists():
                self.assertEqual(path.read_text().split(') ',1)[1].split()[0], 'Z')
        self.assertIsNotNone(proc.returncode)


if __name__ == '__main__':
    unittest.main()
