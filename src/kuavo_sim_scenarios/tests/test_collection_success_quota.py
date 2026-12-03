"""Exercise the collection loop and real bag validation without moving a robot."""
import contextlib
import io
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import collect_sort_box as collector
from test_collection_archiving import REQUIRED_TOPICS

try:
    import rosbag
    import rospy
    from rosgraph.roslogging import RosStreamHandler
    from std_msgs.msg import String
except ImportError:
    rosbag = None


@unittest.skipIf(rosbag is None, 'ROS rosbag, rospy and std_msgs required')
class CollectionSuccessQuotaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        (self.workspace/'rosbag').mkdir()
        self.output = self.workspace/'rosbag/run'
        self.data_root = self.workspace/'bimanual_grasp_data_repair/results/rosbag'

    def run_collection(self, outcomes, target=10, seed=41, *, use_default_dir=False, resume=False):
        prior = json.loads((self.output/'summary.json').read_text()) if resume else []
        next_seed = seed + len(prior)
        args = SimpleNamespace(
            workspace=self.workspace, resume=resume, origin_data_path=self.output if resume else None,
            data_path=self.data_root, output_dir=None if use_default_dir or resume else self.output, rounds=target,
            seed=seed, master_port=11361, host_uid=os.getuid(), host_gid=os.getgid(),
            grasp_std=[0., 0.], grasp_threshold=[0., 0.],
            box_position_std=[0., 0., 0.], box_position_threshold=[0., 0., 0.],
            target_position_std=[0., 0.], target_position_threshold=[0., 0.])
        attempts, recorders, tasks, services, processes = [], [], [], [], []

        def new_process(command, **kwargs):
            if command[0] == 'roslaunch':
                logs = Path(kwargs['env']['ROS_LOG_DIR'])
                scene = Path(command[-1].split(':=', 1)[1])
                self.assertEqual(logs, scene.parent/'ros_logs')
                logs.mkdir()
                (logs/'node.log').touch()
            process = Mock()
            process.poll.return_value = None
            processes.append(process)
            return process

        def new_recorder(_workspace, _directory):
            recorder = Mock()
            recorder.video.close.return_value = {'complete': True}
            recorders.append(recorder)
            return recorder

        def new_service(*_args, **_kwargs):
            service = Mock()
            services.append(service)
            return service

        def new_task(episode_args, directory):
            index = len(attempts)
            attempts.append((directory.name, episode_args.seed))
            # A buggy loop must not run forever after exhausting the fixture.
            outcome = outcomes[index] if index < len(outcomes) else 'unexpected_attempt'
            task = Mock(state={}, stage='test', peak_box_z=0.)
            tasks.append(task)

            def run(recorder):
                rospy.loginfo('Planning continuous whole-body sort_box, waist yaw free')
                if outcome in ('interrupt', 'unexpected_attempt'):
                    (directory/'episode.bag.active').write_bytes(b'partial test recording')
                    raise KeyboardInterrupt(outcome)
                topics = REQUIRED_TOPICS[:-1] if outcome == 'missing_topic' else REQUIRED_TOPICS
                with rosbag.Bag(str(directory/'episode.bag'), 'w') as bag:
                    for topic in topics:
                        bag.write(topic, String(data='test data'))
                if outcome == 'recorder_error':
                    recorder.stop.side_effect = RuntimeError('recorder did not save cleanly')
                if outcome == 'failure':
                    task.stage = 'transfer'
                    raise collector.PhysicalTaskFailure('box slipped during transport')
                return dict(success=True, physical_success=True)

            task.run.side_effect = run
            return task

        def episode_scene(_source, destination, _position, _yaw, _target):
            destination.write_text('<mujoco/>')
            return destination

        proxy = Mock()
        proxy.getPid.side_effect = [ConnectionRefusedError(), [1, '', 123]]
        stdout = io.StringIO()
        stderr = io.StringIO()
        ros_log = io.StringIO()
        with contextlib.ExitStack() as stack:
            clock = stack.enter_context(patch.object(collector, 'time', wraps=collector.time))
            clock.monotonic.side_effect = lambda: 500. + 3661. * len(attempts)
            stack.enter_context(patch.object(collector, 'parse_args', return_value=args))
            stack.enter_context(patch.object(collector.xmlrpc.client, 'ServerProxy', return_value=proxy))
            stack.enter_context(patch.object(collector.subprocess, 'run', return_value=SimpleNamespace(stdout='')))
            stack.enter_context(patch.object(collector.subprocess, 'Popen', side_effect=new_process))
            stop = stack.enter_context(patch.object(collector, 'stop_group'))
            stack.enter_context(patch.object(collector.signal, 'signal'))
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(rospy, 'init_node'))
            stack.enter_context(patch.object(rospy, 'Service', side_effect=new_service))
            stack.enter_context(patch.object(collector, 'Recorder', side_effect=new_recorder))
            stack.enter_context(patch.object(collector, 'Task', side_effect=new_task))
            sample = stack.enter_context(patch.object(collector, 'sample_episode',
                return_value={'box_position_world_m': [.65, 0., .752], 'box_yaw_deg': 0.,
                              'target_position_world_m': [1.05, 0., .6]}))
            stack.enter_context(patch.object(collector, 'write_episode_scene', side_effect=episode_scene))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            rosout = logging.getLogger('rosout')
            stack.enter_context(patch.object(rosout, 'handlers', [RosStreamHandler(), logging.StreamHandler(ros_log)]))
            stack.enter_context(patch.object(rosout, 'level', logging.INFO))
            code = collector.main()

        if use_default_dir:
            self.output, = (self.data_root/'auto_sort_box').iterdir()
        summaries = json.loads((self.output/'summary.json').read_text())
        progress = stdout.getvalue().splitlines()
        self.assertEqual(stderr.getvalue(), '')
        self.assertIn('Planning continuous whole-body', ros_log.getvalue())
        self.assertEqual(len(attempts), len(outcomes), 'collector stopped early or attempted an extra round')
        self.assertEqual([call.args[0] for call in sample.call_args_list],
                         list(range(next_seed, next_seed+len(outcomes))))
        self.assertEqual(summaries[:len(prior)], prior)
        self.assertEqual(len(summaries), len(prior) + len(outcomes))
        expected_lines = []
        expected_archives = {self.output/row['directory'] for row in prior if row['directory']}
        expected_round = len(expected_archives)
        for i, (entry, outcome) in enumerate(zip(summaries[len(prior):], outcomes)):
            name = 'round_%04d' % expected_round
            self.assertEqual(attempts[i], (name, next_seed+i))
            self.assertEqual((entry['round'], entry['seed']), (expected_round, next_seed+i))
            self.assertFalse((self.output/name).exists())
            if outcome in ('failure', 'interrupt'):
                self.assertIsNone(entry['directory'])
                self.assertFalse(entry['failure_bag_retention']['retained'])
                if outcome != 'interrupt':
                    expected_lines.append(f'{name} 箱子入盒失败且不满足录包条件，重新采集')
                continue
            status = '成功' if outcome == 'success' else '失败'
            # The test clock advances by 01:01:01 on every attempt, including discards.
            stamp = f'{i+1:02d}:{i+1:02d}:{i+1:02d}'
            expected_lines.append(f'{name} 箱子入盒{status}，当前用时{stamp}')
            group = 'success' if outcome == 'success' else 'failure'
            self.assertEqual(entry['directory'], f'{group}/{name}')
            archived = self.output/entry['directory']
            expected_archives.add(archived)
            self.assertTrue(archived.is_dir())
            self.assertTrue((archived/'ros_logs/node.log').is_file())
            saved = json.loads((archived/'result.json').read_text())
            self.assertEqual(saved['seed'], next_seed+i)
            self.assertEqual(saved['success'], entry['success'])
            expected_round += 1
        self.assertEqual(set(self.output.glob('*/round_*')), expected_archives)
        self.assertEqual(progress, expected_lines)
        for instance in recorders:
            instance.stop.assert_called_once_with()
        for instance in tasks:
            instance.close.assert_called_once_with()
        for instance in services:
            instance.shutdown.assert_called_once_with()
        # Every simulation is stopped, and the owned master is stopped last.
        self.assertEqual([call.args[0] for call in stop.call_args_list], processes[1:]+processes[:1])
        config = json.loads((self.output/'config.json').read_text())
        self.assertEqual(config['seed'], seed)
        self.assertEqual(config['rounds'], target)
        self.assertEqual(config['rounds_semantics'], 'successful_episodes')
        return code, summaries, progress

    def test_ten_successes_require_twenty_attempts_when_every_other_task_fails(self):
        code, summaries, progress = self.run_collection(['failure', 'success']*10)
        self.assertEqual(code, 0)
        self.assertEqual(sum(row['success'] for row in summaries), 10)
        self.assertEqual(len(list((self.output/'success').iterdir())), 10)
        self.assertEqual(list((self.output/'failure').iterdir()), [])
        self.assertEqual([row['seed'] for row in summaries if row['directory'] is None], list(range(41, 61, 2)))
        self.assertEqual(progress[-1], 'round_0009 箱子入盒成功，当前用时20:20:20')
        self.assertFalse(any((self.output/'failure').glob('*/episode.bag')))
        self.assertEqual(len(list((self.output/'success').glob('*/episode.bag'))), 10)

    def test_missing_camera_and_recorder_error_do_not_count_as_success(self):
        code, summaries, progress = self.run_collection(
            ['success', 'missing_topic', 'recorder_error', 'success'], target=2)
        self.assertEqual(code, 0)
        self.assertEqual([row['success'] for row in summaries], [True, False, False, True])
        self.assertEqual(progress[1], 'round_0001 箱子入盒失败，当前用时02:02:02')
        self.assertIn('/cam_r/color/image_raw/compressed', summaries[1]['error'])
        self.assertIn('recorder did not save cleanly', summaries[2]['error'])
        for index in (1, 2):
            self.assertTrue((self.output/('failure/round_%04d/episode.bag' % index)).is_file())

    def test_round_0010_retries_with_seed_899_and_advances_when_archived(self):
        outcomes = ['success']*10 + ['failure', 'failure', 'missing_topic', 'success']
        code, summaries, _ = self.run_collection(outcomes, target=11, seed=888)
        self.assertEqual(code, 0)
        self.assertEqual([(r['round'], r['seed'], r['directory']) for r in summaries[10:]], [
            (10, 898, None), (10, 899, None),
            (10, 900, 'failure/round_0010'), (11, 901, 'success/round_0011')])

    def test_interrupt_discards_unfinalized_attempt_and_stops_before_quota(self):
        code, summaries, progress = self.run_collection(['success', 'interrupt'])
        self.assertEqual(code, 2)
        self.assertEqual([row['success'] for row in summaries], [True, False])
        self.assertEqual(len(progress), 1)
        self.assertIsNone(summaries[-1]['directory'])
        self.assertEqual(summaries[-1]['error'], 'interrupt')

    def test_resume_keeps_original_bags_counts_successes_and_continues_seed_sequence(self):
        self.run_collection(['success', 'missing_topic', 'failure', 'interrupt'], target=3)
        first_bag = self.output/'success/round_0000/episode.bag'
        original = first_bag.read_bytes()
        code, history, _ = self.run_collection(['success', 'success'], target=3, resume=True)
        self.assertEqual(code, 0)
        self.assertEqual([(r['round'], r['seed']) for r in history[-2:]], [(2, 45), (3, 46)])
        self.assertEqual(first_bag.read_bytes(), original)
        self.assertEqual(sum(r['success'] for r in history), 3)
        self.assertFalse((self.output/'.pending_attempt.json').exists())
        self.assertFalse(self.data_root.exists())

    def test_one_success_stops_without_extra_attempt(self):
        code, summaries, progress = self.run_collection(['success'], target=1, use_default_dir=True)
        self.assertEqual(code, 0)
        self.assertEqual(len(summaries), 1)
        self.assertEqual(progress, ['round_0000 箱子入盒成功，当前用时01:01:01'])
        self.assertFalse(list((self.output/'failure').iterdir()))
        config = json.loads((self.output/'config.json').read_text())
        timestamp = config['collection_timestamp']
        self.assertRegex(timestamp, r'^\d{8}_\d{6}$')
        self.assertEqual(self.output, self.data_root/'auto_sort_box'/('auto_sort_box_' + timestamp))
        self.assertTrue((self.output/'success/round_0000/episode.bag').is_file())
        self.assertFalse((self.workspace/'rosbag/auto_sort_box').exists())
        with patch.object(collector.time, 'strftime', return_value=timestamp), self.assertRaises(FileExistsError):
            self.run_collection(['success'], target=1, use_default_dir=True)
        self.assertEqual(json.loads((self.output/'summary.json').read_text()), summaries)


if __name__ == '__main__':
    unittest.main()
