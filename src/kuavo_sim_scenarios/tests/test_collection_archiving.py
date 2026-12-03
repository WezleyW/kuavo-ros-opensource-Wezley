"""Verify success and failure archiving after recording and classification."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from collect_sort_box import JOINTS, audit_reference_stream, failure_bag_retention, finalize_episode, write_summary
from types import SimpleNamespace

try:
    import rosbag
    from std_msgs.msg import String
except ImportError:
    rosbag = None


# The validation contract is presence of these recorded streams; message type
# validation belongs to ROS publishers, so small String payloads suffice here.
REQUIRED_TOPICS = [
    '/sensors_data_raw', '/sg100_hand_state', '/sg100_hand_command',
    '/mm/teleop_tcp_target', '/whole_body_velocity_ik/reference/shm_mirror',
    '/joint_cmd', '/cam_h/color/image_raw/compressed',
    '/cam_l/color/image_raw/compressed', '/cam_r/color/image_raw/compressed',
]


class FormalReferenceAuditTests(unittest.TestCase):
    def stream(self, seqs, step_ns=2_000_000):
        for i, seq in enumerate(seqs):
            ns = 10_000_000_000+i*step_ns
            msg = SimpleNamespace(
                reference_seq=seq, header=SimpleNamespace(stamp=SimpleNamespace(to_nsec=lambda: ns)),
                producer_instance='ik', session_id=42, generation=1, valid=True,
                takeover_active=True, base_feedback_valid=True, session_anchor_valid=True,
                safety_braking=False, authority_state=2, AUTHORITY_ACTIVE=2, dof_layout_version=1,
                dof_names=['base_x','base_y','base_yaw']+JOINTS, q=[0.]*21, dq=[0.]*21, ddq=[0.]*21)
            yield None,msg,None

    def test_every_reference_in_original_order_and_real_time(self):
        info=audit_reference_stream(self.stream(range(10,61)), 10.01, 10.08)
        self.assertEqual(info['frames'],51)
        self.assertEqual(info['measured_hz'],500.)
        self.assertEqual(info['last_reference_seq'],60)
        self.assertAlmostEqual(info['max_header_delta_s'],.002)

    def test_missing_decimated_out_of_order_late_or_truncated(self):
        for seqs, delta_ns, boundary, last, error in (
                ([1,2,4],2_000_000,10.,None,'discontinuity'),
                (range(10,61,5),10_000_000,10.,None,'discontinuity'),
                ([1,2,1],2_000_000,10.,None,'discontinuity'),
                (range(5),10_000_000,10.,None,'measured'),
                (range(5),2_000_000,9.99,None,'bracket'),
                (range(5),2_000_000,10.,10.1,'entire motion')):
            with self.subTest(error=error,seqs=seqs), self.assertRaisesRegex(ValueError,error):
                audit_reference_stream(self.stream(seqs,delta_ns),boundary,last)

    def test_session_and_validity_checked_on_every_frame(self):
        def corrupt(field,value):
            for topic,msg,stamp in self.stream(range(50)):
                if msg.reference_seq==3:
                    setattr(msg,field,value)
                yield topic,msg,stamp
        for field,value in [('generation',2),('takeover_active',False),('q',[float('nan')]*21)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_reference_stream(corrupt(field,value),10.)


class FailureBagRetentionTests(unittest.TestCase):
    def evaluate(self, *, release_time=19., command_spread=.12, measured_spread=.09,
                 held=(20., 25.), final_offset=(.01, 0.), floor_support=7., hand_load=0.,
                 approach_offset=(0., 0.), held_height=.006, initial_floor_support=3., malformed=False):
        # A 30 cm cube leaning 20 degrees can reach the floor with one edge
        # and bear against the rim while its centre remains inside the cavity.
        angle = math.radians(20.)
        c, s = math.cos(angle), math.sin(angle)
        rotation = [1., 0., 0., 0., c, -s, 0., s, c]
        shell = {'p': [1.05, -.01, .60], 'R': [1.,0.,0.,0.,1.,0.,0.,0.,1.]}
        height = .60 + .02 + .15 * (c+s)
        cx, cy, _ = shell['p']
        box = {'p': [cx + final_offset[0], cy + final_offset[1], height], 'R': rotation}
        carrying_box = dict(box, p=[cx + approach_offset[0], cy + approach_offset[1], height+held_height])
        contacts = {'bottom': floor_support, 'left': hand_load, 'right': 0., 'walls': 2.}
        result = {'success': False, 'physical_success': False, 'stage': 'verify',
                  'final_state': {'bodies': {'sort_box': box, 'sort_container': shell}, 'contacts': contacts}}
        rows = [
            dict(stage='lower', trajectory_time=18.56, sim_time=23.5, box=carrying_box,
                 contacts={'left': held[0], 'right': held[1], 'bottom': initial_floor_support, 'walls': 2.},
                 command_hand_gap_m=.38, measured_hand_gap_m=.41),
            dict(stage='release', trajectory_time=release_time, sim_time=24., box=box,
                 contacts=contacts, command_hand_gap_m=.38+command_spread,
                 measured_hand_gap_m=.41+measured_spread)]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'episode.bag').touch()
            (directory/'plan.json').write_text(json.dumps({'phase_times': {'lower': 18.6, 'release': 21.2}}))
            (directory/'commands.jsonl').write_text(
                '{bad' if malformed else ''.join(json.dumps(row)+'\n' for row in rows))
            return failure_bag_retention(directory, result)

    def test_released_tilted_carton_in_cavity_is_retained(self):
        self.assertTrue(self.evaluate()['retained'])

    def test_opening_above_the_target_requires_a_low_enough_held_box(self):
        for height, retained in ((.0799, True), (.0801, False)):
            with self.subTest(height=height):
                self.assertEqual(self.evaluate(held_height=height, initial_floor_support=0.)['retained'], retained)

    def test_horizontal_limit_is_50_mm_per_axis_during_lowering_and_at_the_end(self):
        for field in ('approach_offset', 'final_offset'):
            for offset, retained in (((.05, -.05), True), ((-.05, .05), True),
                                     ((-.0501, 0.), False), ((0., .0501), False)):
                with self.subTest(field=field, offset=offset):
                    self.assertEqual(self.evaluate(**{field: offset})['retained'], retained)

    def test_opening_requires_measured_and_commanded_motion_after_release_gate(self):
        for changes in ({'release_time': 18.6}, {'command_spread': .002},
                        {'measured_spread': .002}, {'held': (20., 0.)}):
            with self.subTest(**changes):
                decision = self.evaluate(**changes)
                self.assertFalse(decision['retained'])
                self.assertTrue(decision['reason'])

    def test_missing_placement_or_unconfirmed_telemetry_discards_bag(self):
        for changes in ({'final_offset': (.12, 0.)}, {'floor_support': 0.}, {'hand_load': 3.},
                        {'approach_offset': (-.4, 0.)}, {'malformed': True}):
            with self.subTest(**changes):
                self.assertFalse(self.evaluate(**changes)['retained'])


class CollectionArchivingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)/'20261117_120000'
        self.output.mkdir()

    def episode(self, index=0):
        directory = self.output/('round_%04d' % index)
        directory.mkdir()
        (directory/'commands.jsonl').write_text('{"stage":"transfer"}\n')
        (directory/'simulation.log').write_text('episode diagnostic\n')
        (directory/'plan.json').write_text('{"schema_version":4}\n')
        return directory

    def write_bag(self, directory, topics=REQUIRED_TOPICS):
        path = directory/'episode.bag'
        with rosbag.Bag(str(path), 'w') as bag:
            for topic in topics:
                bag.write(topic, String(data='recorded content for '+topic))
        return path

    def archived(self, summary):
        return self.output/summary['directory']

    def assert_discarded(self, summary, directory, reason):
        self.assertFalse(summary['success'])
        self.assertIsNone(summary['directory'])
        self.assertEqual(summary['bag_files'], [])
        self.assertFalse(summary['failure_bag_retention']['retained'])
        self.assertEqual(summary['failure_bag_retention']['reason'], reason)
        self.assertFalse(directory.exists())
        self.assertFalse((self.output/'failure'/directory.name).exists())

    @unittest.skipIf(rosbag is None, 'ROS rosbag and std_msgs required')
    def test_success_moves_full_episode_without_modifying_recorded_data(self):
        directory = self.episode()
        self.write_bag(directory)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in directory.iterdir()}
        result = dict(success=True, seed=1)
        summary = finalize_episode(self.output, directory, 0, result)
        self.assertEqual(summary['directory'], 'success/round_0000')
        self.assertTrue(summary['success'])
        self.assertFalse(directory.exists())
        archived = self.archived(summary)
        for name, digest in hashes.items():
            self.assertEqual(hashlib.sha256((archived/name).read_bytes()).hexdigest(), digest)
        self.assertEqual((archived/'task_result.txt').read_text(), 'success\n')
        saved = json.loads((archived/'result.json').read_text())
        self.assertEqual(saved['bag_files'], ['episode.bag'])
        self.assertEqual(set(saved['recorded_topics']), set(REQUIRED_TOPICS))
        self.assertEqual(saved['directory'], summary['directory'])
        with rosbag.Bag(str(archived/'episode.bag')) as bag:
            self.assertEqual(bag.get_message_count(), len(REQUIRED_TOPICS))

    @unittest.skipIf(rosbag is None, 'ROS rosbag and std_msgs required')
    def test_late_missing_topic_failure_preserves_finalized_bag(self):
        directory = self.episode(1)
        log_dir = directory/'ros_logs'/'simulation'
        log_dir.mkdir(parents=True)
        (log_dir/'node.log').write_text('ROS node diagnostics')
        (directory/'ros_logs/latest').symlink_to(log_dir)
        bag = self.write_bag(directory, REQUIRED_TOPICS[:-1])
        original = bag.read_bytes()
        # A completed robot motion is insufficient if a required camera failed.
        result = dict(success=True, physical_success=True, seed=2)
        summary = finalize_episode(self.output, directory, 1, result)
        self.assertFalse(summary['success'])
        self.assertEqual(summary['directory'], 'failure/round_0001')
        self.assertIn('/cam_r/color/image_raw/compressed', summary['error'])
        archived = self.archived(summary)
        self.assertEqual((archived/'episode.bag').read_bytes(), original)
        saved = json.loads((archived/'result.json').read_text())
        self.assertTrue(saved['failure_bag_retention']['retained'])
        self.assertIn('/cam_r/color/image_raw/compressed', saved['recording_validation_error'])
        self.assertEqual(saved['bag_files'], ['episode.bag'])
        self.assertEqual(summary['bag_files'], saved['bag_files'])
        self.assertEqual((archived/'task_result.txt').read_text(), 'failure\n')
        self.assertEqual((archived/'ros_logs/simulation/node.log').read_text(), 'ROS node diagnostics')
        self.assertFalse((archived/'ros_logs/latest').is_symlink())
        self.assertFalse((self.output/'success/round_0001').exists())

    @unittest.skipIf(rosbag is None, 'ROS rosbag and std_msgs required')
    def test_drop_during_transfer_discards_entire_round(self):
        directory = self.episode()
        self.write_bag(directory)
        (directory/'cam_h.mp4').write_bytes(b'original video')
        logs = directory/'ros_logs/simulation'
        logs.mkdir(parents=True)
        (logs/'node.log').write_text('ROS node diagnostics')
        previous = self.output/'failure/round_0099'
        previous.mkdir(parents=True)
        (directory/'previous').symlink_to(previous)
        result = dict(success=False, physical_success=False, stage='transfer', seed=1,
                      error='Lost box height during transfer')
        summary = finalize_episode(self.output, directory, 0, result)
        self.assert_discarded(summary, directory, 'release_not_reached')
        self.assertEqual(summary['error'], result['error'])
        self.assertTrue(previous.is_dir())

    @unittest.skipIf(rosbag is None, 'ROS rosbag and std_msgs required')
    def test_even_a_successful_placement_cannot_retain_an_unfinalized_bag(self):
        directory = self.episode()
        unfinished = b'partial recording available for recovery\x00\xff'
        (directory/'episode.bag.active').write_bytes(unfinished)
        summary = finalize_episode(self.output, directory, 0, dict(success=True, physical_success=True, seed=1))
        self.assertFalse(summary['success'])
        self.assertIn('incomplete', summary['error'])
        self.assert_discarded(summary, directory, 'no_finalized_bag')

    @unittest.skipIf(rosbag is None, 'ROS rosbag and std_msgs required')
    def test_successful_motion_requires_a_valid_checkpoint_in_new_collections(self):
        directory=self.episode()
        self.write_bag(directory, REQUIRED_TOPICS+['/auto_collect/state'])
        result = dict(success=True, physical_success=True, expected_reference_rate_hz=500)
        summary = finalize_episode(self.output, directory, 0, result)
        self.assertFalse(summary['success'])
        self.assertIn('initial_state.json',summary['error'])
        self.assertTrue((self.archived(summary)/'episode.bag').is_file())

    def test_startup_failure_without_bag_discards_diagnostics(self):
        directory = self.episode()
        result = dict(success=False, seed=1, error='camera startup timeout')
        summary = finalize_episode(self.output, directory, 0, result)
        self.assert_discarded(summary, directory, 'no_finalized_bag')
        self.assertEqual(summary['error'], 'camera startup timeout')

    def test_recorder_shutdown_and_interrupt_failures_remain_failure(self):
        cases = [dict(recorder_error='SIGINT finalization failed'),
                 dict(shutdown_error='simulation shutdown failed'),
                 dict(error='Collection interrupted', interrupted=True)]
        for index, details in enumerate(cases):
            with self.subTest(details=details):
                directory = self.episode(index)
                (directory/'episode.bag.active').write_bytes(b'incomplete diagnostic bytes')
                result = dict(success=False, seed=index+1, **details)
                summary = finalize_episode(self.output, directory, index, result)
                self.assertFalse(summary['success'])
                self.assertTrue(summary['error'])
                self.assert_discarded(summary, directory, 'no_finalized_bag')

    def test_collision_refuses_overwrite_and_keeps_both_directories(self):
        directory = self.episode()
        existing = self.output/'failure/round_0000'
        existing.mkdir(parents=True)
        (existing/'episode.bag').write_bytes(b'existing recording')
        (directory/'episode.bag').write_bytes(b'new recording')
        with self.assertRaises(FileExistsError):
            finalize_episode(self.output, directory, 0, dict(success=False, seed=1))
        self.assertEqual((existing/'episode.bag').read_bytes(), b'existing recording')
        self.assertEqual((directory/'episode.bag').read_bytes(), b'new recording')

    def test_summary_counts_discarded_rounds_without_archive_paths(self):
        write_summary(self.output, [])
        self.assertEqual(json.loads((self.output/'summary.json').read_text()), [])
        summaries = []
        for index in range(2):
            directory = self.episode(index)
            summaries.append(finalize_episode(self.output, directory, index,
                                              dict(success=False, seed=index+1, error='test failure')))
            write_summary(self.output, summaries)
            saved = json.loads((self.output/'summary.json').read_text())
            self.assertEqual(saved, summaries)
            self.assertEqual(len(saved), index+1)
            self.assertEqual([entry['seed'] for entry in saved], list(range(1, index+2)))
            self.assertTrue(all(entry['directory'] is None for entry in saved))
            self.assertFalse((self.output/'summary.json.tmp').exists())


if __name__ == '__main__':
    unittest.main()
