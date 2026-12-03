"""Exercise the evaluated ROS joint layout with real message types, without a ROS master."""
import io
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
try:
    import evaluate_sort_box_io as bridge
except ModuleNotFoundError as exc:
    if exc.name not in ('genpy', 'rospy', 'mujoco', 'kuavo_msgs', 'motion_capture_ik'):
        raise
    bridge = None


@unittest.skipIf(bridge is None, 'requires sourced simulation workspace and MuJoCo')
class PolicyJointIOTest(unittest.TestCase):
    def setUp(self):
        with patch.object(bridge.rospy, 'Publisher'), patch.object(bridge.rospy, 'Subscriber'):
            self.robot = bridge.SortBoxIO(SCRIPTS.parents[2])
        self.addCleanup(self.robot.close)
        self.initial = np.array([0.]*7 + bridge.INITIAL_ARMS)
        self.robot.target = self.initial.copy()
        self.robot.begin('/test_policy')

    def send(self, channel, degrees, source='/test_policy', seq=0):
        msg = bridge.JointState(position=degrees)
        msg.header.seq = seq
        msg._connection_header = {'callerid': source}
        self.robot._command(msg, channel)

    def test_gym_budget_counts_sent_steps_even_if_a_ros_frame_was_dropped(self):
        self.send(0, [0.]*14, seq=52)
        self.send(1, [0.]*4, seq=92)
        self.send(0, [0.]*14, seq=54)  # arm 53 was lost
        self.send(1, [0.]*4, seq=93)   # newest lower frame has not arrived yet
        self.assertEqual(self.robot.policy_steps_seen(), 3)
        self.assertEqual(self.robot.action_counts(), (2, 2))

    def test_sdk_units_publisher_gate_and_wbc_order(self):
        self.send(0, [10.]*14, source='/other_node')
        self.assertEqual(self.robot.action_counts(), (0, 0))
        self.send(0, [-30.,0.,0.,-60.,0.,0.,0.]*2)
        np.testing.assert_array_equal(self.robot.target, self.initial)
        self.send(1, [10.,-10.,0.,5.])
        expected = [0.,0.,0.,10.,-10.,0.,5.] + [-30.,0.,0.,-60.,0.,0.,0.]*2
        np.testing.assert_allclose(self.robot.target, np.deg2rad(expected))
        self.assertEqual(self.robot.action_counts(), (1, 1))
        self.assertIsNotNone(self.robot.last_action_at)
        np.testing.assert_array_equal(self.robot.hand_pose, [[.2]+[0.]*10]*2)

    def test_wait_for_complete_first_action_wbc_ack_then_release(self):
        from genpy import Time
        self.robot.prepare_first_action()
        self.send(0, [-30.,0.,0.,-60.,0.,0.,0.]*2)
        self.assertIsNone(self.robot.first_target)
        self.send(1, [10.,-10.,0.,0.])
        target = self.robot.first_target.copy()
        # Slow WBC acknowledgement must not accumulate more displacement.
        sent = []
        def on_publish(msg):
            sent.append((msg.reference_seq, msg.q.copy(), msg.dq.copy()))
            if len(sent) == 1:
                self.send(1, [5.,-5.,0.,0.])
                self.send(0, [5.]*14)
            if len(sent) == 4:
                msg.execution_owner_instance = 'test_owner'
                self.robot._owner(msg)
                self.robot.stop.set()
        self.robot.pub.publish.side_effect = on_publish
        with patch.object(bridge.rospy.Time, 'now', return_value=Time.from_sec(1.)), \
             patch.object(bridge.rospy, 'is_shutdown', return_value=False):
            self.robot._stream(self.initial)
        expected_dq = np.clip((target-self.initial)/.002, -self.robot.speed, self.robot.speed)
        for _, q, dq in sent:
            np.testing.assert_allclose(q, self.initial + .002*expected_dq)
            np.testing.assert_allclose(dq, expected_dq)
        self.assertTrue(self.robot.first_acknowledged.is_set())
        self.robot.resume_first_action()
        self.assertFalse(self.robot.waiting_first)

    def test_first_hand_command_is_buffered_until_release(self):
        self.robot.prepare_first_action()
        self.robot.hand_pub.publish.reset_mock()
        msg = self.robot.public_command_type(left_hand_positions=[.3]*11)
        msg._connection_header = {'callerid': '/test_policy'}
        self.robot._hand_target(msg)
        msg.left_hand_positions = [.5]*11
        self.robot._hand_target(msg)
        self.robot.hand_pub.publish.assert_not_called()
        self.robot.send_initial_hand_update()
        self.assertEqual(self.robot.hand_pub.publish.call_args[0][0].left_hand_positions, [.3]*11)
        self.robot._hand_target(msg)
        self.assertEqual(self.robot.hand_pub.publish.call_args[0][0].left_hand_positions, [.5]*11)

    def test_reference_contract_acknowledgement_and_loss(self):
        self.send(0, [-30.,0.,0.,-60.,0.,0.,0.]*2)
        self.send(1, [0.]*4)
        from genpy import Time
        sent = []
        def received(msg):
            payload = io.BytesIO()
            msg.serialize(payload)
            copy = bridge.WholeBodyIkReference().deserialize(payload.getvalue())
            sent.append(copy)
            if len(sent) >= 5:
                self.robot.stop.set()
        self.robot.pub.publish.side_effect = received
        with patch.object(bridge.rospy.Time, 'now', return_value=Time.from_sec(1.)), \
             patch.object(bridge.rospy, 'is_shutdown', return_value=False):
            worker = threading.Thread(target=self.robot._stream, args=(self.initial,))
            worker.start()
            worker.join(1.)
        self.assertEqual(len(sent), 5)
        previous = sent[0]
        for m in sent[1:]:
            self.assertEqual(len(m.q), 21)
            self.assertGreater(m.generated_monotonic_ns, previous.generated_monotonic_ns)
            self.assertGreater(m.reference_seq, previous.reference_seq)
            np.testing.assert_allclose(m.q[:7], [0.]*7)
            self.assertTrue(np.all(np.abs(m.dq) <= self.robot.speed))
            previous = m
        feedback = sent[-1]
        feedback.execution_owner_instance = 'test_owner'
        self.robot._owner(feedback)
        self.robot.check_health()
        feedback.execution_epoch += 1
        self.robot._owner(feedback)
        with self.assertRaisesRegex(RuntimeError, 'braked'):
            self.robot.check_health()

    def test_camera_hash_cannot_block_the_reference_lock(self):
        from genpy import Time
        self.robot.collect_initial_observation(0.)
        hashing, release = threading.Event(), threading.Event()
        def slow_hash(data):
            hashing.set()
            release.wait(2.)
            return SimpleNamespace(hexdigest=lambda: 'digest')
        image = SimpleNamespace(header=SimpleNamespace(stamp=Time.from_sec(1.)), data=b'jpeg')
        with patch.object(bridge.hashlib, 'sha256', side_effect=slow_hash):
            callback = threading.Thread(target=self.robot._camera, args=(image, 'h'))
            callback.start()
            try:
                self.assertTrue(hashing.wait(1.))
                self.assertTrue(self.robot.lock.acquire(timeout=.1))
                self.robot.lock.release()
            finally:
                release.set()
                callback.join(1.)
        self.assertEqual(self.robot.image_hashes, {'h': 'digest'})

    def test_stock_sdk_joint_feedback_and_finger_targets(self):
        sensors = bridge.sensorsData()
        sensors.header.frame_id = 'torso'
        sensors.joint_data.joint_q = list(range(20))
        sensors.FTsensor_data.Fx = [51.]
        self.robot._sensor(sensors)
        outgoing = self.robot.public_sensors.publish.call_args[0][0]
        stream = io.BytesIO()
        outgoing.serialize(stream)
        restored = self.robot.public_sensors_type().deserialize(stream.getvalue())
        self.assertEqual(restored.header.frame_id, 'torso')
        self.assertEqual(list(restored.joint_data.joint_q), list(range(20)))
        self.assertNotIn('FTsensor_data', restored.__slots__)

        incoming = self.robot.public_command_type(left_hand_positions=[.3]*11, left_enable_mask=0x7FF)
        self.robot.hand_pub.publish.reset_mock()
        incoming._connection_header = {'callerid': '/unrelated'}
        self.robot._hand_target(incoming)
        self.robot.hand_pub.publish.assert_not_called()
        incoming._connection_header = {'callerid': '/test_policy'}
        self.robot._hand_target(incoming)
        sent = self.robot.hand_pub.publish.call_args[0][0]
        self.assertIsInstance(sent, bridge.SG100HandCommand)
        self.assertEqual(sent.source_id, 3)
        self.assertEqual(sent.left_enable_mask, 0x7FF)
        self.assertEqual(sent.left_hand_positions, [.3]*11)


if __name__ == '__main__':
    unittest.main()
