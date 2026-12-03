"""Regression for a carry that crosses a saturated actuator packet."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..episode_bag import audit_actions
from ..audit_episode_prior import verify_observations
from ..repair_joint_actions import _check_fk_scores, repair_joint_labels, smooth_offset
from ..joint_bag import check_aliases, verify_episode, write_episode
from ..topics import ARMS, IK, IK_NAMES, LOWER, TCP, training_joint_states

try:
    from motion_capture_ik.msg import WholeBodyIkReference
except ImportError:
    WholeBodyIkReference = None


class NativeCarrySplineTest(unittest.TestCase):
    @unittest.skipIf(WholeBodyIkReference is None, 'requires the Kuavo ROS workspace')
    def test_hold_between_tcp_samples_rejects_candidate_before_ik(self):
        import rosbag
        import rospy

        clock = 1_000_000_000 + 2_000_000 * np.arange(12)
        tcp_clock = clock[[0, -1]]
        deltas = np.zeros((2, 2, 3))
        ref = WholeBodyIkReference()
        ref.dof_layout_version = 1
        ref.dof_names = IK_NAMES
        ref.valid = ref.takeover_active = True
        ref.safety_braking = False
        ref.q = ref.dq = ref.ddq = [0.] * 21
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/'hold.bag'
            with rosbag.Bag(str(source), 'w') as bag:
                for i, ns in enumerate(clock):
                    ref.header.stamp = rospy.Time(1, int(ns - clock[0]))
                    ref.authority_state = ref.AUTHORITY_HOLD if i == 5 else ref.AUTHORITY_ACTIVE
                    bag.write(IK, ref, ref.header.stamp)
            paired = (tcp_clock, deltas, deltas, [np.arange(2)], [(0, 0)] * 2)
            with patch(repair_joint_labels.__module__ + '.paired_tcp_deltas', return_value=paired):
                for coupled in (False, True):
                    with self.subTest(coupled=coupled), self.assertRaisesRegex(
                            ValueError, f'{clock[5]}: authority_state={ref.AUTHORITY_HOLD}'):
                        repair_joint_labels(source, None, contact_ik=coupled)

    @unittest.skipIf(WholeBodyIkReference is None, 'requires the Kuavo ROS workspace')
    def test_live_training_actions_follow_the_output_ik_exactly_once(self):
        import rosbag
        import rospy
        from std_msgs.msg import String

        ref = WholeBodyIkReference()
        ref.dof_layout_version = 1
        ref.dof_names = IK_NAMES
        ref.dof_groups = [0]*3 + [1]*4 + [2]*7 + [3]*7
        ref.valid = ref.takeover_active = True
        ref.q = [0.01*i for i in range(21)]
        ref.dq = ref.ddq = [0.]*21
        ref.header.stamp = rospy.Time(5, 20)
        receipt = rospy.Time(5, 99)
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/'live.bag'
            copy = Path(tmp)/'copy.bag'
            edited = Path(tmp)/'edited.bag'
            with rosbag.Bag(str(source), 'w') as bag:
                bag.write(TCP, String(data='unchanged'), receipt)
                bag.write('/observation', String(data='sensor'), receipt)
                bag.write(IK, ref, receipt)
                for topic, msg in training_joint_states(ref):
                    bag.write(topic, msg, receipt)
            write_episode(source, copy)
            self.assertEqual(verify_episode(source, copy)['messages_verified'], 5)
            actions = {key: np.array([getattr(ref, key)]) for key in ('q', 'dq', 'ddq')}
            actions['record_ns'] = [receipt.to_nsec()]
            actions['q'][0, 3:] += 0.02
            write_episode(source, edited, actions)
            self.assertEqual(verify_observations(source, edited), {'/observation': 1})
            with rosbag.Bag(str(edited)) as bag:
                self.assertEqual(bag.get_message_count(), 5)
                self.assertEqual(check_aliases(bag), {ARMS: 1, LOWER: 1})
                for topic, section in ((ARMS, slice(7, 21)), (LOWER, slice(3, 7))):
                    _, msg, stamp = next(bag.read_messages([topic]))
                    self.assertEqual(stamp, receipt)
                    self.assertEqual(msg.header.stamp, ref.header.stamp)
                    np.testing.assert_allclose(msg.position, np.rad2deg(actions['q'][0, section]))

    def test_pure_shared_motion_may_hold_both_relative_channels(self):
        scores = dict(original_position_mm={'rms': 0.}, repaired_position_mm={'rms': .02},
                      original_rotation_deg={'rms': 0.}, repaired_rotation_deg={'rms': .01})
        _check_fk_scores(scores, require_improvement=False)
        with self.assertRaises(ValueError):
            _check_fk_scores(scores)
        scores['repaired_position_mm']['rms'] = 5.
        with self.assertRaises(ValueError):
            _check_fk_scores(scores, require_improvement=False)

    def test_shared_path_readback_checks_both_wrists_against_accepted_gain(self):
        t = np.arange(3.)
        stage = np.full(3, 'lift')
        valid = np.ones(3, dtype=bool)
        p = np.zeros((3, 2, 3))
        unit = np.tile([0., 0., 0., 1.], (3, 2, 1))
        dp, dr = np.zeros_like(p), np.zeros_like(p)
        dp[1, :, 0] = .002
        dr[1, :, 2] = .01
        r = Rotation.from_rotvec(dr.reshape(-1, 3)).as_quat().reshape(unit.shape)
        audit = {'prior': {'anchors': []}}
        args = (t, stage, (p, unit), (p + dp, r), audit, valid)
        audit_actions(*args, accepted_deltas=(dp, dr))
        with self.assertRaisesRegex(ValueError, 'midpoint'):
            audit_actions(*args)
        with self.assertRaisesRegex(ValueError, 'positions'):
            audit_actions(*args, accepted_deltas=(dp * .65, dr))
        with self.assertRaisesRegex(ValueError, 'orientations'):
            audit_actions(*args, accepted_deltas=(dp, dr * .65))

    def test_saturated_acceleration_preserves_a_nonzero_smooth_edit(self):
        t = np.linspace(0., 1.8, 181)
        intended = np.zeros((len(t), 14))
        intended[:, 4] = .04 * np.sin(4.5 * t) * np.sin(np.pi * t / t[-1]) ** 2
        hi = np.full_like(intended, .2)
        acceleration_limit = np.full_like(intended, 4.)
        unconstrained = smooth_offset(t, intended, -hi, hi)
        peak = np.argmax(unconstrained[2][:, 4])
        old_acceleration = np.zeros_like(intended)
        old_acceleration[peak-5:peak+6, 4] = 4.
        self.assertGreater(old_acceleration[peak, 4] + unconstrained[2][peak, 4], 4.5)

        dynamics = (np.zeros_like(intended), old_acceleration, acceleration_limit)
        q, dq, ddq, adjustment = smooth_offset(t, intended, -hi, hi, dynamics)
        self.assertGreater(adjustment, 0.)
        self.assertGreater(np.max(np.abs(q[:, 4])), .02)
        self.assertTrue(np.all(np.abs(old_acceleration + ddq) <= acceleration_limit + 1e-8))
        for derivative in (q, dq, ddq):
            np.testing.assert_array_equal(derivative[[0, -1]], 0.)
            np.testing.assert_array_equal(np.delete(derivative, 4, axis=1), 0.)
