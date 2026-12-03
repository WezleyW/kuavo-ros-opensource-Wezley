"""Regression checks for a single paired 6D target across carrying stages."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ..episode_commands import propose_episode, _repair_run, trajectory_fit_candidates
from ..joint_ik import arm_fk


def rotations_as_quats(r):
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(-1, 2, 4)


class EpisodeCommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t = np.arange(0, 12., .02)
        arm_angles = [-.6, .15, 0, -1, 0, 0, 0, -.6, -.15, 0, -1, 0, 0, 0]
        qa = np.tile(arm_angles, (len(t), 1))
        # Torso carries the grasp; a disturbance of the measured right wrist
        # interrupts kinematic stability between the early and late plateaus.
        qm = np.column_stack((np.zeros((len(t), 3)), .45 * np.sin(t), qa))
        gap = (t >= 4.6) & (t < 6.2)
        qm[gap, 16] += .2 * np.sin(7. * t[gap])
        poses = arm_fk(qa)
        p = poses[:, :, :3, 3].copy()
        p[:, :, :2] += [[-.02, -.05], [.02, .05]]
        p[:, 0, 0] += .028 * np.sin(3.4 * t)
        p[:, 1, 0] -= .028 * np.sin(3.4 * t)
        R = np.stack([(Rotation.from_rotvec(np.column_stack((
            np.zeros((len(t), 2)), sign * .16 * np.sin(3.4 * t)))) *
            Rotation.from_matrix(poses[:, i, :3, :3])).as_matrix()
            for i, sign in enumerate([-1, 1])], axis=1)
        quat = rotations_as_quats(R)
        stages = np.select((t < .4, t < 3.3, t < 7.4, t < 11), ('grasp', 'lift', 'transfer', 'lower'), 'release')
        cls.t, cls.p, cls.quat, cls.qm, cls.qa, cls.stages = t, p, quat, qm, qa, stages

    def proposal(self, mask=None, quat=None):
        return propose_episode(self.t, self.p, self.quat if quat is None else quat, self.t,
                               self.qm, self.t, self.qa, self.stages, [],
                               np.ones(len(self.t), bool) if mask is None else mask)

    def test_edits_cover_unstable_gap_and_lower_with_same_reference(self):
        dp, dr, audit = self.proposal()
        self.assertGreaterEqual(len(audit['prior']['anchors']), 2)
        self.assertEqual(len(audit['command_segments']), 1)
        span, = audit['command_segments']
        for key in ('position_mm', 'rotation_deg'):
            self.assertGreater(span['before_command_rms_to_target'][key], 1.)
            self.assertLess(span['after_command_rms_to_target'][key], 1e-8)
        self.assertGreater(span['max_per_hand_edit_mm'], 20.)
        self.assertGreater(span['max_per_hand_edit_deg'], 6.)
        for when in (5.3, 9.3):
            idx = np.abs(self.t - when).argmin()
            self.assertGreater(np.linalg.norm(dp[idx]), .001)
            self.assertGreater(np.linalg.norm(dr[idx]), .001)
        forbidden = np.isin(self.stages, ['grasp', 'release'])
        np.testing.assert_array_equal(dp[forbidden], 0)
        np.testing.assert_array_equal(dr[forbidden], 0)
        np.testing.assert_allclose(dp.sum(axis=1), 0, atol=1e-13)
        with self.assertRaises(ValueError):
            self.proposal(quat=np.zeros((len(self.t), 2, 3)))

    def test_fixed_asymmetric_command_with_preload_is_kept(self):
        t = self.t
        pose = arm_fk(self.qa)
        p = pose[:, :, :3, 3].copy()
        p[:, :, :2] += [[-.02, -.05], [.02, .05]]
        left, right = (Rotation.from_matrix(pose[:, i, :3, :3]) for i in (0, 1))
        # An enduring commanded wrist offset relative to measured FK describes
        # the grasp in this episode, even though command and observation differ.
        left = Rotation.from_euler('x', 4., degrees=True) * left
        right = Rotation.from_euler('y', -6., degrees=True) * right
        quat = np.stack((left.as_quat(), right.as_quat()), axis=1)
        qm = np.column_stack((np.zeros((len(t), 3)), .45 * np.sin(t), self.qa))
        dp, dr, audit = propose_episode(t, p, quat, t, qm, t, self.qa, self.stages,
                                        [], np.ones(len(t), bool))
        self.assertIsNotNone(audit['command_reference_right_in_left'])
        self.assertFalse(dp.any() or dr.any())

    def test_command_offsets_do_not_enter_measured_contact_prior(self):
        _, _, original = self.proposal()
        moved = self.p.copy()
        moved[:, 0, 1] += .035
        rotated = self.quat.copy()
        rotated[:, 1] = (Rotation.from_quat(rotated[:, 1]) *
                         Rotation.from_euler('x', 12., degrees=True)).as_quat()
        _, _, shifted = propose_episode(
            self.t, moved, rotated, self.t, self.qm, self.t, self.qa + .08, self.stages,
            [], np.ones(len(self.t), dtype=bool))
        self.assertEqual(original['prior'], shifted['prior'])
        self.assertFalse(np.allclose(original['command_reference_right_in_left'],
                                     shifted['command_reference_right_in_left']))

    def test_explicit_invalid_data_breaks_edit_support(self):
        valid = (self.t < 5.0) | (self.t >= 5.4)
        dp, dr, audit = self.proposal(mask=valid)
        self.assertEqual(len(audit['command_segments']), 2)
        np.testing.assert_array_equal(dp[~valid], 0)
        np.testing.assert_array_equal(dr[~valid], 0)
        signs = np.where(np.arange(len(self.t)) % 2, 1., -1.)
        dp2, dr2, _ = self.proposal(mask=valid, quat=self.quat * signs[:, None, None])
        np.testing.assert_allclose(dp2, dp, atol=1e-12)
        np.testing.assert_allclose(dr2, dr, atol=1e-12)

    def test_orientation_midpoint_survives_nearly_opposed_hand_pair(self):
        t = self.t
        common = Rotation.from_rotvec(np.column_stack((.3*np.sin(t), .2*np.cos(t), .8*t)))
        axis = np.array([.13, -.2, .7])
        axis /= np.linalg.norm(axis)
        # Cross the principal-log branch at 180 degrees while both hands turn together.
        half = Rotation.from_rotvec(np.deg2rad(90. + 3.*np.sin(t))[:, None] * axis)
        left, right = common * half.inv(), common * half
        rotation = np.stack((left.as_matrix(), right.as_matrix()), axis=1)
        target = np.eye(4)
        target[:3, :3] = Rotation.from_rotvec(np.deg2rad(179.) * axis).as_matrix()
        target[:3, 3] = [0, -.25, 0]
        _, dr, _ = _repair_run(t, self.p, rotation, target)
        a = common.inv() * Rotation.from_rotvec(dr[:, 0]) * left
        b = common.inv() * Rotation.from_rotvec(dr[:, 1]) * right
        np.testing.assert_allclose((a * b).magnitude(), 0, atol=1e-12)
        self.assertLess(np.abs(np.diff(dr, axis=0)).max(), .01)

    def test_gains_for_retained_strategies(self):
        dp = np.ones((3,2,3))
        dr = dp*.5
        for kwargs, expected in [({}, (1., .65, .35)), ({'uniform': True}, (1., .8, .6, .4, .2)),
                                 ({'full_only': True}, (1.,))]:
            rows = list(trajectory_fit_candidates(dp, dr, **kwargs))
            self.assertEqual(tuple(g for g, _, _, _ in rows), expected)
            for gain, _, pos, rot in rows:
                np.testing.assert_array_equal(pos, gain*dp)
                np.testing.assert_array_equal(rot, gain*dr)


if __name__ == '__main__':
    unittest.main()
