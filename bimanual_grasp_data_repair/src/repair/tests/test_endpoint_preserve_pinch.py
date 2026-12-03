import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ..endpoint_preserve_pinch import contact_preserving_targets, fit_contact_joints
from ..episode_prior import estimate_episode_prior
from ..joint_ik import _chains, _fk


class ContactTrackingTests(unittest.TestCase):
    def test_anchor_uses_only_lift_for_both_outcomes(self):
        t = np.arange(0., 9., .02)
        stages = np.select([t < 3., t < 6.], ['lift', 'transfer'], 'lower')
        poses = np.tile(np.eye(4), (len(t), 1, 1))
        poses[:, 1, 3] = np.where(t < 3., -.3, -.34)
        midpoint = np.column_stack((t * .03, t * 0., t * .025))
        for outcome in ('success', 'failure', 'unknown'):
            prior, anchor, _ = estimate_episode_prior(
                t, poses, np.ones(len(t), bool), stages=stages, outcome=outcome,
                midpoint=midpoint, prefer_lift=True)
            self.assertTrue(anchor.any())
            self.assertTrue(np.all(stages[anchor] == 'lift'))
            self.assertAlmostEqual(prior[1, 3], -.3)

    def test_original_grasp_and_release_with_dynamic_inward_command(self):
        t = np.arange(0., 6.01, .02)
        wrists = np.tile(np.eye(4), (len(t), 2, 1, 1))
        wrists[:, 0, 1, 3] = .17
        wrists[:, 1, 1, 3] = -.17
        pos = wrists[:, :, :3, 3].copy()
        inward = .04 + .02 * np.sin(t)
        pos[:, 0, 1] -= inward
        pos[:, 1, 1] += inward
        centre = np.column_stack((.07*np.sin(t), t*0., t*.02))
        offsets = wrists[:, :, :3, 3].copy()
        offsets[:, :, 1] *= 1.3
        geometry = dict(path_reference_xyz_m=centre, grasp_reference_offset_xyz_m=offsets,
                        grasp_reference_quaternion_xyzw=np.tile([0., 0., 0., 1.], (len(t), 2, 1)))
        span = dict(landing_approach_s=2., landing_lock_s=4.)
        dp, dr, details = contact_preserving_targets(
            t, pos, wrists[:, :, :3, :3], wrists, geometry, None, span, 1.)
        protect = (t <= 1.) | (t == t[-1])
        np.testing.assert_array_equal(dp[protect], 0.)
        np.testing.assert_array_equal(dr[protect], 0.)
        self.assertGreater(np.max(abs(dp[:, :, 0])), .01)
        self.assertLessEqual(np.max(abs(dp[:, 1, 1] - dp[:, 0, 1])), .006)
        self.assertEqual(details['protected_until_s'], 1.)

    def test_coupled_ik_tracks_shared_translation_and_preserves_boundaries(self):
        t = np.arange(0., 3.005, .01)
        arm = [-.6, .15, 0., -1., 0., 0., 0.]
        q = np.tile([0.] * 4 + arm + arm, (len(t), 1))
        dp = np.zeros((len(t), 2, 3))
        dp[:, :, 0] = .025 * np.sin(np.pi*t/3.)[:, None]**2
        offset, vel, accel = fit_contact_joints(t, q, dp, np.zeros_like(dp), q-1., q+1.)
        for delta in (offset, vel, accel):
            np.testing.assert_allclose(delta[[0,-1]], 0., atol=1e-13)
        self.assertGreater(abs(offset[:, :4]).max(), .001)
        centre = len(t)//2
        for hand, chain in enumerate(_chains('base_link')):
            ids = np.r_[np.arange(4), np.arange(4+7*hand, 11+7*hand)]
            before, after = (_fk(a[centre:centre+1, ids], chain)[0] for a in (q, q+offset))
            # Torso axes at zero waist equal base axes for this robot.
            miss = np.linalg.norm(after[:3,3]-before[:3,3]-dp[centre,hand])
            self.assertLess(miss, .5*np.linalg.norm(dp[centre,hand]))
            self.assertLess(Rotation.from_matrix(after[:3,:3] @ before[:3,:3].T).magnitude(), .05)
