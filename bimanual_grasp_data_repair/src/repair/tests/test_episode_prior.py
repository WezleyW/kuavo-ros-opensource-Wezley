import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from .. import episode_prior
from ..episode_prior import estimate_episode_prior


class EpisodePriorTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(0., 14., .02)
        self.relative = np.tile(np.eye(4), (len(self.t), 1, 1))
        self.relative[:, 1, 3] = -.35
        self.midpoint = np.column_stack((.05 * self.t, np.zeros((len(self.t), 2))))
        self.after = self.t >= 6.
        self.carry = ((self.t >= 1.) & (self.t <= 4.)) | self.after

    def estimate(self, visual=None):
        return estimate_episode_prior(self.t, self.relative, self.carry, visual, midpoint=self.midpoint)

    def test_equal_vote_for_unequal_duration_agreeing_anchors(self):
        self.relative[self.after, 0, 3] = .004
        self.relative[self.after, :3, :3] = Rotation.from_euler('z', 2., degrees=True).as_matrix()
        ref, supported, audit = self.estimate()
        self.assertEqual(audit['selection'], 'agreeing_mean')
        self.assertAlmostEqual(ref[0, 3], .002)
        self.assertAlmostEqual(np.degrees(Rotation.from_matrix(ref[:3, :3]).magnitude()), 1.)
        self.assertFalse(supported[~self.carry].any())

    def test_orientation_disagreement_alone_selects_earliest(self):
        self.relative[self.after, :3, :3] = Rotation.from_euler('z', 5., degrees=True).as_matrix()
        ref, supported, audit = self.estimate()
        self.assertEqual(audit['selection'], 'earliest_on_disagreement')
        np.testing.assert_allclose(ref, self.relative[0])
        self.assertFalse(supported[self.after].any())

    def test_veto_between_agreeing_anchors(self):
        visual = np.zeros(len(self.t))
        visual[(self.t > 4.) & (self.t < 6.)] = -1
        ref, supported, audit = self.estimate(visual)
        self.assertEqual(audit['selection'], 'earliest_on_visual_break')
        self.assertIsNotNone(ref)
        self.assertFalse(supported[self.after].any())

    def test_continuous_slow_drift_supports_early_subwindow_only(self):
        self.relative[:, 0, 3] = .002 * self.t
        self.carry[:] = True
        ref, supported, audit = self.estimate()
        self.assertEqual(audit['detector']['accepted_segments'], 0)
        self.assertEqual(audit['selection'], 'earliest_on_disagreement')
        self.assertEqual(audit['anchors'][0]['anchor_source'], 'locally_steady_subwindow')
        self.assertGreater(np.ptp(self.t[supported]), 1.35)
        self.assertLessEqual(np.ptp(self.t[supported]), 2.)
        self.assertAlmostEqual(ref[0, 3], np.mean(self.relative[supported, 0, 3]), places=6)

    def test_outcome_selects_one_phase_and_never_the_release(self):
        labels = np.select([self.t < 4., self.t < 7., self.t < 12.],
                           ['lift', 'transfer', 'lower'], 'release')
        self.relative[self.t >= 7., 0, 3] = .03
        self.relative[self.t >= 7., :3, :3] = Rotation.from_euler('y', 9., degrees=True).as_matrix()
        self.relative[self.t >= 12., 0, 3] = .6
        for outcome, phase, expected in [('success', 'lower', .03), ('failure', 'lift', 0.)]:
            ref, selected, audit = estimate_episode_prior(self.t, self.relative, labels != 'release',
                midpoint=self.midpoint, stages=labels, outcome=outcome)
            self.assertTrue(selected.any())
            self.assertTrue(np.all(labels[selected] == phase))
            self.assertAlmostEqual(ref[0, 3], expected)
            self.assertAlmostEqual(np.degrees(Rotation.from_matrix(ref[:3,:3]).magnitude()),
                                   9. if outcome == 'success' else 0.)
            self.assertEqual(len(audit['selected_anchor_indices']), 1)
            if outcome == 'success':
                self.assertGreater(self.t[selected][0], 9.)
            else:
                self.assertLess(self.t[selected][-1], 2.)

    def test_success_backs_off_an_unloading_tail_and_failure_abstains_without_lift(self):
        labels = np.where(self.t < 11., 'lower', 'release')
        self.relative[self.t > 9.0, 1, 3] += .10 * np.sin(7.*self.t[self.t > 9.0])
        _, selected, _ = estimate_episode_prior(self.t, self.relative, labels == 'lower',
            midpoint=self.midpoint, stages=labels, outcome='success')
        self.assertTrue(selected.any())
        self.assertLess(self.t[selected][-1], 9.2)
        for outcome in ('failure','unknown'):
            ref, supported, _ = estimate_episode_prior(self.t, self.relative, labels == 'lower',
                midpoint=self.midpoint, stages=labels, outcome=outcome)
            self.assertIsNone(ref)
            self.assertFalse(supported.any())

    def test_failed_holdouts_choose_joint_minimum_with_phase_tiebreak(self):
        # Neither axis alone identifies the balanced window. Within each
        # equally scored region the phase's original time preference applies.
        def holdout(times, poses, settings):
            start = times[0]
            error = [9., 12.] if start < 3. else ([12., 4.] if start < 7. else [32., 1.])
            return None, [error] * 4, False

        for outcome, phase in [('success', 'lower'), ('failure', 'lift')]:
            labels = np.full(len(self.t), phase)
            with patch.object(episode_prior, '_worst_holdout', side_effect=holdout):
                ref, support, audit = estimate_episode_prior(self.t, self.relative, labels == phase,
                    midpoint=self.midpoint, stages=labels, outcome=outcome)
            self.assertEqual(audit['selection'], 'lowest_error_' + phase)
            anchor, = audit['anchors']
            self.assertFalse(anchor['holdout_passed'])
            self.assertEqual(anchor['worst_p95_mm_deg'], [12., 4.])
            self.assertAlmostEqual(anchor['normalized_l2_score'], np.hypot(12. / 8., 4. / 3.))
            self.assertAlmostEqual(self.t[support][0], 7. if outcome == 'success' else 3., delta=.12)
            np.testing.assert_allclose(ref, self.relative[0])

    def test_fallback_excludes_vetoed_and_missing_observations(self):
        labels = np.full(len(self.t), 'lower')
        visual = np.where(self.t < 5., -1, 0)
        self.relative[self.t >= 5.] = np.nan
        ref, support, audit = estimate_episode_prior(self.t, self.relative, labels == 'lower', visual,
            midpoint=self.midpoint, stages=labels, outcome='success')
        self.assertIsNone(ref)
        self.assertFalse(support.any())
        self.assertEqual(audit['scored_windows'], 0)
        self.assertEqual(audit['reason'], 'no_evaluable_lower_window')

    def test_unobserved_grasp_abstains(self):
        self.midpoint[:] = 0
        ref, supported, audit = self.estimate()
        self.assertIsNone(ref)
        self.assertFalse(supported.any())
        self.assertEqual(audit['selection'], 'none')


if __name__ == '__main__':
    unittest.main()
