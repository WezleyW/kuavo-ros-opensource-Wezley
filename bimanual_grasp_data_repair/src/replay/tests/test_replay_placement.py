import importlib.util
import unittest

import numpy as np

from ..replay_placement import score_placement


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'run in the Kuavo MuJoCo environment')
class LivePlacementTests(unittest.TestCase):
    @staticmethod
    def observations():
        rows = []
        orientation = np.eye(3).ravel().tolist()
        for t in np.arange(0, 11.01, .02):
            position = [.65, 0., .75] if t < 1 else (
                [.85, 0., .91] if t < 3 else [1., 0., .77])
            rows.append(dict(sim_time=t, contacts=dict(left=0., right=0., bottom=4.9),
                             bodies=dict(sort_box=dict(p=position, R=orientation, velocity=[0.]*6),
                                         sort_container=dict(p=[1., 0., .60], R=orientation))))
        return rows

    def score(self, rows):
        return score_placement(rows, start_sim_time=0, verify_start_sim_time=3, end_sim_time=11)

    def test_lift_and_settle(self):
        row = self.score(self.observations())
        self.assertEqual(row['status'], 'success', row)
        self.assertGreater(row['stable_seconds'], 1.5)
        self.assertAlmostEqual(row['peak_lift_m'], .16)

    def test_floor_placement_with_residual_hand_contact(self):
        rows = self.observations()
        for force in (.25, .56, 12.94):
            with self.subTest(force=force):
                for r in rows:
                    r['contacts']['right'] = force
                    r['contacts']['walls'] = 1.
                self.assertEqual(self.score(rows)['status'], 'success')
        for r in rows:
            del r['contacts']['left'], r['contacts']['right']
        self.assertEqual(self.score(rows)['status'], 'success')

    def test_outside_or_propped_on_wall(self):
        rows = self.observations()
        for r in rows:
            r['bodies']['sort_box']['p'][1] += .06
        result = self.score(rows)
        self.assertEqual(result['status'], 'task_failure')
        self.assertLess(result['final_xy_clearance_m'], 0.)

        rows = self.observations()
        sine, cosine = np.sin(.1), np.cos(.1)
        for r in rows:
            box = r['bodies']['sort_box']
            box['R'] = [1., 0., 0., 0., cosine, -sine, 0., sine, cosine]
            box['p'][2] = .62 + .15 * (cosine + sine)
            r['contacts']['walls'] = 6.7
        result = self.score(rows)
        self.assertEqual(result['status'], 'task_failure')
        self.assertGreaterEqual(result['final_xy_clearance_m'], 0.)
        self.assertAlmostEqual(result['final_floor_height_m'], .020)
        self.assertGreater(result['final_bottom_face_spread_m'], .005)

    def test_carton_held_above_floor_does_not_pass(self):
        rows = self.observations()
        for r in rows:
            r['bodies']['sort_box']['p'][2] += .06
            r['contacts'].update(bottom=0., left=12., right=12.)
        self.assertEqual(self.score(rows)['status'], 'task_failure')

    def test_flat_placement_has_no_extra_lift_threshold(self):
        rows = self.observations()
        for r in rows:
            if 1 <= r['sim_time'] < 3:
                r['bodies']['sort_box']['p'][2] = .84
        self.assertEqual(self.score(rows)['status'], 'success')

    def test_missing_verification_frames_cannot_create_a_dwell(self):
        rows = self.observations()
        for r in rows:
            if r['sim_time'] >= 5:
                r['contacts']['bottom'] = 0.
        rows = [r for r in rows if not 3.65 < r['sim_time'] < 4.38]
        result = self.score(rows)
        self.assertEqual(result['status'], 'error')
        self.assertLess(result['stable_seconds'], 1.5)

    def test_no_false_pass_on_stale_end_or_missing_force(self):
        rows = self.observations()
        self.assertEqual(self.score(rows[:-70])['status'], 'error')
        for r in rows:
            del r['contacts']['bottom']
        self.assertEqual(self.score(rows)['status'], 'error')
