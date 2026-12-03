"""The policy is graded online, without the recording planner's phase labels."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_sort_box_round import EpisodeJudge, verify_reset_observation


class PolicyObservationTests(unittest.TestCase):
    def test_frozen_observation_matches_pose_without_a_previous_episode(self):
        pose = dict(lower_arm_rad=[-.6, -1.], head_rad=[0., np.deg2rad(20.)],
                    hand_rad=[[.2], [.2]])
        expected = dict(joint_q_rad=pose['lower_arm_rad'] + pose['head_rad'],
                        joint_v_rad_s=[0.]*4, sg100_joint_q_rad=np.float32(pose['hand_rad']).tolist(),
                        camera_jpeg_sha256={'h': 'head', 'l': 'left', 'r': 'right'})
        digest = verify_reset_observation(pose, expected)
        self.assertEqual(len(digest), 64)
        self.assertEqual(verify_reset_observation(pose, dict(expected, camera_jpeg_sha256={})), digest)
        for key in ('joint_q_rad', 'joint_v_rad_s', 'sg100_joint_q_rad'):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, key):
                verify_reset_observation(pose, dict(expected, **{key: [0.123]}))


@unittest.skipUnless(importlib.util.find_spec('mujoco'), 'requires the Kuavo MuJoCo environment')
class PolicyJudgeTests(unittest.TestCase):
    def feed(self, judge, t, position, hand_force=0.):
        rotation = np.eye(3).ravel().tolist()
        judge.update(dict(sim_time=t, contacts=dict(left=hand_force, right=0., bottom=4.9),
                          bodies=dict(sort_box=dict(p=position, R=rotation, velocity=[0.] * 6),
                                      sort_container=dict(p=[1., 0., .6], R=rotation))))

    def setUp(self):
        self.judge = EpisodeJudge(4.)
        self.feed(self.judge, 0., [.65, 0., .75])
        self.judge.check_initial_position([.65, 0., .75], start=True)

    def place(self, frames, held=False):
        for frame in frames:
            position = [.75, 0., .91] if frame < 30 else [1., 0., .77]
            self.feed(self.judge, frame * .02, position, 1. if held else 0.)

    def test_released_and_stable_earns_success_before_timeout(self):
        self.place(range(1, 130))
        result = self.judge.snapshot()[1]
        self.assertEqual(result['status'], 'success')
        self.assertLess(result['duration_sim_s'], 4.)

    def test_held_in_box_fails_on_timeout(self):
        self.place(range(1, 201), held=True)
        self.assertEqual(self.judge.snapshot()[1]['status'], 'task_failure')

    def test_client_can_end_trial_before_placement(self):
        self.place(range(1, 20))
        self.assertEqual(self.judge.snapshot(requested_reset=True)[1]['status'], 'task_failure')

    def test_observation_gap_cannot_manufacture_success_or_count_as_a_loss(self):
        self.place(range(1, 61))
        self.place(range(174, 201))
        self.assertEqual(self.judge.snapshot()[1]['status'], 'error')


if __name__ == '__main__':
    unittest.main()
