"""Check paired physics records without a running simulator."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import episode_initial_state as state


class EpisodeInitialStateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'initial_state.json'
        self.scene = Path(tmp.name)/'scene.xml'
        self.scene.write_text('<mujoco/>')
        self.physics = dict(schema_version=1, mujoco_version=301, model_sha256='abc', timestep=.002,
                            state_spec=1, state=[.01, .02], sim_time=3., stamp=100.,
                            actuator_state={'sg100': [dict(age_s=.001)], 'chassis_cmd': [0.,0.,0.]})
        self.applied = copy.deepcopy(self.physics)
        self.applied.update(sim_time=9., stamp=200.)
        service = dict(capture=self.physics, restore=self.applied, release={})
        self.request = self.enter_patch(patch.object(state, '_request', side_effect=service.__getitem__))
        self.enter_patch(patch.dict(sys.modules, rospy=Mock()))
        self.canonical = state.capture_initial_state(self.path, self.scene)

    def enter_patch(self, context):
        result = context.start()
        self.addCleanup(context.stop)
        return result

    def test_policy_reset_digest_ignores_process_times_and_never_reads_an_archive(self):
        pose = dict(lower_arm_rad=[0.]*18, head_rad=[0., .35], hand_rad=[[.2]*11, [.2]*11])
        with patch.object(state, '_request', side_effect=[self.physics, self.applied]) as request:
            first, a = state.reset_policy_initial_state(pose)
            second, b = state.reset_policy_initial_state(pose)
        self.assertEqual((first, second), (3., 9.))
        self.assertEqual(a, b)
        self.assertEqual(a, state.physics_digest(self.physics))
        self.assertEqual([r.args for r in request.call_args_list], [('reset',), ('reset',)])
        self.assertEqual(sys.modules['rospy'].set_param.call_args.args,
                         (state.SERVICE+'/canonical_pose', state._json(pose)))

    def test_fresh_clock_keeps_same_state_and_existing_record(self):
        result = state.restore_initial_state(self.path, self.scene, release=False)
        self.assertEqual(result['physics_sha256'], self.canonical['physics_sha256'])
        self.assertEqual(result['boundary_sim_s'], 9.)
        self.assertEqual(state.read_initial_state(self.path, self.scene)['boundary_sim_s'], 3.)
        self.assertEqual(self.request.call_args.args, ('restore',))
        with self.assertRaises(FileExistsError):
            state.capture_initial_state(self.path, self.scene)

    def test_rejects_changed_physics_and_releases_failed_restore(self):
        self.applied['state'][1] += 1e-10
        with self.assertRaisesRegex(RuntimeError, 'differs'):
            state.restore_initial_state(self.path, self.scene, release=False)
        self.assertEqual(self.request.call_args.args, ('release',))
        self.scene.write_text('<different/>')
        with self.assertRaisesRegex(ValueError, 'Scene'):
            state.restore_initial_state(self.path, self.scene)
