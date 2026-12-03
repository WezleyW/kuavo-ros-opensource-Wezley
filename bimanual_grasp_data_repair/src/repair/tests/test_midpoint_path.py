"""Regression tests for a path estimated using measured FK positions."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ..midpoint_path import fit_measured_path
from ..joint_ik import arm_fk, solve_arm_corrections, PATH_POSTURE_WEIGHT
from ..observed_commands import model_limits
from ..repair_joint_actions import ARM_VMAX, _redistribute_dynamic_clipping, smooth_offset


class MeasuredCarryPathTests(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0., 12., 601)
        self.stage = np.select([self.t < 3, self.t < 8], ['lift','transfer'], 'lower')
        progress = np.clip((self.t-2.)/7.,0.,1.)
        height = .8+.25*np.clip(self.t/3.,0.,1.)-.2*np.clip((self.t-9.)/3.,0.,1.)
        self.xyz = np.column_stack((.6+.38*progress,
                                    .044*np.sin(2*np.pi*self.t/8.)*np.sin(np.pi*self.t/12.),
                                    height+.007*np.sin(2*np.pi*self.t)))

    def test_straight_corridor_and_transport_clearance_come_from_measurements(self):
        ref, info = fit_measured_path(self.t, self.xyz, self.stage)
        np.testing.assert_array_equal(ref[[0,-1]], self.xyz[[0,-1]])
        self.assertEqual(info['fit_kind'],'horizontal_chord_and_height')
        np.testing.assert_allclose(ref[:,1],0.,atol=1e-12)
        self.assertTrue((np.diff(ref[:,0])>=-1e-10).all())
        core = (self.t>=3.6) & (self.t<=7.4)
        self.assertGreaterEqual(np.min(ref[core,2]), info['central_transfer_floor_m']-.0003)
        self.assertGreater(np.max(np.linalg.norm(self.xyz-ref,axis=1)),.035)
        self.assertLess(np.max(np.linalg.norm(np.diff(ref, n=2,axis=0),axis=1)),.0003)

    def test_keep_free_spatial_fit_for_unlabelled_carry_and_truncated_stages(self):
        for labels, complete in [(np.full(len(self.t),'carry'),True),(self.stage,False)]:
            ref, info = fit_measured_path(self.t,self.xyz,labels,complete_base_interval=complete)
            self.assertEqual(info['fit_kind'],'free_xyz_spline')
            self.assertIsNone(info['central_transfer_floor_m'])
            self.assertGreater(np.max(np.abs(ref[:,1])),.012)


class GraspCoupledIKTests(unittest.TestCase):
    def test_blocked_hand_does_not_leave_the_other_hand_on_a_different_grasp(self):
        q = np.tile([-.6,.15,0,-1,0,0,0,-.6,-.15,0,-1,0,0,0],(4,1))
        lo, hi = (np.tile(v,(4,1)) for v in model_limits())
        # First two samples simulate the left arm reaching all position limits.
        lo[:2,:7], hi[:2,:7] = q[:2,:7]-1e-5, q[:2,:7]+1e-5
        dp = np.tile([.012,.023,.019],(4,2,1))
        result, _ = solve_arm_corrections(q,dp,np.zeros_like(dp),lo,hi,
                                          posture_weight=PATH_POSTURE_WEIGHT,coupled=True)
        self.assertTrue(np.all(result >= lo) and np.all(result <= hi))
        before, after = arm_fk(q), arm_fk(result)
        wrist_delta = after[:,:,:3,3]-before[:,:,:3,3]
        pair_error = np.linalg.norm(wrist_delta[:,1]-wrist_delta[:,0],axis=1)
        self.assertLess(np.max(pair_error),.0015)
        self.assertLess(np.linalg.norm(wrist_delta[:2].mean(axis=1),axis=1).max(),.0015)
        self.assertLess(np.linalg.norm((wrist_delta-dp)[2:],axis=2).max(),.001)
        angle = Rotation.from_matrix((after[:,:,:3,:3] @ before[:,:,:3,:3].transpose(0,1,3,2)).reshape(-1,3,3)).magnitude()
        self.assertLess(np.degrees(angle).max(),.015)


    def test_redundant_joints_recover_wrist_motion_when_an_elbow_acceleration_is_saturated(self):
        t = np.linspace(0., 1.25, 251)
        q = np.tile([-.6,.15,0,-1,0,0,0,-.6,-.15,0,-1,0,0,0], (len(t), 1))
        lo, hi = (np.broadcast_to(v, q.shape).copy() for v in model_limits())
        desired = np.zeros_like(q)
        desired[:, 3] = .038*np.sin(np.pi*t/t[-1])**4
        target, _, _, _ = smooth_offset(t, desired, lo-q, hi-q, fit_path=True)
        v0, a0 = np.zeros_like(q), np.zeros_like(q)
        amax = np.full_like(q, 50.)
        a0[(t>.19) & (t<.29), 3] = 50.
        dynamics = v0, a0, amax
        clipped, vel, acc, _ = smooth_offset(t, desired, lo-q, hi-q, dynamics, fit_path=True)
        repaired, vel, acc, limited = _redistribute_dynamic_clipping(
            t, q, desired, lo, hi, dynamics, clipped, vel, acc)
        self.assertEqual(limited, [3])
        self.assertTrue(np.all(np.abs(v0+vel) <= ARM_VMAX+1e-8))
        self.assertTrue(np.all(np.abs(a0+acc) <= amax+1e-8))
        self.assertTrue(np.all((lo <= q+repaired) & (q+repaired <= hi)))
        for trajectory in (repaired, vel, acc):
            np.testing.assert_array_equal(trajectory[[0,-1]], 0.)
        np.testing.assert_array_equal(repaired[:,3], clipped[:,3])
        goal = arm_fk(q+target)

        def residual(offset):
            pose = arm_fk(q+offset)
            displacement = pose[:,:,:3,3] - goal[:,:,:3,3]
            relative_error = displacement[:,1] - displacement[:,0]
            orientation_error = Rotation.from_matrix(
                (goal[:,:,:3,:3] @ pose[:,:,:3,:3].transpose(0,1,3,2)).reshape(-1,3,3)).magnitude()
            return np.array([np.linalg.norm(relative_error), np.linalg.norm(orientation_error)])

        self.assertTrue((residual(repaired) < .1*residual(clipped)).all())
