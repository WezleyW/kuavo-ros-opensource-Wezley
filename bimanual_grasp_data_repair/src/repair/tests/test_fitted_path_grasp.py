import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ..fitted_path_grasp import fitted_path_grasp_run
from ..joint_ik import arm_fk
from ..grasp_ik import native_wrist_targets, smooth_native_path


class NativeGraspSplineTests(unittest.TestCase):
    def test_filters_motion_in_absolute_joints_and_retains_endpoint_dynamics(self):
        t = np.linspace(0., 6., 1501)
        omega = 2.*np.pi*2.
        q = (.013*np.sin(omega*t))[:, None]*np.ones((1,14))
        v = (.013*omega*np.cos(omega*t))[:, None]*np.ones((1,14))
        a = -omega**2*q
        # Even if the instantaneous IK would inherit the source chatter, the
        # emitted native actions should suppress it throughout steady carry.
        d, dv, da = smooth_native_path(t, q, q.copy(), -np.ones_like(q), np.ones_like(q),
                                       (v, a, np.full_like(q, 20.)), np.full(14, 4.))
        core = (t>1.4) & (t<4.6)
        self.assertLess(np.std((q+d)[core]), .025*np.std(q[core]))
        for delta in (d, dv, da):
            np.testing.assert_array_equal(delta[[0,-1]], 0.)
        np.testing.assert_allclose(np.gradient((q+d)[:,0], t)[core], (v+dv)[core,0], atol=1e-4)
        np.testing.assert_allclose(np.gradient((v+dv)[:,0], t)[core], (a+da)[core,0], atol=1e-3)

    def test_constant_native_tracking_bias_preserves_the_requested_change(self):
        t = np.linspace(0., 5., 251)
        q = np.tile([-.6,.2,0.,-.7,0.,-.1,0.]*2,(len(t),1))
        q[:,3] += .06*np.sin(2.*t)
        fk = arm_fk(q)
        raw_p = fk[:,:,:3,3] - [.022,.003,-.006]
        raw_q = np.empty((len(t),2,4))
        for hand in (0,1):
            r = Rotation.from_matrix(fk[:,hand,:3,:3]) * Rotation.from_euler('x',.35)
            raw_q[:,hand] = r.as_quat()
        raw_q[::2] *= -1.
        dp = np.broadcast_to([.025,.015,0.], (len(t),2,3)).copy()
        dr = np.broadcast_to([.06,-.02,0.], dp.shape).copy()
        out_p, out_r = native_wrist_targets(t, q, dp, dr, t, raw_p, raw_q)
        np.testing.assert_allclose(out_p, dp, atol=1e-12)
        np.testing.assert_allclose(out_r, dr, atol=1e-12)

    def test_landing_keeps_bias_fixed_as_torso_pitches(self):
        t = np.linspace(0., 8., 401)
        q = np.tile([-.6,.2,0.,-.7,0.,-.1,0.]*2,(len(t),1))
        fk = arm_fk(q)
        axes = Rotation.from_euler('y', .15*t)
        raw = Rotation.from_euler('x', .09*t)
        p = fk[:,:,:3,3] + (.01*t)[:,None,None]
        raw_quat = np.stack([raw.as_quat()]*2,axis=1)
        # A vertical path with constant base-frame orientation, expressed in torso axes.
        base_p = np.column_stack((0*t+.6, 0*t, .95-.025*t))
        target = axes.inv().apply(base_p)
        primary = axes.inv()*raw.inv()
        dr = np.stack([primary.as_rotvec()]*2,axis=1)
        dp,dr = native_wrist_targets(t,q,target[:,None,:]-p,dr,t,p,raw_quat,[(1.,3.,6.,7.)])
        locked = (t >= 3.) & (t <= 6.)
        for hand in (0,1):
            base_xyz = axes.apply(fk[:,hand,:3,3]+dp[:,hand])
            base_rot = axes*Rotation.from_rotvec(dr[:,hand])*Rotation.from_matrix(fk[:,hand,:3,:3])
            np.testing.assert_allclose(np.diff(base_xyz[locked]-base_p[locked],axis=0),0.,atol=1e-12)
            np.testing.assert_allclose((base_rot[locked][0].inv()*base_rot[locked]).magnitude(),0.,atol=1e-12)


class SmoothGraspTests(unittest.TestCase):
    def setUp(self):
        self.t = np.linspace(0, 10, 501)
        t = self.t
        noise = np.sin(2*np.pi*1.6*t)
        center = np.column_stack((.65+.03*t, .025*np.sin(.5*t), .9+.06*np.sin(np.pi*t/10)))
        center_clean = center.copy()
        center[:, 1] += .012*noise
        self.clean = center_clean
        self.axes = Rotation.from_euler('y', .18*np.sin(t))
        self.origin = np.column_stack((.02*np.sin(t), np.zeros_like(t), .5+.04*np.cos(t/2)))
        self.torso = np.tile(np.eye(4), (len(t),1,1))
        self.torso[:,:3,:3] = self.axes.as_matrix()
        self.torso[:,:3,3] = self.origin
        heading = Rotation.from_euler('z', .03*t + .12*noise)
        # Deliberately use a relative orientation close to a half-turn.
        wrist = Rotation.from_euler('x',np.deg2rad(178.))
        prior=np.eye(4)
        prior[:3,:3] = wrist.as_matrix()
        prior[:3,3] = [0.,-.38,0.]
        cmd_prior = prior.copy()
        cmd_prior[:3,3] = [0.,-.27,0.]
        lever = np.column_stack((.012*noise, -.19+.013*noise, .025*noise))
        prelever=lever.copy();prelever[:,1]+=.055
        relative = Rotation.from_euler('x',.18*noise)
        world_l = heading * relative.inv()
        world_r = heading * relative * wrist
        self.rot = np.stack([(self.axes.inv()*r).as_matrix() for r in (world_l,world_r)],axis=1)
        measured=np.tile(np.eye(4),(len(t),2,1,1));measured[:,:,:3,:3]=self.rot
        p=np.empty((len(t),2,3))
        for h,sign in enumerate((-1.,1.)):
            measured[:,h,:3,3]=self.axes.inv().apply(center+sign*heading.apply(lever)-self.origin)
            p[:,h]=self.axes.inv().apply(center+[.01,0,0]+sign*heading.apply(prelever)-self.origin)
        self.p=p
        self.args=t,p,self.rot,measured,center,center_clean,self.torso,prior,cmd_prior
        self.dp,self.dr,self.audit,self.ref = fitted_path_grasp_run(*self.args)

    def test_pair_is_stable_and_smooth_in_moving_torso(self):
        core=self.ref['path_tracking_weight'] == 1.
        corrected=np.stack([self.axes.apply((self.p+self.dp)[:,h])+self.origin for h in (0,1)],axis=1)
        center=corrected.mean(axis=1)
        np.testing.assert_allclose(center[core],(self.clean+[.01,0,0])[core],atol=1e-12)
        p_raw=np.stack([self.axes.apply(self.p[:,h])+self.origin for h in (0,1)],axis=1)
        before=(p_raw[:,1]-p_raw[:,0])/2
        after=(corrected[:,1]-corrected[:,0])/2
        common=Rotation.from_quat(self.ref['grasp_common_quaternion_xyzw'])
        local=common.inv().apply(after)[core]
        np.testing.assert_allclose(local[:,[0,2]],0.,atol=1e-12)
        self.assertLess(np.ptp(np.linalg.norm(local,axis=1)), .008001)
        self.assertGreater(np.min(np.linalg.norm(local,axis=1)), .1)
        self.assertLess(np.max(np.linalg.norm(local,axis=1)), .16)
        self.assertLess(np.max(abs(np.diff(after[core],n=2,axis=0))),
                        .02*np.max(abs(np.diff(before[core],n=2,axis=0))))
        left,right=[self.axes * Rotation.from_rotvec(self.dr[:,h]) * Rotation.from_matrix(self.rot[:,h])
                    for h in (0,1)]
        relative=left[core].inv()*right[core]
        np.testing.assert_allclose((relative[0].inv()*relative).magnitude(),0.,atol=1e-12)
        self.assertLess(np.max((left[core][:-1].inv()*left[core][1:]).magnitude()),.005)
        np.testing.assert_array_equal(self.dp[[0,-1]],0.)
        np.testing.assert_array_equal(self.dr[[0,-1]],0.)


if __name__ == '__main__':
    unittest.main()
