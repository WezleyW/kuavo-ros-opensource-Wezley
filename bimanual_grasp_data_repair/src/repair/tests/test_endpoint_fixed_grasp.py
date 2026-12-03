import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ..endpoint_fixed_grasp import endpoint_fixed_grasp_run, carry_with_joins
from ..episode_commands import trajectory_fit_candidates


class EndpointGraspTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(0., 8.01, .02)
        t = self.t
        self.stages = np.select((t<1., t<2.5, t<4.5, t<7.),
                                ('grasp','lift','transfer','lower'), 'release')
        self.ids = np.flatnonzero(np.isin(self.stages, ['lift','transfer','lower']))
        self.poses = np.tile(np.eye(4),(len(t),2,1,1))
        self.torso = np.tile(np.eye(4),(len(t),1,1))
        self.axes = Rotation.from_euler('z',.2*np.sin(t))
        self.torso[:,:3,:3] = self.axes.as_matrix()
        self.torso[:,:3,3] = np.column_stack((0*t,0*t,.5+.08*np.sin(t)))
        self.common = Rotation.from_euler('y',.045*t)
        self.prior = np.eye(4)
        self.prior[:3,:3] = Rotation.from_euler('x',179.,degrees=True).as_matrix()
        self.prior[:3,3] = [.012,-.3,.018]
        self.command = self.prior.copy()
        self.command[:3,3] *= .75
        # Force the observed relative rotation across 180 degrees, while
        # the two palms still have a well-defined continuous midpoint.
        half = Rotation.from_euler('x', 89.+1.5*np.sin(.7*t), degrees=True)
        for h, rot in enumerate([self.common*half.inv(),self.common*half]):
            self.poses[:,h,:3,:3]=(self.axes.inv()*rot).as_matrix()
        self.pos = np.empty((len(t),2,3))
        self.pos[:,0] = np.array([.4,.16,.37])
        self.pos[:,1] = np.array([.45,-.18,.35])
        height = np.interp(t,[1.,2.5,4.5,7.],[.82,.95,.95,.84])
        self.center = np.column_stack((.5+.04*t,.005*t,height))

    def solve(self, ids, available, center):
        win = carry_with_joins(self.t,self.stages,available,ids)
        dp,dr,ref,info = endpoint_fixed_grasp_run(
            self.t[win],self.stages[win],ids-win[0],self.pos[win],self.poses[win,:,:3,:3],
            self.torso[win],center[win],self.poses[ids[[0,-1]]],self.prior,self.command)
        return win,dp,dr,ref,info

    def test_rigid_on_every_carry_frame_endpoints_and_phase_height(self):
        ids=self.ids
        win,dp,dr,ref,info=self.solve(ids,np.ones(len(self.t),bool),self.center)
        core=ids-win[0]
        np.testing.assert_array_equal(ref['path_tracking_weight'],1.)
        np.testing.assert_allclose(ref['path_reference_xyz_m'][[0,-1]],self.center[ids[[0,-1]]],atol=1e-13)
        transfer = self.stages[ids] == 'transfer'
        np.testing.assert_allclose(ref['path_reference_xyz_m'][transfer,2], np.median(self.center[ids[transfer],2]))
        mean=Rotation.from_quat(ref['grasp_common_quaternion_xyzw'])
        np.testing.assert_allclose((self.common[ids[[0,-1]]].inv()*mean[[0,-1]]).magnitude(),0.,atol=1e-12)
        executed=[self.axes[ids]*Rotation.from_rotvec(dr[core,h])*Rotation.from_matrix(self.poses[ids,h,:3,:3])
                  for h in (0,1)]
        corrected=np.stack([self.axes[ids].apply(self.pos[ids,h]+dp[core,h])+self.torso[ids,:3,3]
                            for h in (0,1)],axis=1)
        np.testing.assert_allclose(corrected.mean(axis=1),ref['path_reference_xyz_m'],atol=2e-13)
        landed = np.arange(np.flatnonzero(transfer)[-1], len(ids))
        self.assertEqual(info['landing_lock_s'], self.t[ids[landed[0]]])
        np.testing.assert_allclose(corrected[landed,:,:2] - corrected[-1,:,:2], 0., atol=2e-13)
        self.assertTrue(np.all(np.diff(corrected[landed,:,2],axis=0) <= 2e-13))
        self.assertTrue(np.all(corrected[landed[0],:,2] - corrected[-1,:,2] > .10))
        np.testing.assert_allclose((self.common[ids[-1]].inv()*mean[landed]).magnitude(),0.,atol=2e-13)
        for wrist in executed:
            np.testing.assert_allclose((wrist[-1].inv()*wrist[landed]).magnitude(),0.,atol=2e-13)
        delta=corrected[:,1]-corrected[:,0]
        np.testing.assert_allclose(executed[0].inv().apply(delta)-self.command[:3,3],0.,atol=2e-13)
        for hand in (0,1):
            body=mean.inv()*executed[hand]
            np.testing.assert_allclose((body[0].inv()*body).magnitude(),0.,atol=2e-13)
        np.testing.assert_allclose((executed[0].inv()*executed[1]*
                                    Rotation.from_matrix(self.command[:3,:3]).inv()).magnitude(),0.,atol=2e-13)
        np.testing.assert_array_equal(dp[[0,-1]],0.)
        np.testing.assert_array_equal(dr[[0,-1]],0.)

    def test_xy_noise_and_single_height_outlier_do_not_change_the_curve(self):
        valid=np.ones(len(self.t),bool)
        win,dp,dr,ref,_=self.solve(self.ids,valid,self.center)
        center=self.center.copy()
        center[self.ids[1:-1], :2] += .35*np.cos(self.t[self.ids[1:-1],None])
        center[np.flatnonzero(self.stages=='transfer')[10],2] += 1.
        _,p,r,other,_=self.solve(self.ids,valid,center)
        np.testing.assert_array_equal(p,dp)
        np.testing.assert_array_equal(r,dr)
        np.testing.assert_array_equal(other['path_reference_xyz_m'],ref['path_reference_xyz_m'])
        self.assertEqual(len(list(trajectory_fit_candidates(dp,dr,full_only=True))),1)

    def test_transfer_height_depends_on_demonstration_including_level_carry(self):
        valid = np.ones(len(self.t), bool)
        for rise in (0., .04, .31):
            with self.subTest(rise=rise):
                center = self.center.copy()
                center[:,2] = .8
                center[self.stages=='transfer',2] += rise
                _,_,_,ref,info = self.solve(self.ids,valid,center)
                self.assertAlmostEqual(info['transport_height_m'], .8+rise)
                self.assertAlmostEqual(ref['path_reference_xyz_m'][:,2].max(), .8+rise)

    def test_missing_release_flank_does_not_reintroduce_commands_during_lower(self):
        valid = self.stages != 'release'
        for ids in (self.ids, np.flatnonzero(self.stages=='lower')):
            with self.subTest(start=ids[0]):
                win,dp,dr,ref,_ = self.solve(ids,valid,self.center)
                lower = np.flatnonzero(self.stages[win]=='lower')
                np.testing.assert_array_equal(ref['path_tracking_weight'][self.stages[ids]=='lower'],1.)
                for hand in range(2):
                    xyz = (self.axes[win[lower]].apply(self.pos[win[lower],hand]+dp[lower,hand])
                           + self.torso[win[lower],:3,3])
                    wrist = (self.axes[win[lower]] * Rotation.from_rotvec(dr[lower,hand])
                             * Rotation.from_matrix(self.poses[win[lower],hand,:3,:3]))
                    np.testing.assert_allclose(xyz[:,:2]-xyz[-1,:2], 0., atol=2e-13)
                    np.testing.assert_allclose((wrist[-1].inv()*wrist).magnitude(), 0., atol=2e-13)

    def test_gap_does_not_blend_across_unavailable_data(self):
        valid=np.ones(len(self.t),bool)
        valid[self.ids[0]-1]=False
        win,dp,dr,ref,info=self.solve(self.ids,valid,self.center)
        self.assertEqual(win[0],self.ids[0])
        self.assertEqual(ref['path_tracking_weight'][0],0.)
        self.assertGreater(info['fixed_interval_s'][0],info['start_s'])
        np.testing.assert_array_equal(dp[0],0.)
