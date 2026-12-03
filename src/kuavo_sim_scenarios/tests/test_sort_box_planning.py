"""Numerical contracts that protect collection labels and research perturbations."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import json
from sort_box_planning import HumanNoise, MotionPath, Planner, continuous_spline, SimulationClock, transform, inside_container, apply_common_correction, sample_pinch

PROFILE=json.loads((Path(__file__).resolve().parents[1]/'config/human_teleop_profile.json').read_text())


class CollectionContracts(unittest.TestCase):
    def test_coordinated_path_has_unique_knots_and_moving_transfer_corners(self):
        planner=Planner(Path(__file__).resolve().parents[3])
        box=transform([.66,.02,.75],np.eye(3));shell=transform([1.05,0.,.6],np.eye(3))
        plan=planner.plan(box,shell,PROFILE,grasp_offsets_xz=np.zeros((2,2)))
        np.testing.assert_array_equal(plan['pinch_each_m'],sample_pinch(1,PROFILE['pinch_mean'],PROFILE['pinch_threshold']))
        motion=MotionPath(plan)
        self.assertGreater(np.min(np.diff(motion.times)),.01)
        self.assertGreater(np.linalg.norm(motion.position(plan['phase_times']['lift'],1)),.005)
        self.assertGreater(np.linalg.norm(motion.position(plan['phase_times']['transfer'],1)),.005)
        np.testing.assert_allclose(motion.torso_configuration(0),planner.q0,atol=1e-5)
        t=plan['phase_times']['lift']
        self.assertGreater(sum(motion.torso_configuration(t)[:3])-sum(motion.q(t)[:3]),.05)
        # A randomized lateral spawn must transfer back to shell Y, not keep
        # carrying the original box's lateral offset into the cavity wall.
        lower=motion.sample(plan['phase_times']['lower'])[0]
        self.assertAlmostEqual(lower[:,1,3].mean(),0.,places=8)

    def test_pinch_is_independent_per_hand_and_uniform_about_fixed_mean(self):
        mean,threshold=.079,.007
        draws=np.array([sample_pinch(seed,mean,threshold) for seed in range(2000)])
        self.assertTrue(np.all(draws>=mean-threshold))
        self.assertTrue(np.all(draws<=mean+threshold))
        self.assertTrue(np.all(draws[:,0]!=draws[:,1]))
        np.testing.assert_allclose(draws.mean(axis=0),mean,atol=.0003)
        np.testing.assert_allclose(draws.var(axis=0),threshold**2/3,rtol=.08)
        self.assertLess(abs(np.corrcoef(draws.T)[0,1]),.08)
        np.testing.assert_array_equal(sample_pinch(17,mean,threshold),draws[17])
        np.testing.assert_array_equal(sample_pinch(17,.08,0.),[.08,.08])
        for mean,threshold in ((-.1,0),(.1,-.01),(.01,.1),(np.nan,.01),(.1,np.inf)):
            with self.assertRaises(ValueError): sample_pinch(1,mean,threshold)

    def test_pinch_pair_is_preserved_until_both_hands_unload_and_release(self):
        hands=np.array([transform([.6,.2,.8],np.eye(3)),transform([.6,-.2,.8],np.eye(3))])
        phases=dict(grasp=2.,lift=4.,transfer=6.,lower=10.,release=12.,withdraw=14.)
        plan=dict(knots=[dict(time=t,hands=hands.tolist(),q=[0.]*18) for t in (0.,2.,6.,10.,12.,14.)],
                  phase_times=phases,pinch_each_m=[.072,.086])
        motion=MotionPath(plan)
        np.testing.assert_array_equal(motion.sample(0)[2],[0.,0.])
        np.testing.assert_allclose(motion.sample(4)[2],[.072,.086])
        np.testing.assert_allclose(motion.sample(10)[2],np.array([.072,.086])*.35)
        np.testing.assert_allclose(motion.sample(12)[2],[0.,0.],atol=1e-15)
        # Modifying a returned sample must not change the stored episode bias.
        motion.sample(4)[2][:]=0.
        np.testing.assert_allclose(motion.sample(4)[2],[.072,.086])
        plan['pinch_each_m']=.08
        np.testing.assert_allclose(MotionPath(plan).sample(4)[2],[.08,.08])

    def test_noise_is_rate_independent_smooth_and_has_waist_yaw(self):
        a,b=HumanNoise(5,30.,PROFILE),HumanNoise(5,30.,PROFILE)
        t=np.arange(0.,30.,.02)
        np.testing.assert_array_equal(a.sample(t),b.sample(t))
        np.testing.assert_array_equal(a.sample(t),a.sample(np.arange(0.,30.,.01))[::2])
        self.assertTrue(np.all(np.abs(a.sample(t))<=a.bounds+1e-6))
        np.testing.assert_allclose(a.sample(0),0.,atol=1e-12)
        self.assertGreater(np.ptp(a.sample(t)[:,-1]),.02)
        self.assertGreater(np.max(np.abs(a.sample(t)[:,3:6])),.012)
        # White position noise has unbounded finite-difference acceleration as
        # dt shrinks. Here the analytic C2 acceleration agrees across a knot.
        for knot in a.times[20:-20:37]:
            np.testing.assert_allclose(a.spline(knot-1e-7,2),a.spline(knot+1e-7,2),atol=2e-5)

    def test_noise_strength_is_per_sqrt_second_not_per_sample(self):
        profile=dict(PROFILE,smoothing_time_s=0.)
        for name in ('common_position','relative_position','common_rotation','relative_rotation'):
            profile['cumulative_%s_std' % name]=[0.]*3
            profile['cumulative_%s_threshold' % name]=[100.]*3
        profile['cumulative_common_position_std']=[.005,0.,0.]
        profile['cumulative_yaw_std']=0.
        # Unit normal draws isolate the sqrt(dt) units and the retention law;
        # recover the latent accumulation by inverting the soft limit.
        with patch('sort_box_planning.np.random.default_rng') as factory:
            factory.return_value.normal.side_effect=lambda size:np.ones(size)
            noise=HumanNoise(1,2.,profile,scale=2.)
        retained=np.exp(-.05/profile['correction_memory_s'])
        expected=.005*np.sqrt(.05)*2.*(1.-retained**20)/(1.-retained)
        recovered=100.*np.arctanh(noise.sample(1.)[0]/100.)
        self.assertAlmostEqual(recovered,expected,places=12)
        np.testing.assert_allclose(noise.sample(1.)[1:],0.,atol=1e-15)

    def test_noise_threshold_zero_and_high_scale_are_finite_and_continuously_bounded(self):
        profile=dict(PROFILE,cumulative_common_position_threshold=[0.,.002,.001],
                     cumulative_relative_rotation_threshold=[0.,0.,0.],cumulative_yaw_threshold=0.)
        noise=HumanNoise(5,5.,profile,scale=100.)
        values=noise.sample(np.linspace(0,5,5001))
        self.assertTrue(np.all(np.isfinite(values)))
        self.assertTrue(np.all(np.abs(values)<=noise.bounds+1e-12))
        np.testing.assert_allclose(values[:,[0,9,10,11,12]],0.,atol=1e-15)
        np.testing.assert_allclose(HumanNoise(5,5.,PROFILE,scale=0.).sample([0.,1.,5.]),0.)

    def test_noise_rejects_invalid_standard_deviations_and_thresholds(self):
        for key,value in [('cumulative_common_position_std',[-1.,0.,0.]),
                          ('cumulative_relative_rotation_threshold',[np.inf,0.,0.]),
                          ('cumulative_common_rotation_std',[0.,0.]),
                          ('cumulative_yaw_std',[.05]),('cumulative_yaw_threshold',np.nan)]:
            with self.assertRaises(ValueError): HumanNoise(1,2.,dict(PROFILE,**{key:value}))
        for scale in (-1.,np.nan,np.inf):
            with self.assertRaises(ValueError): HumanNoise(1,2.,PROFILE,scale=scale)

    def test_interior_waypoints_do_not_reset_velocity(self):
        spline=continuous_spline([0.,1.,2.,3.],np.array([[0.],[1.],[2.],[3.]]))
        self.assertGreater(float(spline(1.,1)[0]),.5)
        for knot in [1.,2.]:
            np.testing.assert_allclose(spline(knot-1e-7,1),spline(knot+1e-7,1),atol=1e-5)
            np.testing.assert_allclose(spline(knot-1e-7,2),spline(knot+1e-7,2),atol=1e-5)
        np.testing.assert_allclose(spline(0.,1),0.)
        np.testing.assert_allclose(spline(0.,2),0.)

    def test_grasp_and_clearance_path_does_not_overshoot_height(self):
        t=np.array([0.,2.6,4.8,8.,13.8,17.4,20.,22.])
        z=np.array([.972,.84,.815,1.045,1.045,.835,.835,1.015])
        spline=continuous_spline(t,z,shape_preserving=True)
        for i in range(len(t)-1):
            samples=spline(np.linspace(t[i],t[i+1],100))
            self.assertGreaterEqual(samples.min(),min(z[i],z[i+1])-1e-12)
            self.assertLessEqual(samples.max(),max(z[i],z[i+1])+1e-12)

    def test_interpolated_sim_clock_never_reverses_or_runs_while_paused(self):
        c=SimulationClock();c.observe(1.,10.)
        self.assertGreater(c.now(10.01),1.)
        c.observe(1.005,10.02)
        last=c.now(10.02)
        self.assertGreaterEqual(c.now(10.021),last)
        stopped=c.now(11.)
        self.assertEqual(c.now(30.),stopped)

    def test_visual_alignment_does_not_repair_relative_command_errors(self):
        pair=np.array([transform([.6,.15,.9],Rot.from_rotvec([.1,.3,.2]).as_matrix()),
                       transform([.62,-.13,.87],Rot.from_rotvec([.05,.2,-.1]).as_matrix())])
        corrected=apply_common_correction(pair,np.array([.7,0,.8]),np.array([.02,-.01,.03,.2,-.1,.05]))
        np.testing.assert_allclose(np.linalg.inv(corrected[0])@corrected[1],np.linalg.inv(pair[0])@pair[1],atol=1e-12)

    def test_near_wall_and_wall_supported_placements(self):
        shell = transform([1.04, .02, .60], np.eye(3))
        half = np.full(3, .15)
        velocity = np.zeros(6)
        support = dict(bottom=9.8, left=0., right=0., walls=1.)
        # The carton rests flat with just 0.5 mm of side clearance.
        box = transform([1.04, .0495, .77], np.eye(3))
        self.assertTrue(inside_container(box, velocity, half, shell, support))
        # Same horizontal pose but the carton is resting at rim height.
        box[2, 3] += .13
        self.assertFalse(inside_container(box, velocity, half, shell, support))
        # Partial bottom contact cannot certify a tilted face.
        box = transform([1.04, .02, .62], Rot.from_euler('x', 5, degrees=True).as_matrix())
        box[2, 3] += np.abs(box[2, :3]) @ half
        self.assertFalse(inside_container(box, velocity, half, shell, support))

    def test_success_requires_oriented_containment_rest_and_release(self):
        shell=transform([1.05,0,.6],np.eye(3))
        box=transform([1.05,0,.77],np.eye(3))
        vel=np.zeros(6);contacts={'bottom':4.9,'left':0.,'right':0.}
        self.assertTrue(inside_container(box,vel,np.array([.15]*3),shell,contacts))
        # Centre alone is insufficient: a 45-degree 30cm cube exceeds cavity.
        box[:3,:3]=Rot.from_euler('z',45,degrees=True).as_matrix()
        self.assertFalse(inside_container(box,vel,np.array([.15]*3),shell,contacts))
        box[:3,:3]=np.eye(3);contacts['left']=5.
        self.assertFalse(inside_container(box,vel,np.array([.15]*3),shell,contacts))
        contacts['left']=0.;vel[3]=.1
        self.assertFalse(inside_container(box,vel,np.array([.15]*3),shell,contacts))


if __name__=='__main__': unittest.main()
