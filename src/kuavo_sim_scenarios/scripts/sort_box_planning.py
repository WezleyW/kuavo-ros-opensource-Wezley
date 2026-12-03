"""Geometric task planning only. This module NEVER writes to the running simulator.

MuJoCo FK is evaluated in a separate mjData, as in the competition pick planner.
Planned poses are *command intentions*, not prescribed measured robot/object motion.
"""
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline, BPoly, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot, RotationSpline

JOINTS = ['knee_joint', 'leg_joint', 'waist_pitch_joint', 'waist_yaw_joint'] + [
    'zarm_%s%d_joint' % (s, j) for s in 'lr' for j in range(1, 8)]
INITIAL_ARMS = [-.6, 0., 0., -1., 0., 0., 0.] * 2


def transform(p, r):
    out = np.eye(4)
    out[:3, 3], out[:3, :3] = p, np.asarray(r).reshape(3, 3)
    return out


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x*x*x*(10.+x*(-15.+6.*x))


def interpolate(a, b, fraction):
    out = a.copy()
    out[:3, 3] += fraction * (b[:3, 3] - a[:3, 3])
    delta = Rot.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()
    out[:3, :3] = a[:3, :3] @ Rot.from_rotvec(fraction * delta).as_matrix()
    return out


def continuous_spline(times, values, shape_preserving=False):
    """C2 quintic Hermite path, with no velocity reset at interior waypoints."""
    values=np.asarray(values)
    if shape_preserving:
        # Monotone Bernstein control points prevent a global spline from
        # dipping below the side-grasp height or the container-clearance arc.
        velocity=PchipInterpolator(times,values,axis=0)(times,1)
        acceleration=np.zeros_like(values)
        for i,dt in enumerate(np.diff(times)):
            delta=np.abs(values[i+1]-values[i])
            budget=2.5*delta/dt
            total=np.abs(velocity[i])+np.abs(velocity[i+1])
            factor=np.minimum(1.,budget/np.maximum(total,1e-12))
            velocity[i]*=factor;velocity[i+1]*=factor
    else:
        guide=CubicSpline(times,values,bc_type='clamped',axis=0)
        velocity=guide(times,1);acceleration=guide(times,2)
    velocity[[0,-1]]=0.;acceleration[[0,-1]]=0.
    return BPoly.from_derivatives(times,[[p,v,a] for p,v,a in zip(values,velocity,acceleration)])


class HumanNoise:
    """Smooth common/differential accumulated error fitted to original demos.

    Gaussian increments are accumulated on a fixed 50ms grid, filtered over
    300ms, smoothly bounded and interpolated with C2 continuity. Sampling at
    another publication rate does not change the generated trace. These are
    pilot command variations, not an identified human sensor-noise model.
    """
    def __init__(self,seed,duration,profile,scale=1.):
        self.times=np.arange(0.,duration+.101,.05)
        def components(suffix):
            parts=[]
            for name in ('common_position','relative_position','common_rotation','relative_rotation','yaw'):
                key='cumulative_%s_%s' % (name,suffix)
                value=np.asarray(profile[key],dtype=float)
                expected=() if name=='yaw' else (3,)
                if value.shape!=expected or not np.all(np.isfinite(value)) or np.any(value<0):
                    raise ValueError('%s must contain finite non-negative %s' % (key,'scalar' if name=='yaw' else 'XYZ components'))
                parts.extend(value.reshape(-1))
            return np.asarray(parts)
        # *_std is diffusion strength (m or rad per sqrt(second)); the actual
        # Gaussian increment standard deviation is std * sqrt(dt) * scale.
        self.sigma=components('std')
        self.bounds=components('threshold')
        memory=float(profile.get('correction_memory_s',5.))
        smoothing=float(profile['smoothing_time_s'])
        if not np.isfinite(scale) or scale<0:
            raise ValueError('cumulative_noise_scale must be finite and non-negative')
        if not np.isfinite(memory) or memory<=0 or not np.isfinite(smoothing) or smoothing<0:
            raise ValueError('correction_memory_s must be positive and smoothing_time_s non-negative')
        self.increment_std=self.sigma*np.sqrt(.05)*scale
        rng=np.random.default_rng(seed)
        increments=rng.normal(size=(len(self.times),13))*self.increment_std
        values=np.zeros_like(increments)
        # Accumulated, correlated errors with slow human corrective return.
        # A pure random walk held during precision insertion tends to drift to
        # a bound forever, unlike the observed corrective human commands.
        retention=np.exp(-.05/memory)
        for i in range(1,len(values)):values[i]=retention*values[i-1]+increments[i]
        if smoothing>0:
            values=gaussian_filter1d(values,smoothing/.05,axis=0,mode='nearest')
        values-=values[0]
        normalized=np.divide(values,self.bounds,out=np.zeros_like(values),where=self.bounds>0)
        values=self.bounds*np.tanh(normalized)
        values*=smoothstep(self.times/.9)[:,None]
        # Keep the continuous trace within the configured component bounds,
        # including between samples; a global cubic guide can overshoot them.
        self.spline=continuous_spline(self.times,values,shape_preserving=True)

    def sample(self,t):
        return self.spline(np.clip(t,self.times[0],self.times[-1]))


def sample_pinch(seed,mean,threshold):
    """Independent left/right inward biases, fixed for one episode (metres)."""
    mean,threshold=float(mean),float(threshold)
    if not np.isfinite(mean) or not np.isfinite(threshold) or threshold<0 or mean<threshold:
        raise ValueError('pinch_mean and pinch_threshold must be finite with 0 <= threshold <= mean')
    return np.random.default_rng(seed).uniform(mean-threshold,mean+threshold,size=2)


class MotionPath:
    def __init__(self,plan):
        self.times=np.array([k['time'] for k in plan['knots']])
        self.hands=np.array([k['hands'] for k in plan['knots']])
        self.position=continuous_spline(self.times,self.hands[:,:,:3,3],shape_preserving=True)
        self.rotation=[RotationSpline(self.times,Rot.from_matrix(self.hands[:,i,:3,:3])) for i in range(2)]
        self.q=continuous_spline(self.times,[k['q'] for k in plan['knots']],shape_preserving=True)
        self.phases=plan['phase_times'];self.duration=self.times[-1]
        # Scalar support keeps previously saved plans readable; new plans
        # always record the two independently sampled values [left, right].
        self.pinch=np.broadcast_to(np.asarray(plan['pinch_each_m'],dtype=float),(2,)).copy()

    def torso_configuration(self,t):
        # Torso has much lower tracking bandwidth than the hands. Recruit it
        # during the last part of lifting, before the arms exhaust their reach.
        lead=1.4*smoothstep((t-(self.phases['lift']-1.6))/1.6)
        return self.q(min(float(t+lead),self.duration))

    def sample(self,t):
        t=float(np.clip(t,0.,self.duration));hands=np.tile(np.eye(4),(2,1,1))
        hands[:,:3,3]=self.position(t)
        for i in range(2):hands[i,:3,:3]=self.rotation[i](t).as_matrix()
        g=self.phases['grasp'];r=self.phases['lower'];end=self.phases['release']
        pinch=self.pinch*smoothstep((t/g-.32)/.68)*(1.-smoothstep((t-r)/(end-r)))
        # Human placement unloads the squeeze before the palms move away.
        # Keeping the full carry preload while touching a rim can wedge the
        # cube at an angle and prevent gravity from seating it on the floor.
        lower_start=self.phases['transfer']
        unload=smoothstep((t-(lower_start+.45*(r-lower_start)))/(.55*(r-lower_start)))
        pinch*=1.-.65*unload
        phase=next((n for n,e in self.phases.items() if t<e-1e-9),'verify')
        return hands,self.q(t),pinch,phase


class SimulationClock:
    """Interpolate sparse observer time; never step backwards or run on stale data."""
    def __init__(self):
        self.observation=None;self.last=0.

    def observe(self,sim_time,wall_time):
        old=self.observation;rate=1. if old is None else old[2]
        if old is not None and wall_time-old[1]>.001:
            measured=(sim_time-old[0])/(wall_time-old[1])
            if .1<measured<3.:rate=.9*rate+.1*measured
        self.observation=(sim_time,wall_time,rate)

    def now(self,wall_time):
        sample=self.observation
        if sample is None:return self.last
        sim,wall,rate=sample
        self.last=max(self.last,sim+np.clip(wall_time-wall,0.,.025)*rate)
        return self.last


def apply_common_correction(pair,pivot,correction):
    """Move both commands by one SE(3); preserve their noisy relative pose."""
    result=pair.copy();rotation=Rot.from_rotvec(correction[3:]).as_matrix()
    for i in range(2):
        result[i,:3,3]=pivot+rotation@(pair[i,:3,3]-pivot)+correction[:3]
        result[i,:3,:3]=rotation@pair[i,:3,:3]
    return result


def box_in_container_frame(box,half_size,container):
    corners = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    points = corners * half_size @ box[:3, :3].T + box[:3, 3]
    return (points-container[:3, 3]) @ container[:3, :3]


# The shell is 36 cm across internally; MuJoCo soft contact can compress a
# touching side by a fraction of a millimetre. A positive clearance is optional.
CAVITY_HALF_WIDTH_M = .18
CONTACT_TOLERANCE_M = .001
FLOOR_HEIGHT_M = .020


def fits_cavity(points):
    return np.max(np.abs(points[:, :2])) <= CAVITY_HALF_WIDTH_M + CONTACT_TOLERANCE_M


def rests_on_container_floor(box, velocity, half_size, container, bottom_force):
    """Check containment, a flat supported face, and a stationary carton."""
    local = box_in_container_frame(box, half_size, container)
    # Sorting works for any resting face of the cube, including a yawed box.
    # A single low vertex may be on the bottom while the opposite edge is on a wall.
    bottom_face_z = np.sort(local[:, 2])[:4]
    return (fits_cavity(local)
            and np.all(np.abs(bottom_face_z - FLOOR_HEIGHT_M) <= .005)
            and np.ptp(bottom_face_z) <= .005
            and np.linalg.norm(velocity[:3]) < .12
            and np.linalg.norm(velocity[3:]) < .025
            and bottom_force > 2.)


def inside_container(box, velocity, half_size, container, contacts):
    """Collection and policy evaluation additionally require the hands to release."""
    return (rests_on_container_floor(box, velocity, half_size, container, contacts.get('bottom', 0.))
            and contacts.get('left', 0.) + contacts.get('right', 0.) < .25)


class Planner:
    def __init__(self, workspace, scene_path=None):
        self.workspace = Path(workspace)
        root = self.workspace/'src/kuavo_assets/models/biped_s400062'
        self.model = mujoco.MjModel.from_xml_path(str(scene_path or root/'xml/scene_sort_box.xml'))
        self.data = mujoco.MjData(self.model)
        ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        if min(ids) < 0:
            raise ValueError('Scene joint contract changed')
        self.adr = self.model.jnt_qposadr[ids]
        self.limits = self.model.jnt_range[ids].copy()
        self.limits[4] = self.limits[11] = [-2.4, .6]
        self.limits[5] = [-.349, 1.46]
        self.limits[12] = [-1.46, .349]
        self.limits[6] = [-1.483, .46]
        self.limits[13] = [-.46, 1.483]
        self.body = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
                     for n in ('l_hand_base','r_hand_base','waist_yaw_link','base_link',
                               'zarm_l1_link','zarm_r1_link')}
        urdf = ET.parse(root/'urdf/biped_s400062.urdf').getroot()
        def fixed(child):
            j = next(j for j in urdf.findall('joint') if j.find('child').get('link') == child)
            o = j.find('origin')
            return transform(np.fromstring(o.get('xyz','0 0 0'), sep=' '),
                             Rot.from_euler('xyz', np.fromstring(o.get('rpy','0 0 0'), sep=' ')).as_matrix())
        self.hand_to_tcp = [np.linalg.inv(fixed(s+'_hand_base')) @ fixed('zarm_'+s+'7_end_effector') for s in 'lr']
        self.q0 = np.array([0.]*4 + INITIAL_ARMS)
        for s in 'lr':
            j = mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,s+'_thumb_j1')
            self.data.qpos[self.model.jnt_qposadr[j]] = .2
        self.fk(self.q0)
        self.base = self.pose('base_link')
        torso = self.pose('waist_yaw_link')
        self.anchor_feature = np.array([torso[2,3]-self.base[2,3], 0., 0.])
        self.alignment = []
        for i,s in enumerate('lr'):
            shoulder = np.linalg.inv(torso) @ self.pose('zarm_'+s+'1_link')
            self.alignment.append(shoulder[:3,3]-[0., .15 if i==0 else -.15, .42])

    def pose(self, name):
        i = self.body[name]
        return transform(self.data.xpos[i].copy(), self.data.xmat[i].copy())

    def fk(self, q):
        self.data.qpos[self.adr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return np.array([self.pose('l_hand_base'), self.pose('r_hand_base')])

    def solve(self, targets, seed, posture_weight=.2):
        active = np.arange(18)  # Four lower-body joints, including free waist yaw.
        def residual(x):
            q = seed.copy(); q[active] = x
            hands = self.fk(q)
            error = []
            for hand, target in zip(hands, targets):
                error.extend(30.*(hand[:3,3]-target[:3,3]))
                error.extend(5.*Rot.from_matrix(target[:3,:3].T@hand[:3,:3]).as_rotvec())
            # Soft regularization is not a joint lock; all 18 DoFs participate.
            error.extend(.012*(x-seed[active]))
            error.extend(.025*q[:4])
            error.extend(posture_weight*(q[[7,14]]+.8))  # Soft bent-elbow posture preference.
            return error
        lo, hi = self.limits[active].T
        result = least_squares(residual, np.clip(seed[active], lo+1e-7, hi-1e-7),
                               bounds=(lo+1e-8,hi-1e-8), max_nfev=120,
                               ftol=1e-7, xtol=1e-7, gtol=1e-7)
        q = seed.copy(); q[active] = result.x
        actual = self.fk(q)
        mujoco.mj_collision(self.model, self.data)
        dp = max(np.linalg.norm(a[:3,3]-t[:3,3]) for a,t in zip(actual,targets))
        dr = max(np.linalg.norm(Rot.from_matrix(t[:3,:3].T@a[:3,:3]).as_rotvec()) for a,t in zip(actual,targets))
        if dp > .012 or dr > .10:
            raise RuntimeError('Whole-body IK unreachable: position %.4fm, orientation %.3frad' % (dp,dr))
        table_contacts = []
        for c in self.data.contact:
            a,b = (self.model.geom_bodyid[g] for g in (c.geom1,c.geom2))
            names = [mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,i) or '' for i in (a,b)]
            if 'sort_table' in names and any(n.startswith(('zarm_','l_','r_')) for n in names) and c.dist < -.002:
                table_contacts.append(float(c.dist))
        if table_contacts:
            raise RuntimeError('Planned arm-table penetration: %s' % table_contacts)
        return q, {'position_error_m':dp,'rotation_error_rad':dr}

    def source_poses(self, hands, q, observed_torso=None):
        self.fk(q)
        torso = self.pose('waist_yaw_link')
        result = []
        for i,h in enumerate(hands):
            # The VR source is chest-relative. Use actual chest feedback for
            # this conversion: a redundant waist solution need not equal the
            # offline feasibility seed, even with the same height/pitch.
            t = np.linalg.inv(torso if observed_torso is None else observed_torso) @ h @ self.hand_to_tcp[i]
            t[:3,3] -= self.alignment[i]
            result.append(t)
        feature = np.array([torso[2,3]-self.base[2,3], sum(q[:3]), q[3]])
        return np.array(result), feature-self.anchor_feature

    def task_targets(self, box, container, hand_y=.218, offsets=None, rotations=None):
        # Fingers forward; inward palm normals oppose each other on +/-Y.
        if rotations is None:
            rotations = [Rot.from_euler('y', np.pi/2).as_matrix(),
                         Rot.from_euler('z', np.pi).as_matrix() @ Rot.from_euler('y', -np.pi/2).as_matrix()]
        # Centre the palm contact patch lower on the 30cm side. The former
        # +65mm hand-base height plus positive grasp jitter could leave only
        # fingers carrying the carton; +45mm retains palm overlap.
        local = np.array([transform([-.065, sign*hand_y, .045],r)
                          for sign,r in zip((1,-1),rotations)])
        if offsets is not None:
            local[:,:3,3] += offsets
        pick = box @ local
        lift = pick.copy(); lift[:,2,3] += .23
        placed = container.copy()
        placed[:3,3] += container[:3,2]*.17
        lower = placed @ local
        move = lower.copy(); move[:,2,3] += box[2,3]+.23-placed[2,3]
        return pick,lift,move,lower

    def plan(self,box,container,profile,seed=1,hand_y=.218,pinch_mean=None,pinch_threshold=None,grasp_offsets_xz=None):
        offsets=np.zeros((2,3))
        if grasp_offsets_xz is not None:
            offsets[:,[0,2]]=np.asarray(grasp_offsets_xz)
        common=offsets.mean(axis=0)
        pick,lift,move,lower=self.task_targets(box,container,hand_y,offsets,profile.get('demonstrated_hand_base_rotations'))
        pinch_mean=profile['pinch_mean'] if pinch_mean is None else pinch_mean
        pinch_threshold=profile['pinch_threshold'] if pinch_threshold is None else pinch_threshold
        pinch=sample_pinch(seed,pinch_mean,pinch_threshold)
        initial=self.fk(self.q0).copy()
        # One continuous reach-to-grasp, curved outside the box until the palm
        # is alongside it. This waypoint is never a separate stop/state.
        ingress=pick.copy();ingress[:,2,3]+=.025
        ingress[:,1,3]=initial[:,1,3]+common[1]
        ingress[:,0,3]=.8*pick[:,0,3]+.2*initial[:,0,3]
        lift_mid=pick.copy();lift_mid[:,2,3]+=.13
        transfer_mid=np.array([interpolate(a,b,.5) for a,b in zip(lift,move)])
        # Round the two corners: start reaching while finishing the lift;
        # start lowering above the rim while finishing the horizontal reach.
        direction=container[:2,3]-box[:2,3]
        direction/=max(np.linalg.norm(direction),1e-9)
        lift[:,:2,3]+=.025*direction
        corner=move.copy();corner[:,:2,3]-=.050*direction;corner[:,2,3]-=.005
        move[:,2,3]-=.025
        released=lower.copy();released[0,:3,3]+=.075*container[:3,1];released[1,:3,3]-=.075*container[:3,1]
        withdrawn=released.copy();withdrawn[:,2,3]+=.18
        key_times=[0.,2.6,4.8,6.4,8.0,10.9,12.8,13.8,18.6,21.2,23.2]
        key_hands=np.array([initial,ingress,pick,lift_mid,lift,transfer_mid,corner,move,lower,released,withdrawn])
        position=continuous_spline(key_times,key_hands[:,:,:3,3],shape_preserving=True)
        rotation=[RotationSpline(key_times,Rot.from_matrix(key_hands[:,i,:3,:3])) for i in range(2)]
        # arange(4.8) and a literal 4.8 differ by floating-point roundoff.
        # Near-duplicate knots make the joint/torso spline ill-conditioned.
        times=np.unique(np.round(np.r_[np.arange(0.,key_times[-1],.4),key_times],8))
        q=self.q0.copy();knots=[]
        for t in times:
            hands=np.tile(np.eye(4),(2,1,1));hands[:,:3,3]=position(t)
            for i in range(2):hands[i,:3,:3]=rotation[i](t).as_matrix()
            if t==0.:
                q=self.q0.copy();err={'position_error_m':0.,'rotation_error_rad':0.}
            else:
                q,err=self.solve(hands,q,posture_weight=.2*smoothstep(t/4.8))
            knots.append(dict(time=float(t),hands=hands.tolist(),q=q.tolist(),**err))
        return dict(schema_version=4,mode='whole_body',waist_yaw_locked=False,
                    torso_preview_s=1.4,rounded_transfer_corners=True,
                    trajectory='global C2 quintic Hermite, no per-knot stopping',knots=knots,
                    phase_times=dict(grasp=4.8,lift=8.,transfer=13.8,lower=18.6,release=21.2,withdraw=23.2),
                    pinch_each_m=pinch.tolist(),pinch_mean_m=float(pinch_mean),pinch_threshold_m=float(pinch_threshold),
                    grasp_offsets_m=offsets.tolist(),
                    grasp_hand_center=pick[:,:3,3].mean(axis=0).tolist(),
                    grasp_hand_rotation=pick[0,:3,:3].tolist(),
                    grasp_common_offset_m=common.tolist(),grasp_asymmetry_m=(offsets-common).tolist(),
                    grasp_reference='box side midpoints; offsets in tangential X/Z; fixed palm-base calibration [-.065, +/-.068, .045] m',
                    initial_arms_rad=INITIAL_ARMS,box=box.tolist(),container=container.tolist())
