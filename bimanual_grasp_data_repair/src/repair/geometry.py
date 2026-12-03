"""URDF forward kinematics and SE(3) operations, with explicit radians/metres."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = ['knee_joint', 'leg_joint', 'waist_pitch_joint', 'waist_yaw_joint'] + [
    'zarm_%s%d_joint' % (side, j) for side in 'lr' for j in range(1, 8)] + [
    'zhead_1_joint', 'zhead_2_joint']
TCPS = ['zarm_l7_end_effector', 'zarm_r7_end_effector']


def inverse(t):
    out = np.zeros_like(t)
    out[..., :3, :3] = np.swapaxes(t[..., :3, :3], -1, -2)
    out[..., :3, 3] = -np.einsum('...ij,...j->...i', out[..., :3, :3], t[..., :3, 3])
    out[..., 3, 3] = 1.
    return out


def pose_error(reference, poses):
    dp = np.linalg.norm(poses[..., :3, 3] - reference[..., :3, 3], axis=-1)
    delta = np.swapaxes(reference[..., :3, :3], -1, -2) @ poses[..., :3, :3]
    dr = np.linalg.norm(Rotation.from_matrix(delta.reshape(-1, 3, 3)).as_rotvec(), axis=-1)
    return dp, dr.reshape(np.shape(dp))


def mean_pose(poses, weights=None, robust=False, position_scale=.01,
              rotation_scale=np.deg2rad(3.), huber_delta=1.5):
    weights = np.ones(len(poses)) if weights is None else np.array(weights, float)
    w = weights.copy()
    estimate = np.eye(4)
    for _ in range(40 if robust else 1):
        estimate[:3, 3] = np.average(poses[:, :3, 3], axis=0, weights=w)
        estimate[:3, :3] = Rotation.from_matrix(poses[:, :3, :3]).mean(w).as_matrix()
        dp, dr = pose_error(estimate, poses)
        residual = np.sqrt((dp / position_scale)**2 + (dr / rotation_scale)**2)
        updated = weights * np.minimum(1., huber_delta / np.maximum(residual, 1e-12))
        if np.max(np.abs(updated - w)) < 1e-6:
            break
        w = updated
    return estimate, w


class Kinematics:
    """Full URDF graph; missing (e.g. wheel/hand) joint values are neutral.

    Outputs are expressed in the URDF base_link frame. A common base transform
    cancels in T_left^-1 T_right. The active absolute-IK TCP offsets are zero.
    """
    def __init__(self, urdf):
        xml = ET.parse(urdf).getroot()
        pending = list(xml.findall('joint'))
        children = {j.find('child').get('link') for j in pending}
        self.roots = {l.get('name') for l in xml.findall('link')} - children
        known = set(self.roots)
        self.joints = []
        while pending:
            ready = [j for j in pending if j.find('parent').get('link') in known]
            if not ready:
                raise ValueError('Disconnected/cyclic URDF')
            for j in ready:
                name, kind = j.get('name'), j.get('type')
                parent, child = j.find('parent').get('link'), j.find('child').get('link')
                o, a = j.find('origin'), j.find('axis')
                transform = np.eye(4)
                if o is not None:
                    transform[:3, 3] = np.fromstring(o.get('xyz', '0 0 0'), sep=' ')
                    transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(
                        o.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                axis = np.fromstring(a.get('xyz', '1 0 0') if a is not None else '1 0 0', sep=' ')
                if kind in ('revolute', 'continuous', 'prismatic'):
                    axis = axis / np.linalg.norm(axis)
                self.joints.append((name, parent, child, kind, transform, axis))
                known.add(child)
                pending.remove(j)

    def frames(self, q, names):
        q = np.atleast_2d(q)
        indices = {name: i for i, name in enumerate(names)}
        frames = {r: np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy() for r in self.roots}
        for name, parent, child, kind, origin, axis in self.joints:
            motion = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
            angle = q[:, indices[name]] if name in indices else np.zeros(len(q))
            if kind in ('revolute', 'continuous'):
                motion[:, :3, :3] = Rotation.from_rotvec(angle[:, None] * axis).as_matrix()
            elif kind == 'prismatic':
                motion[:, :3, 3] = angle[:, None] * axis
            frames[child] = frames[parent] @ origin @ motion
        return frames
