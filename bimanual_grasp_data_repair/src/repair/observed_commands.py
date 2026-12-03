"""S400062 joint limits, time alignment and measured TCP kinematics for episode repair."""
from functools import lru_cache
import xml.etree.ElementTree as ET

import numpy as np

from .geometry import JOINTS, Kinematics, inverse
from .joint_ik import URDF, TORSO, arm_fk


MAX_ALIGNMENT_GAP = .10


@lru_cache(maxsize=1)
def model():
    return Kinematics(URDF)


def torso_poses(lower_q):
    """Base-frame torso transforms, batched to bound memory at the native IK rate."""
    return np.concatenate([model().frames(q, JOINTS[:4])[TORSO]
                           for q in np.array_split(lower_q, 1 + len(lower_q)//512)])


def quest_alignment(shoulders):
    """Translate each mapper shoulder origin into the robot torso, as in the native IK node."""
    frames = model().frames(np.zeros((1, 18)), JOINTS[:18])
    base = inverse(frames[TORSO][0])
    xyz = np.array([(base @ frames[name][0])[:3, 3] for name in ('zarm_l1_link', 'zarm_r1_link')])
    x, y, z = shoulders
    return xyz - [[x,y,z], [x,-y,z]]


def model_limits(*, include_waist=False):
    joints = {j.attrib['name']: j for j in ET.parse(URDF).getroot().findall('joint')}
    names = JOINTS[:18] if include_waist else JOINTS[4:18]
    return tuple(np.array([float(joints[name].find('limit').attrib[k]) for name in names])
                 for k in ('lower','upper'))


def checked_time(t):
    t = np.asarray(t, dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Expected at least two finite, strictly increasing timestamps on one episode clock')
    return t


def interpolate(t, data, ticks):
    """Interpolate joint positions only inside valid brackets on the same clock."""
    t = checked_time(t)
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or len(data) != len(t):
        raise ValueError('Expected a 2-D joint array on the specified clock')
    hi = np.clip(np.searchsorted(t, ticks), 0, len(t)-1)
    lo = np.maximum(0, hi-1)
    exact = t[hi] == ticks
    lo[exact] = hi[exact]
    width = t[hi] - t[lo]
    f = np.divide(ticks-t[lo], width, out=np.zeros_like(ticks), where=width>0)
    values = data[lo] + np.clip(f,0,1)[:,None]*(data[hi]-data[lo])
    valid = (ticks>=t[0]) & (ticks<=t[-1]) & (width<=MAX_ALIGNMENT_GAP) & np.isfinite(values).all(axis=1)
    return np.where(valid[:,None], values, 0.), valid


def pose_arrays(measured, *, return_torso=False):
    if measured.shape[1] not in (14, 18):
        raise ValueError('Expected 14 arm angles or 4 lower-body + 14 arm angles')
    poses = arm_fk(measured[:, -14:])
    midpoint = poses[:, :, :3, 3].mean(axis=1)
    lower = None
    if measured.shape[1] == 18:
        lower = model().frames(measured[:, :4], JOINTS[:4])[TORSO]
        midpoint = (lower[:, :3,:3] @ midpoint[...,None])[:,:,0] + lower[:,:3,3]
    relative = inverse(poses[:, 0]) @ poses[:, 1]
    return (relative, midpoint, lower) if return_torso else (relative, midpoint)
