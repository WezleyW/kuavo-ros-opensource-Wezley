"""Relabel the arm part of a recorded S400062 post-IK reference in torso coordinates.

The collector's shoulder alignment is a constant translation for each arm.
With identical torso commands it cancels in the difference of the two TCP
positions, and the two orientations are already in the same axes. Applying
these differences to recorded reference FK preserves the original solver's
tracking offset and redundant posture when the TCP command is unchanged.
The optimizer jointly fits position and orientation on the recorded command grid.
"""
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .geometry import JOINTS, TCPS, Kinematics
from .paths import WORKSPACE


URDF = WORKSPACE / "src/kuavo_assets/models/biped_s400062/urdf/biped_s400062.urdf"
TORSO = "waist_yaw_link"
ORIENTATION_WEIGHT = 0.18  # metres per radian for the least-squares objective
ARM_VMAX = np.tile([4., 4., 4., 4., 8., 8., 8.], 2)
WAIST_VMAX = np.array([.30, .45, .80, 2.0])
POSTURE_WEIGHT = 0.06  # metres per radian of deviation from the original IK
# For centimetre-scale shared-path corrections, a strong bias toward the
# recorded elbow posture can move one wrist much less than the other.
PATH_POSTURE_WEIGHT = 0.012


@lru_cache(maxsize=2)
def _chains(root=TORSO):
    by_child = {joint[2]: joint for joint in Kinematics(URDF).joints}
    chains = []
    for side, tcp in enumerate(TCPS):
        chain = []
        child = tcp
        while child != root:
            joint = by_child[child]
            chain.append(joint)
            child = joint[1]
        chain.reverse()
        expected = ([] if root == TORSO else JOINTS[:4]) + JOINTS[4+7*side:11+7*side]
        if [j[0] for j in chain if j[3] != "fixed"] != expected:
            raise ValueError(f"Unexpected S400062 arm chain for {tcp}")
        if any(j[3] not in ("fixed", "revolute") for j in chain):
            raise ValueError(f"Unsupported arm joint in {tcp}")
        chains.append(chain)
    return chains


def _fk(q, chain, jacobian=False):
    n = len(q)
    frame = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    axis_points, axes = [], []
    col = 0
    for _, _, _, kind, origin, axis in chain:
        frame = frame @ origin
        if kind == "fixed":
            continue
        if jacobian:
            axis_points.append(frame[:, :3, 3].copy())
            axes.append(frame[:, :3, :3] @ axis)
        rot = Rotation.from_rotvec(q[:, col, None] * axis).as_matrix()
        frame[:, :3, :3] = frame[:, :3, :3] @ rot
        col += 1
    if not jacobian:
        return frame
    axes = np.stack(axes, axis=1)
    levers = frame[:, None, :3, 3] - np.stack(axis_points, axis=1)
    J = np.concatenate((np.cross(axes, levers), ORIENTATION_WEIGHT * axes), axis=2)
    return frame, J.transpose(0, 2, 1)


def arm_fk(q_arm):
    """Paired controller TCP poses relative to the torso; input (N,14) radians."""
    q_arm = np.asarray(q_arm, dtype=float)
    if q_arm.ndim != 2 or q_arm.shape[1] != 14 or not len(q_arm) or not np.isfinite(q_arm).all():
        raise ValueError("Expected a nonempty array of 14 finite arm angles per sample")
    return np.stack([_fk(q_arm[:, s*7:(s+1)*7], chain)
                     for s, chain in enumerate(_chains())], axis=1)


def _task_error(goal, fk):
    dp = goal[:, :3, 3] - fk[:, :3, 3]
    rotation = goal[:, :3, :3] @ fk[:, :3, :3].transpose(0, 2, 1)
    return np.column_stack((dp, ORIENTATION_WEIGHT * Rotation.from_matrix(rotation).as_rotvec()))


def _solve_arm(seed, goal, lower, upper, chain, anchor_start, anchor_end, posture_weight):
    """Jointly select a continuous redundant IK branch across one active run."""
    n = len(seed)
    eye = sparse.eye(7*n, format="csc")
    grid = np.indices((7, 7))[:, None, :, :] + 7*np.arange(n)[None, :, None, None]
    row, col = grid
    # The block tridiagonal penalty acts on changes from the *original*
    # joint references. At an edit boundary the adjoining correction is zero.
    degree = np.full(n, 2.)
    degree[0] -= int(not anchor_start)
    degree[-1] -= int(not anchor_end)
    lap = sparse.diags(degree, format="csc")
    if n > 1:
        lap += sparse.diags([-np.ones(n-1)]*2, [-1, 1], shape=(n,n))
    continuity = 0.10**2 * sparse.kron(lap, sparse.eye(7), format="csc")
    penalty = continuity + posture_weight**2 * eye

    def objective(q, residual):
        offset = (q-seed).ravel()
        return np.sum(residual**2) + offset @ (penalty @ offset)

    original, J = _fk(seed, chain, jacobian=True)
    original_error = _task_error(goal, original)
    baseline = np.sum(original_error**2)
    # Start very stretched arms on the bent-elbow branch. The warm start
    # vanishes for zero task change and well-conditioned configurations.
    sigma_min = np.linalg.svd(J, compute_uv=False)[:, -1]
    flex = .18 * np.exp(-.5*(sigma_min/.025)**2)
    flex *= np.minimum(1., np.linalg.norm(original_error, axis=1)/.015)
    q = seed.copy()
    q[:, 3] = np.maximum(lower[:, 3], q[:, 3]-flex)
    damping = .01**2 * eye
    for _ in range(32):
        frames, J = _fk(q, chain, jacobian=True)
        error = _task_error(goal, frames)
        cost = objective(q, error)
        JT = J.transpose(0, 2, 1)
        blocks = sparse.coo_matrix(((JT @ J).ravel(), (row.ravel(), col.ravel())),
                                   shape=eye.shape).tocsc()
        H = blocks + penalty + damping
        g = (JT @ error[:, :, None]).ravel() - penalty @ (q-seed).ravel()
        free = np.ones(q.size, dtype=bool)
        for _ in range(8):
            step = np.zeros(q.size)
            if free.any():
                step[free] = spsolve(H[free][:, free], g[free]) if not free.all() else spsolve(H, g)
            blocked = (((q.ravel() <= lower.ravel()+1e-9) & (step < 0)) |
                       ((q.ravel() >= upper.ravel()-1e-9) & (step > 0)))
            if not np.any(blocked & free):
                break
            free &= ~blocked
        step = step.reshape(n, 7)
        gain = min(1., .15 / max(1e-15, np.abs(step).max()))
        for _ in range(9):
            trial = np.clip(q+gain*step, lower, upper)
            trial_cost = objective(trial, _task_error(goal, _fk(trial, chain)))
            if trial_cost <= cost:
                break
            gain *= .5
        if trial_cost > cost:
            break
        change = np.max(np.abs(trial-q))
        q = trial
        if change < 2e-6:
            break
    return q if objective(q, _task_error(goal, _fk(q, chain))) <= baseline else seed.copy()


def _paired_system(frames, goal, left_j=None, right_j=None):
    # In common torso axes, demand the palm-to-palm vector more strongly
    # than the position of the load. The two wrists have separate orientation
    # targets; differential angular errors receive additional weight.
    e = [_task_error(goal[:, i], frames[i]) for i in (0, 1)]
    linear = [v[:, :3] for v in e]
    angular = [v[:, 3:] for v in e]  # already scaled by ORIENTATION_WEIGHT
    residual = np.column_stack((.5*(linear[0]+linear[1]), 6.*(linear[1]-linear[0]),
                                10.*angular[0], 10.*angular[1], 8.*(angular[1]-angular[0])))
    if left_j is None:
        return residual
    left_v, right_v = left_j[:, :3], right_j[:, :3]
    left_w, right_w = left_j[:, 3:], right_j[:, 3:]
    jac = np.zeros((len(residual), 15, 14))
    jac[:, :3, :7], jac[:, :3, 7:] = .5*left_v, .5*right_v
    jac[:, 3:6, :7], jac[:, 3:6, 7:] = -6.*left_v, 6.*right_v
    jac[:, 6:9, :7], jac[:, 9:12, 7:] = 10.*left_w, 10.*right_w
    jac[:, 12:, :7], jac[:, 12:, 7:] = -8.*left_w, 8.*right_w
    return residual, jac


def _solve_paired_arms(seed, goal, lower, upper, posture_weight, bend_elbows):
    """Damped, bounded, bilateral IK seeded by each recorded reference frame."""
    chains = _chains()
    q = seed.copy()
    if bend_elbows:
        # A nearly straight elbow can converge alternately to a bent solution
        # and its fully extended stop on adjacent native packets. Warm-start
        # on the bent branch in proportion to the requested hand motion.
        excursion = np.linalg.norm(goal[:, :, :3, 3]-arm_fk(seed)[:, :, :3, 3], axis=2)
        elbows = [3, 10]
        bend_zone = np.clip((.8-np.abs(seed[:, elbows]))/.3, 0., 1.)
        bend_zone *= bend_zone*(3.-2.*bend_zone)
        bend = .4*np.minimum(1., excursion/.018)*np.exp(-.5*(seed[:, elbows]/.35)**2)*bend_zone
        q[:, elbows] = np.maximum(lower[:, elbows], q[:, elbows]-bend)
    eye = np.eye(14)
    weight = posture_weight**2
    # Per-frame line search prevents an unreachable point from scaling an
    # otherwise feasible time interval. The native spline enforces continuity,
    # velocity and acceleration after this Cartesian optimization.
    for _ in range(25):
        pairs = [_fk(q[:, 7*i:7*i+7], chain, jacobian=True) for i, chain in enumerate(chains)]
        frames, jacobians = zip(*pairs)
        error, J = _paired_system(frames, goal, *jacobians)
        offset = q-seed
        cost = (error**2).sum(axis=1) + weight*(offset**2).sum(axis=1)
        transposed = J.transpose(0, 2, 1)
        H = transposed @ J + (weight+.006**2)*eye
        g = (transposed @ error[..., None])[...,0] - weight*offset
        free = np.ones(q.shape, dtype=bool)
        for _ in range(15):
            Hfree = H * (free[:, :, None] & free[:, None, :]) + eye * (~free)[:, :, None]
            step = np.linalg.solve(Hfree, (g*free)[..., None])[..., 0]
            outward = ((q <= lower+1e-8) & (step < 0.)) | ((q >= upper-1e-8) & (step > 0.))
            if not (outward & free).any():
                break
            free &= ~outward
        scale = np.minimum(1., .12/np.maximum(1e-15, np.max(np.abs(step), axis=1)))
        accepted = np.zeros(len(q), dtype=bool)
        next_q = q.copy()
        for _ in range(9):
            left = np.flatnonzero(~accepted)
            if not len(left):
                break
            trial = np.clip(q[left]+scale[left,None]*step[left],lower[left],upper[left])
            poses = [_fk(trial[:, 7*i:7*i+7], chain) for i, chain in enumerate(chains)]
            r = _paired_system(poses,goal[left])
            pass_line = (r**2).sum(axis=1) + weight*((trial-seed[left])**2).sum(axis=1) <= cost[left]
            selected = left[pass_line]
            accepted[selected] = True
            next_q[selected] = trial[pass_line]
            scale[left[~pass_line]] *= .5
        change = np.max(np.abs(next_q-q))
        q = next_q
        if change < 2e-5:
            break
    return q


def solve_arm_corrections(q_arm, delta_position, delta_rotation, lower, upper, *,
                          posture_weight=POSTURE_WEIGHT, coupled=False, bend_elbows=True):
    """Return (new_q, residual statistics) for the original IK sample grid.

    q_arm is (N,14) in recorded L1..7,R1..7 order. Cartesian increments are
    (N,2,3) in torso axes, metres and rotation vectors respectively. Supply
    Log(R_repaired @ R_original.T) for rotation. Runtime bounds in radians
    can be shared (14,) or sample-specific (N,14).
    """
    q_arm = np.asarray(q_arm, dtype=float)
    original = arm_fk(q_arm)
    dp, dr = (np.asarray(x, dtype=float) for x in (delta_position, delta_rotation))
    if any(x.shape != (len(q_arm), 2, 3) or not np.isfinite(x).all() for x in (dp, dr)):
        raise ValueError("Expected finite bilateral translation and rotation increments")
    lower, upper = (np.broadcast_to(np.asarray(x, dtype=float), q_arm.shape) for x in (lower, upper))
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower >= upper):
        raise ValueError("Invalid recorded arm position limits")
    if np.any((q_arm < lower-1e-7) | (q_arm > upper+1e-7)):
        raise ValueError("Recorded arm reference outside runtime position bounds")
    goal = original.copy()
    goal[:, :, :3, 3] += dp
    rots = Rotation.from_rotvec(dr.reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)
    goal[:, :, :3, :3] = rots @ original[:, :, :3, :3]
    q = q_arm.copy()
    active = np.any((dp != 0.) | (dr != 0.), axis=2)
    residuals = []
    if coupled:
        selected = np.flatnonzero(active.any(axis=1))
        if len(selected):
            q[selected] = _solve_paired_arms(q_arm[selected],goal[selected],
                                              lower[selected],upper[selected],posture_weight,bend_elbows)
            final = arm_fk(q[selected])
            residuals.extend(_task_error(goal[selected, i], final[:, i]) for i in (0, 1))
    else:
        for side, chain in enumerate(_chains()):
            selected = active[:, side]
            if not selected.any():
                continue
            arm = slice(side*7, (side+1)*7)
            indices = np.flatnonzero(selected)
            for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1):
                sl = slice(run[0], run[-1]+1)
                corrected = _solve_arm(q_arm[sl, arm], goal[sl, side], lower[sl, arm],
                                       upper[sl, arm], chain, sl.start > 0, sl.stop < len(q), posture_weight)
                q[sl, arm] = corrected
                residuals.append(_task_error(goal[sl, side], _fk(corrected, chain)))
    if not np.isfinite(q).all() or np.any((q < lower-1e-7) | (q > upper+1e-7)):
        raise ValueError("Non-finite or out-of-bounds corrected joint reference")
    residual = np.concatenate(residuals) if residuals else np.zeros((1, 6))
    mm = np.linalg.norm(residual[:, :3], axis=1)*1000.
    deg = np.rad2deg(np.linalg.norm(residual[:, 3:], axis=1)/ORIENTATION_WEIGHT)
    return q, dict(
        active_hand_samples=int(active.sum()),
        original_fk_position_p95_mm=float(np.percentile(np.linalg.norm(dp[active], axis=1), 95)*1000.) if active.any() else 0.,
        original_fk_rotation_p95_deg=float(np.rad2deg(np.percentile(np.linalg.norm(dr[active], axis=1), 95))) if active.any() else 0.,
        fk_position_p95_mm=float(np.percentile(mm, 95)), fk_position_max_mm=float(mm.max()),
        fk_rotation_p95_deg=float(np.percentile(deg, 95)), fk_rotation_max_deg=float(deg.max()),
        max_joint_delta_rad=float(np.abs(q-q_arm).max()),
    )
