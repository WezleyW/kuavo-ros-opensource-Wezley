"""Smooth a demonstrated carry while preserving its wrist-local contact preload."""
import numpy as np
from scipy.spatial.transform import Rotation

from .joint_ik import ARM_VMAX, WAIST_VMAX, ORIENTATION_WEIGHT, TORSO, _chains, _fk, _task_error
from .midpoint_path import smootherstep
from .observed_commands import torso_poses
from .grasp_ik import _low_band_spline, smooth_native_path


PRELOAD_FILTER_S = .16
ENGAGE_S = .90
UNLOAD_S = 1.00
MAX_WRIST_SHIFT_M = .045
MAX_WRIST_TURN_RAD = .14


def limited_vectors(vectors, limit):
    """Smooth radial cap in the same units as the input vectors."""
    ratio = np.linalg.norm(vectors, axis=-1, keepdims=True) / limit
    return vectors * (np.tanh(ratio) / np.maximum(ratio, 1e-15))


def contact_preserving_targets(t, positions, rotations, wrists, geometry, torso, span, anchor_end):
    """Carry each wrist's demonstrated command offset along the smooth FK target."""
    if torso is None:
        axes = Rotation.identity(len(t))
        origin = np.zeros((len(t), 3))
    else:
        axes = Rotation.from_matrix(torso[:, :3, :3])
        origin = torso[:, :3, 3]
    centre = geometry['path_reference_xyz_m']
    offsets = geometry['grasp_reference_offset_xyz_m']
    desired_rot = geometry['grasp_reference_quaternion_xyzw']
    enter = max(t[0], anchor_end)
    weight = smootherstep((t - enter) / ENGAGE_S) * smootherstep((t[-1] - t) / UNLOAD_S)
    # During final alignment preserve the demonstrated approach to the support.
    # The endpoint curve remains the ideal path; its authority decreases as the
    # end of the labelled transfer approaches, before contact with the receptacle.
    lower = span.get('landing_lock_s')
    transfer = span.get('landing_approach_s')
    if lower is not None and transfer is not None and lower > transfer:
        start = transfer + .50 * (lower - transfer)
        weight *= 1. - .92 * smootherstep((t - start) / (lower - start))
    dp = np.zeros_like(positions)
    dr = np.zeros_like(positions)
    for hand in (0, 1):
        observed = Rotation.from_matrix(wrists[:, hand, :3, :3])
        command = Rotation.from_matrix(rotations[:, hand])
        wrist_pos = wrists[:, hand, :3, 3]
        goal_pos = axes.inv().apply(centre + offsets[:, hand] - origin)
        goal_rot = axes.inv() * Rotation.from_quat(desired_rot[:, hand])

        local_gap = observed.inv().apply(positions[:, hand] - wrist_pos)
        smooth_gap = _low_band_spline(t, local_gap, PRELOAD_FILTER_S)(t)
        quats = (observed.inv() * command).as_quat()
        # Lift to one continuous quaternion branch before temporal averaging.
        signs = np.where(np.sum(quats[1:] * quats[:-1], axis=1) < 0., -1., 1.)
        quats *= np.r_[1., np.cumprod(signs)][:, None]
        smooth_bias = Rotation.from_quat(_low_band_spline(t, quats, PRELOAD_FILTER_S)(t))

        translation = goal_pos + goal_rot.apply(smooth_gap) - positions[:, hand]
        rotation = (goal_rot * smooth_bias * command.inv()).as_rotvec()
        dp[:, hand] = weight[:, None] * limited_vectors(translation, MAX_WRIST_SHIFT_M)
        dr[:, hand] = weight[:, None] * limited_vectors(rotation, MAX_WRIST_TURN_RAD)

    # Preserve the demonstrated inward command on the observed bilateral
    # contact axis. Filter the aperture on its native clock to suppress jitter.
    axis = wrists[:, 1, :3, 3] - wrists[:, 0, :3, 3]
    width = np.linalg.norm(axis, axis=1, keepdims=True)
    if np.any(width < 1e-6):
        raise ValueError('No bilateral contact axis in measured FK')
    axis = axis / width
    aperture = np.sum((positions[:, 1] - positions[:, 0]) * axis, axis=1)
    normal_change = np.sum((dp[:, 1] - dp[:, 0]) * axis, axis=1)
    slow_aperture = _low_band_spline(t, aperture, PRELOAD_FILTER_S)(t)
    filtered_change = weight * .006 * np.tanh((slow_aperture - aperture) / .006)
    residual = .5 * (filtered_change - normal_change)[:, None] * axis
    dp[:, 0] -= residual
    dp[:, 1] += residual
    geometry['path_tracking_weight'] = weight
    updated = positions + dp
    geometry['grasp_command_width_m'] = np.linalg.norm(updated[:, 1] - updated[:, 0], axis=1)
    details = span.copy()
    details.pop('fixed_interval_s', None)
    details.update(join_interval_s=[float(t[0]), float(t[-1])], core_frames=int(np.count_nonzero(weight)),
                   protected_until_s=float(enter), command_aperture='time_varying_wrist_local_preload')
    return dp, dr, details


def fit_contact_joints(t, q, dp, dr, lower, upper, dynamics=None, *, metrics=None):
    """Fit both wrists on a 50 Hz IK mesh, then spline q/dq/ddq on the source clock.

    With four extra waist references the solve is coupled in the base frame.
    Arm-only arrays use the recorded torso frame. Applying Cartesian changes
    to native command FK preserves the original IK's wrist tracking offset.
    """
    n_lower = q.shape[1] - 14
    if n_lower not in (0, 4) or len(t) < 10 or np.any(np.diff(t) <= 0.) or np.max(np.diff(t)) > .1:
        raise ValueError('Invalid contact IK interval')
    knots = np.unique(np.r_[0, np.searchsorted(t, np.arange(t[0], t[-1], .02)), len(t) - 1])
    seed = q[knots]
    axes = torso_poses(seed[:, :4])[:, :3, :3] if n_lower else np.broadcast_to(np.eye(3), (len(seed), 3, 3))
    joints = np.arange(q.shape[1])
    columns = [np.r_[joints[:n_lower], joints[n_lower + 7*h:n_lower + 7*(h+1)]] for h in (0, 1)]
    chains = _chains('base_link' if n_lower else TORSO)
    goals = []
    for hand, cols in enumerate(columns):
        pose = _fk(seed[:, cols], chains[hand])
        pose[:, :3, 3] += (axes @ dp[knots, hand, :, None])[..., 0]
        rotation = (axes @ dr[knots, hand, :, None])[..., 0]
        pose[:, :3, :3] = Rotation.from_rotvec(rotation).as_matrix() @ pose[:, :3, :3]
        goals.append(pose)

    # Both wrists share the waist columns. Prefer a small waist change over
    # transferring all motion to the torso when both solutions are feasible.
    penalty = np.r_[np.full(n_lower, .075), np.full(14, .025)]**2
    damping = np.diag(penalty + .015**2)
    solved = seed.copy()
    for _ in range(16):
        jacobian = np.zeros((len(seed), 12, q.shape[1]))
        error = np.empty((len(seed), 12))
        for hand, cols in enumerate(columns):
            pose, wrist_jacobian = _fk(solved[:, cols], chains[hand], jacobian=True)
            rows = slice(6*hand, 6*hand + 6)
            jacobian[:, rows, cols] = wrist_jacobian
            error[:, rows] = _task_error(goals[hand], pose)
        transpose = jacobian.transpose(0, 2, 1)
        rhs = (transpose @ error[:, :, None])[..., 0] - penalty * (solved - seed)
        step = np.linalg.solve(transpose @ jacobian + damping, rhs[..., None])[..., 0]
        proposed = np.clip(solved + np.clip(step, -.10, .10), lower[knots], upper[knots])
        change = np.max(abs(proposed - solved))
        solved = proposed
        if change < 1e-5:
            break

    dense = np.column_stack([np.interp(t, t[knots], col) for col in solved.T])
    correction = smooth_native_path(t, q, dense, lower, upper, dynamics, np.r_[WAIST_VMAX[:n_lower], ARM_VMAX],
                                    sigma_s=.34)
    costs = []
    for name, commands in [('original', seed), ('repaired', seed + correction[0][knots])]:
        residuals = np.stack([_task_error(goals[h], _fk(commands[:, cols], chains[h]))
                              for h, cols in enumerate(columns)], axis=1)
        rms = np.sqrt(np.mean(np.sum(residuals.reshape(-1, 2, 3)**2, axis=2), axis=0))
        costs.append(np.linalg.norm(rms))
        if metrics is not None:
            metrics[name + '_to_requested_fk_delta'] = dict(
                position_rms_mm=float(1000 * rms[0]),
                orientation_rms_deg=float(np.degrees(rms[1] / ORIENTATION_WEIGHT)))
    if not np.isfinite(costs).all() or costs[1] > costs[0] + 1e-8:
        raise ValueError('Coupled FK tracking worsened after joint smoothing')
    return correction
