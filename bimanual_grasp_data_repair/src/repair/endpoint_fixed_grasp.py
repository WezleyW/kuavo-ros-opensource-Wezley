"""Carry a fixed bilateral grasp between two observed base-frame wrist midpoints."""
import numpy as np
from scipy.spatial.transform import Rotation

from .midpoint_path import smootherstep
from .observed_commands import MAX_ALIGNMENT_GAP

JOIN_S = 1.0


def carry_with_joins(t, labels, available, run):
    """Only use contiguous, valid grasp/release samples next to this carry."""
    left, right = int(run[0]), int(run[-1])
    for direction, start, label in ((-1, left, 'grasp'), (1, right, 'release')):
        i = start
        while 0 <= i + direction < len(t):
            k = i + direction
            if (not available[k] or labels[k] != label or abs(t[k] - t[i]) > MAX_ALIGNMENT_GAP
                    or abs(t[k] - t[start]) > JOIN_S):
                break
            i = k
        if direction < 0:
            left = i
        else:
            right = i
    return np.arange(left, right + 1)


def _half_rotation(rotation, anchor):
    # Choose the same quaternion lift on both sides of an opposed-palm grasp.
    q = rotation.as_quat().copy()
    q *= np.where(q @ anchor < 0., -1., 1.)[..., None]
    q[..., 3] += 1.
    return Rotation.from_quat(q)


def landing_windows(tcp_time, segments):
    """IK bias-lock intervals in seconds from the first supplied TCP sample."""
    return [np.asarray([s['landing_approach_s'], s['landing_lock_s'], s['end_s'], s['join_interval_s'][1]]) - tcp_time[0]
            for s in segments if s.get('landing_lock_s') is not None
            and s['join_interval_s'][1] >= tcp_time[0] and s['start_s'] <= tcp_time[-1]]


def endpoint_fixed_grasp_run(t, labels, core, positions, rotations, torso, midpoints,
                       endpoint_wrists, measured_prior, command_prior):
    """Rigid TCP targets on the entire observed carry, with independent C2 edge joins.

    core indexes the contiguous carry in the larger t window. A labelled
    landing holds the release XY and wrist orientations through its last frame.
    """
    a, b = core[[0, -1]]
    duration = t[b] - t[a]
    u = smootherstep((t - t[a]) / duration)
    start, finish = midpoints[[a, b]]
    centre = start + u[:, None] * (finish - start)
    phases = labels[core]
    phase_starts = np.r_[0, np.flatnonzero(phases[1:] != phases[:-1]) + 1]
    phase_order = phases[phase_starts].tolist()
    lock_time = None
    approach_time = None
    transport_z = None
    turn_progress = u
    if phase_order[-1] == 'lower':
        first_lower = core[phase_starts[-1]]
        lock_time = t[max(a, first_lower - 1)]
        transfer = core[phases == 'transfer']
        approach_time = t[transfer[0]] if len(transfer) else t[a]
        xy_start = t[a]
        if phase_order == ['lift', 'transfer', 'lower']:
            xy_start += .45 * (t[transfer[0]] - t[a])
        if lock_time > t[a]:
            turn_progress = smootherstep((t-t[a]) / (lock_time-t[a]))
            xy_progress = smootherstep((t-xy_start) / (lock_time-xy_start))
        else:
            # A fragment beginning in lower has already reached the landing XY/rotation.
            xy_progress = turn_progress = np.ones_like(t)
        centre[:, :2] = start[:2] + xy_progress[:, None] * (finish-start)[:2]

        if len(transfer) and t[first_lower] < t[b]:
            # The median measures the observed carrying level without fitting isolated FK spikes.
            transport_z = max(float(np.median(midpoints[transfer, 2])), float(start[2]), float(finish[2]))
            rise_end = t[transfer[0]] if transfer[0] > a else t[first_lower]
            rise = smootherstep((t-t[a]) / (rise_end-t[a]))
            descent = smootherstep((t-t[first_lower]) / (t[b]-t[first_lower]))
            centre[:, 2] = start[2] + (transport_z-start[2])*rise + (finish[2]-transport_z)*descent

    axes = Rotation.identity(len(t)) if torso is None else Rotation.from_matrix(torso[:, :3, :3])
    origin = np.zeros_like(centre) if torso is None else torso[:, :3, 3]
    left, right = [axes[[a, b]] * Rotation.from_matrix(endpoint_wrists[:, h, :3, :3]) for h in (0, 1)]
    measured_rel = Rotation.from_matrix(measured_prior[:3, :3])
    anchor = measured_rel.as_quat()
    if anchor[3] < 0.:
        anchor *= -1.
    endpoint_mean = left * _half_rotation(left.inv() * right, anchor)
    endpoint_turn = (endpoint_mean[0].inv() * endpoint_mean[1]).as_rotvec()
    mean = endpoint_mean[0] * Rotation.from_rotvec(turn_progress[:, None] * endpoint_turn)

    def grasp_geometry(prior):
        half = _half_rotation(Rotation.from_matrix(prior[:3, :3]), anchor)
        left = mean * half.inv()
        lever = left.apply(prior[:3, 3] / 2.)
        return (left, mean * half), np.stack((-lever, lever), axis=1)

    measured_rot, measured_offset = grasp_geometry(measured_prior)
    command_rot, command_offset = grasp_geometry(command_prior)
    # Use available flanks to change grasp shape before lift and after landing.
    # For interrupted observations, never extend across unknown samples.
    left_end = t[a] if a >= 2 else t[a] + min(JOIN_S, .25 * duration)
    right_start = t[b] if b + 2 < len(t) else t[b] - min(JOIN_S, .25 * duration)
    if lock_time is not None:
        left_end = min(left_end, lock_time)
        # Never blend the varying original commands back in during the descent.
        right_start = t[b]
    blend = np.ones_like(t)
    if left_end > t[0]:
        blend *= smootherstep((t - t[0]) / (left_end - t[0]))
    if right_start < t[-1]:
        blend *= smootherstep((t[-1] - t) / (t[-1] - right_start))
    dp, dr = np.empty_like(positions), np.empty_like(positions)
    for h in (0, 1):
        target = axes.inv().apply(centre + command_offset[:, h] - origin)
        dp[:, h] = blend[:, None] * (target - positions[:, h])
        correction = axes.inv() * command_rot[h] * Rotation.from_matrix(rotations[:, h]).inv()
        dr[:, h] = blend[:, None] * correction.as_rotvec()
    reference = dict(path_reference_xyz_m=centre[core], path_measured_xyz_m=midpoints[core],
                     path_tracking_weight=blend[core], grasp_reference_offset_xyz_m=measured_offset[core],
                     grasp_reference_quaternion_xyzw=np.stack([r[core].as_quat() for r in measured_rot], axis=1),
                     grasp_common_quaternion_xyzw=mean[core].as_quat(),
                     grasp_command_width_m=np.full(len(core), np.linalg.norm(command_prior[:3, 3])))
    details = dict(start_s=float(t[a]), end_s=float(t[b]), join_interval_s=[float(t[0]), float(t[-1])],
                   fixed_interval_s=[float(left_end), float(right_start)],
                   frames=len(core), core_frames=int(np.sum(blend[core] == 1.)),
                   phase_sequence=phase_order, landing_lock_s=None if lock_time is None else float(lock_time),
                   landing_approach_s=None if approach_time is None else float(approach_time),
                   transport_height_m=transport_z)
    return dp, dr, reference, details
