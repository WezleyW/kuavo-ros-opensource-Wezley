"""Repair the bilateral target in one episode using an empirical grasp transform.

All commanded poses must be pre-IK TCP targets in the same torso coordinate
system. Position is in metres, quaternion order is xyzw. The returned rotation
increments are left-multiplied (torso axes) and translations use the same axes.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .endpoint_fixed_grasp import endpoint_fixed_grasp_run, carry_with_joins
from .endpoint_preserve_pinch import contact_preserving_targets
from .episode_prior import estimate_episode_prior
from .geometry import mean_pose
from .joint_ik import TORSO, arm_fk
from .midpoint_path import fit_measured_path
from .observed_commands import MAX_ALIGNMENT_GAP, checked_time, interpolate, pose_arrays
from .paths import COMMAND_PROFILES, DEFAULT_PROFILE, GRASP_PROFILES
from .fitted_path_grasp import GRASP_EDGE_S, fitted_path_grasp_run
from .observed_stages import TRANSPORT_STAGES
from .observed_vision import VISUAL_VETO, visual_labels


EDGE_RAMP_S = 0.4


def _runs(mask, t):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    cuts = (np.diff(indices) > 1) | (np.diff(t[indices]) > MAX_ALIGNMENT_GAP)
    return np.split(indices, np.flatnonzero(cuts) + 1)


def _orientation_mean(matrices):
    poses = np.tile(np.eye(4), (len(matrices), 1, 1))
    poses[:, :3, :3] = matrices
    return mean_pose(poses, robust=True)[0][:3, :3]


def _command_reference(reference, anchor_runs, measured, positions, rotations):
    # One vote per selected plateau. A long steady plateau should not define
    # the entire preload or posture offset if multiple anchors were pooled.
    bias_xyz, bias_width, bias_rotation = [], [], []
    for ids in anchor_runs:
        # A median across samples estimates translation and width within each
        # anchor. Rotation uses a robust orientation mean on that same anchor.
        left = Rotation.from_matrix(rotations[ids, 0])
        right = Rotation.from_matrix(rotations[ids, 1])
        command_vec = positions[ids, 1] - positions[ids, 0]
        command_local = left.inv().apply(command_vec)
        observed = measured[ids, :3, 3]
        bias_xyz.append(np.median(command_local - observed, axis=0))
        bias_width.append(np.median(np.linalg.norm(command_vec, axis=1) - np.linalg.norm(observed, axis=1)))
        measured_rot = Rotation.from_matrix(measured[ids, :3, :3])
        bias_rotation.append(_orientation_mean((measured_rot.inv() * left.inv() * right).as_matrix()))

    position_offset = np.mean(bias_xyz, axis=0)
    width_offset = float(np.mean(bias_width))
    rotation_offset = Rotation.from_matrix(np.stack(bias_rotation)).mean().as_matrix()
    desired_width = np.linalg.norm(reference[:3, 3]) + width_offset
    direction = reference[:3, 3] + position_offset
    if desired_width <= 1e-6 or np.linalg.norm(direction) <= 1e-6:
        return None, dict(status='unidentifiable_command_width_or_direction')
    target = np.eye(4)
    target[:3, :3] = reference[:3, :3] @ rotation_offset
    target[:3, 3] = desired_width * direction / np.linalg.norm(direction)
    return target, dict(signed_command_minus_measured_width_m=width_offset,
                        command_minus_measured_local_xyz_m=position_offset.tolist(),
                        measured_to_command_relative_rotation=rotation_offset.tolist())


def _quat_sqrt(q):
    # q was signed relative to the reference hemisphere. Sources close to a
    # 180-degree relative hand pose then stay on a continuous grasp branch.
    root = q.copy()
    root[..., 3] += 1.
    return Rotation.from_quat(root)


def _repair_run(t, p, rotation, target):
    ramp = min(EDGE_RAMP_S, .25 * (t[-1] - t[0]))
    span = dict(start_s=float(t[0]), end_s=float(t[-1]), ramp_s=float(ramp))
    edge_distance = np.minimum(t - t[0], t[-1] - t)
    x = np.clip(edge_distance / ramp, 0., 1.)
    blend = x**3 * (10. - 15.*x + 6.*x*x)

    left = Rotation.from_matrix(rotation[:, 0])
    right = Rotation.from_matrix(rotation[:, 1])
    relative = left.inv() * right
    desired = Rotation.from_matrix(target[:3, :3])
    target_q = desired.as_quat()
    if target_q[3] < 0.:
        target_q = -target_q
    q = relative.as_quat()
    alignment = q @ target_q
    q[(alignment < 0.) | ((alignment == 0.) & (q[:, 3] < 0.))] *= -1
    current_half = _quat_sqrt(q)
    desired_half = _quat_sqrt(target_q)
    # Midway orientation common to the two hands; when both hands rotate
    # together, it follows them. Keep it while substituting the new hand pair.
    common = left * current_half
    goal_left, goal_right = common * desired_half.inv(), common * desired_half
    rotations = np.stack(((goal_left * left.inv()).as_rotvec(),
                          (goal_right * right.inv()).as_rotvec()), axis=1)
    dr = rotations * blend[:, None, None]
    new_left = Rotation.from_rotvec(dr[:, 0]) * left
    new_right = Rotation.from_rotvec(dr[:, 1]) * right

    raw = p[:, 1] - p[:, 0]
    goal = new_left.apply(np.broadcast_to(target[:3, 3], raw.shape))
    change = (goal - raw) * .5
    change *= blend[:, None]
    dp = np.stack((-change, change), axis=1)
    core = blend >= 1. - 1e-12
    def residual(local_vector, rel_rotation):
        distance = np.linalg.norm(local_vector[core] - target[:3, 3], axis=1)
        angle = (desired.inv() * rel_rotation[core]).magnitude()
        return dict(position_mm=float(1000. * np.sqrt(np.mean(distance**2))),
                    rotation_deg=float(np.rad2deg(np.sqrt(np.mean(angle**2)))))
    span.update(core_frames=int(core.sum()), frames=len(t),
                max_per_hand_edit_mm=float(1000. * np.linalg.norm(change, axis=1).max()),
                max_per_hand_edit_deg=float(np.rad2deg(np.linalg.norm(dr, axis=2).max())))
    if core.any():
        span['before_command_rms_to_target'] = residual(left.inv().apply(raw), relative)
        span['after_command_rms_to_target'] = residual(
            new_left.inv().apply(raw + 2. * change), new_left.inv() * new_right)
    return dp, dr, span


def trajectory_fit_candidates(dp, dr, *, uniform=False, full_only=False):
    if full_only:
        yield 1., 1., dp, dr
        return
    gains = (1., .8, .6, .4, .2) if uniform else (1., .65, .35)
    for gain in gains:
        yield gain, gain if uniform else None, gain*dp, gain*dr


def propose_episode(time_s, positions, quaternions, measured_time, measured_q, action_time, action_q,
                    stage_labels, visual_intervals, available, *, require_visual=False, original_outcome=None,
                    command_profile=DEFAULT_PROFILE, reference_output=None):
    """Obtain one reference from measured FK and apply it across valid carry time.

    stage_labels is an aligned vector of strings; lift/transfer/lower and the
    external equivalent carry share one edit span. No kinematic stability test
    on a frame is required to repair it. Invalid data, lost samples and explicit
    visual vetoes still break edit support.
    """
    t = checked_time(time_s)
    if command_profile not in COMMAND_PROFILES:
        raise ValueError(f'Unknown command repair profile: {command_profile}')
    p = np.asarray(positions, dtype=float)
    quat = np.array(quaternions, dtype=float, copy=True)
    if p.shape != (len(t), 2, 3) or quat.shape != (len(t), 2, 4):
        raise ValueError('Episode-pose repair needs recorded bilateral XYZ and XYZW targets')
    available = np.asarray(available)
    stages = np.asarray(stage_labels)
    if available.shape != t.shape or available.dtype != bool or stages.shape != t.shape:
        raise ValueError('Expected an availability mask and a stage name per TCP timestamp')
    if stages.dtype.kind not in ('U', 'S', 'O') or not all(isinstance(s, str) for s in stages):
        raise ValueError('Provide stage strings for the full episode')
    carry = np.isin(stages, TRANSPORT_STAGES)
    measured, ok_measured = interpolate(measured_time, measured_q, t)
    actions, ok_action = interpolate(action_time, action_q, t)
    if actions.shape[1] != 14:
        raise ValueError('Expected 14 post-IK arm angles')
    measured_relative, midpoint, base_from_torso = pose_arrays(measured, return_torso=True)
    norm = np.linalg.norm(quat, axis=2)
    good_quat = np.isfinite(norm).all(axis=1) & np.all(np.abs(norm - 1.) < .02, axis=1)
    quat[~good_quat] = [0., 0., 0., 1.]
    rotations = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
    visual = visual_labels(t, visual_intervals)
    votes = np.where(np.isin(visual, list(VISUAL_VETO)), -1, (visual == 'bilateral_stable').astype(int))
    stream_valid = available & ok_measured & ok_action & good_quat & np.isfinite(p).all(axis=(1, 2))
    if require_visual:
        stream_valid &= votes == 1
    valid = carry & stream_valid
    reference, selected, prior_audit = estimate_episode_prior(t, measured_relative, valid, votes, midpoint=midpoint,
                                                              stages=stages, outcome=original_outcome,
                                                              prefer_lift=command_profile == 'endpoint_preserve_pinch')
    valid &= votes >= 0
    dp, dr = np.zeros_like(p), np.zeros_like(p)
    audit = dict(prior=prior_audit, command_reference_right_in_left=None, command_segments=[],
                 stage_frames=int(carry.sum()), eligible_stream_frames=int(valid.sum()),
                 stage_frame_counts={s:int(np.sum(stages==s)) for s in TRANSPORT_STAGES},
                 prior_frame='right_TCP_in_left_TCP', tcp_rotation_source='recorded_xyzw',
                 projection='full_relative_target_before_joint_feasibility_check',
                 edge_ramp_s=EDGE_RAMP_S, require_visual=bool(require_visual))
    if command_profile in GRASP_PROFILES:
        audit.update(projection='smooth_midpoint_and_rigid_grasp_in_base_frame',
                     rotation_path='observed_grasp_endpoint_minimum_jerk_geodesic',
                     translation_path='measured_fk_reference_plus_constant_command_tracking_bias',
                     edge_ramp_s=GRASP_EDGE_S, placement_taper='only_carry_edges')
        audit['shared_trajectory_frame'] = 'base_link' if measured.shape[1] == 18 else TORSO
        if reference_output is not None:
            reference_output.update(path_time_s=t.copy(), path_valid=np.zeros(len(t),dtype=bool),
                                    path_reference_xyz_m=np.full_like(midpoint,np.nan),
                                    path_measured_xyz_m=np.full_like(midpoint,np.nan),
                                    path_tracking_weight=np.zeros(len(t)))
            for key, shape in [('grasp_reference_offset_xyz_m', (2,3)),
                               ('grasp_reference_quaternion_xyzw', (2,4)),
                               ('grasp_common_quaternion_xyzw', (4,)),
                               ('grasp_command_width_m', ())]:
                reference_output[key] = np.full((len(t), *shape), np.nan)
    if command_profile in ('endpoint_fixed_grasp', 'endpoint_preserve_pinch'):
        audit.update(projection=command_profile, rotation_path='endpoint_geodesic_complete_before_lower',
                     translation_path='endpoint_quintics_with_measured_transfer_height',
                     placement_taper='hold_horizontal_position_and_rotation_through_lower')
        audit.pop('edge_ramp_s', None)
    if command_profile == 'endpoint_preserve_pinch':
        audit.update(placement_taper='preserve_lift_anchor_and_taper_on_late_transfer_to_recorded_release',
                     command_reference_usage='anchor_diagnostic_only',
                     translation_path='bounded_tracking_of_endpoint_quintics_with_local_preload')
    if reference is None:
        return dp, dr, audit
    anchors = []
    for anchor_id in prior_audit['selected_anchor_indices']:
        anchor = prior_audit['anchors'][anchor_id]
        ids = np.flatnonzero(selected & valid & (t >= anchor['start_s']) & (t <= anchor['end_s']))
        if not ids.size:
            raise ValueError('Prior anchor has no valid aligned samples for command bias calibration')
        anchors.append(ids)
    target, offsets = _command_reference(reference, anchors, measured_relative, p, rotations)
    audit['command_bias'] = offsets
    if target is None:
        return dp, dr, audit
    audit['command_reference_right_in_left'] = target.tolist()

    if command_profile in GRASP_PROFILES and np.linalg.norm(reference[:3, 3]) < 1e-6:
        audit['command_bias']['status'] = 'unidentifiable_contact_normal'
        return dp, dr, audit
    for ids in _runs(valid, t):
        if len(ids) < 3:
            continue
        if command_profile in ('endpoint_fixed_grasp', 'endpoint_preserve_pinch'):
            window = carry_with_joins(t, stages, stream_valid & (votes >= 0), ids)
            delta_p, delta_r, geometry, info = endpoint_fixed_grasp_run(
                t[window], stages[window], ids-window[0], p[window], rotations[window],
                None if base_from_torso is None else base_from_torso[window], midpoint[window],
                arm_fk(measured[ids[[0,-1]],-14:]), reference, target)
            if command_profile == 'endpoint_preserve_pinch':
                window = ids
                delta_p, delta_r, info = contact_preserving_targets(
                    t[ids], p[ids], rotations[ids], arm_fk(measured[ids,-14:]), geometry,
                    None if base_from_torso is None else base_from_torso[ids], info,
                    prior_audit['anchors'][0]['end_s'])
            if not info['core_frames']:
                continue
            dp[window], dr[window] = delta_p, delta_r
            if reference_output is not None:
                reference_output['path_valid'][ids] = True
                for key, value in geometry.items():
                    reference_output[key][ids] = value
            audit['command_segments'].append(dict(info, status='proposed'))
            continue
        if command_profile == 'fitted_path_grasp':
            # Only impose a straight horizontal corridor when the measured
            # interval includes both semantic endpoints in the base frame.
            complete = (base_from_torso is not None
                        and (ids[0] == 0 or not carry[ids[0]-1])
                        and (ids[-1] == len(t)-1 or not carry[ids[-1]+1]))
            clean, fit_audit = fit_measured_path(t[ids], midpoint[ids], stages[ids],
                                                complete_base_interval=complete)
            if reference_output is not None:
                reference_output['path_valid'][ids] = True
                reference_output['path_reference_xyz_m'][ids] = clean
                reference_output['path_measured_xyz_m'][ids] = midpoint[ids]
            delta_p, delta_r, span, clean_geometry = fitted_path_grasp_run(
                t[ids], p[ids], rotations[ids], arm_fk(measured[ids,-14:]), midpoint[ids], clean,
                base_from_torso[ids] if base_from_torso is not None else None,
                reference, target)
            if reference_output is not None:
                for key, value in clean_geometry.items():
                    reference_output[key][ids] = value
            span['measured_path'] = fit_audit
        else:
            delta_p, delta_r, span = _repair_run(t[ids], p[ids], rotations[ids], target)
        if np.max(np.abs(delta_p)) < 1e-10 and np.max(np.abs(delta_r)) < 1e-10:
            span['status'] = 'already_at_reference'
        else:
            dp[ids] = delta_p
            dr[ids] = delta_r
            span['status'] = 'proposed'
        audit['command_segments'].append(span)
    return dp, dr, audit
