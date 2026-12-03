"""Reconstruct a pair of wrist targets as a single smoothly moving grasp."""
import numpy as np
from scipy.spatial.transform import Rotation

from .midpoint_path import smootherstep


GRASP_EDGE_S = 1.6
ATTITUDE_ENDPOINT_S = .8
WIDTH_SIGMA_S = 1.4
MAX_WIDTH_VARIATION_M = .008  # Total commanded hand separation about its episode median.


def _grasp_axes(wrists, relative):
    # Express both wrist observations as measurements of the *left* grasp
    # axes. This avoids averaging the rotations of two opposed palms.
    left, right = [Rotation.from_matrix(wrists[:, i]) for i in (0, 1)]
    right_axes = right * relative.inv()
    return left * Rotation.from_rotvec(.5 * (left.inv() * right_axes).as_rotvec())


def _time_median(values, weights):
    values = np.asarray(values)
    order = np.argsort(values, axis=0)
    sorted_values = np.take_along_axis(values, order, axis=0)
    sorted_weights = weights[order]
    middle = np.argmax(np.cumsum(sorted_weights, axis=0) >= .5 * weights.sum(), axis=0)
    return np.take_along_axis(sorted_values, middle[None, :], axis=0)[0]


def _slow_preload(t, width, weights):
    # Retain a slow, bounded tightening / relaxing trend. A changing midpoint
    # cannot make one palm jitter independently of the other one.
    median = _time_median(width[:, None], weights)[0]
    starts = np.searchsorted(t, t-4.*WIDTH_SIGMA_S)
    ends = np.searchsorted(t, t+4.*WIDTH_SIGMA_S, side='right')
    smooth = np.empty_like(width)
    for i, (a, b) in enumerate(zip(starts, ends)):
        w = weights[a:b] * np.exp(-.5*((t[a:b]-t[i])/WIDTH_SIGMA_S)**2)
        smooth[i] = np.average(width[a:b], weights=w)
    return median + MAX_WIDTH_VARIATION_M * np.tanh((smooth-median) / MAX_WIDTH_VARIATION_M)


def fitted_path_grasp_run(t, p, rotation, measured_poses, measured_center, clean_center, torso,
                     measured_prior, command_prior):
    """Reconstruct smooth commanded TCP poses; report unbiased physical references separately.

    Wrist poses and TCP commands enter in torso axes. Fitting occurs in the
    observed base frame when the four waist angles exist, or the torso otherwise.
    """
    if torso is None:
        axes = Rotation.identity(len(t))
        origin = np.zeros((len(t), 3))
    else:
        axes = Rotation.from_matrix(torso[:, :3, :3])
        origin = torso[:, :3, 3]
    frame = axes.as_matrix()[:, None]
    observed_r = frame @ measured_poses[:, :, :3, :3]
    commanded_r = frame @ rotation
    measured_relative = Rotation.from_matrix(measured_prior[:3, :3])
    command_relative = Rotation.from_matrix(command_prior[:3, :3])
    observed_grasp = _grasp_axes(observed_r, measured_relative)
    commanded_grasp = _grasp_axes(commanded_r, command_relative)
    measured_lever = measured_prior[:3, 3] / 2.
    direction = command_prior[:3, 3] / np.linalg.norm(command_prior[:3, 3])
    weights = np.gradient(t)
    weights[[0, -1]] *= .5
    elapsed = t-t[0]
    duration = elapsed[-1]

    # The measured, gravity-referenced transport rotates as a coherent pair.
    # One minimum-jerk geodesic preserves the broad endpoint turn without
    # passing through the measured wrist oscillations at individual samples.
    span = min(ATTITUDE_ENDPOINT_S, duration*.25)
    start, end = elapsed <= span, duration-elapsed <= span
    first = observed_grasp[start].mean(weights[start])
    last = observed_grasp[end].mean(weights[end])
    axis_angle = (first.inv()*last).as_rotvec()
    nominal_axes = first * Rotation.from_rotvec(smootherstep(elapsed/duration)[:, None]*axis_angle)
    calibration = (observed_grasp.inv()*commanded_grasp).mean(weights)
    target_axes = nominal_axes*calibration

    original_center = p.mean(axis=1)
    center_bias = _time_median(axes.apply(original_center) + origin - measured_center, weights)
    target_center = axes.inv().apply(clean_center + center_bias - origin)
    width = _slow_preload(t, np.linalg.norm(p[:, 1]-p[:, 0], axis=1), weights)
    ramp = min(GRASP_EDGE_S, duration*.25)
    blend = smootherstep(np.minimum(elapsed, duration-elapsed)/ramp)
    shape = blend[:, None]

    # Reconstruct relative-only targets about the unsmoothed original grasp,
    # then apply its shared world motion. The two corrections compose exactly.
    local_cmd_lever = .5 * width[:, None] * direction
    raw_lever = .5 * (p[:, 1]-p[:, 0])
    contact_step = shape * (axes.inv().apply(commanded_grasp.apply(local_cmd_lever))-raw_lever)
    contact_dp = np.stack((-contact_step, contact_step), axis=1)
    contact_dr = np.empty_like(contact_dp)
    for h, relative in enumerate((Rotation.identity(), command_relative)):
        base_delta = commanded_grasp * relative * Rotation.from_matrix(commanded_r[:, h]).inv()
        contact_dr[:, h] = shape * axes.inv().apply(base_delta.as_rotvec())
    turn = Rotation.from_rotvec(shape * axes.inv().apply((target_axes*commanded_grasp.inv()).as_rotvec()))
    contact_lever = raw_lever + contact_step
    lever_step = turn.apply(contact_lever) - contact_lever
    dp = contact_dp + np.stack((-lever_step, lever_step), axis=1)
    dp += (shape*(target_center-original_center))[:, None, :]
    dr = np.stack([(turn * Rotation.from_rotvec(contact_dr[:, h])).as_rotvec() for h in (0, 1)], axis=1)
    dp[[0, -1]], dr[[0, -1]] = 0., 0.

    base_lever = nominal_axes.apply(np.broadcast_to(measured_lever, (len(t), 3)))
    references = dict(
        path_tracking_weight=blend,
        grasp_reference_offset_xyz_m=np.stack((-base_lever, base_lever), axis=1),
        grasp_reference_quaternion_xyzw=np.stack(
            (nominal_axes.as_quat(), (nominal_axes*measured_relative).as_quat()), axis=1),
        grasp_common_quaternion_xyzw=nominal_axes.as_quat(),
        grasp_command_width_m=width)
    details = dict(start_s=float(t[0]), end_s=float(t[-1]), frames=len(t), ramp_s=float(ramp),
                   core_frames=int(np.sum(blend >= 1.-1e-12)), center_tracking_bias_m=center_bias.tolist(),
                   width_m_range=[float(width.min()), float(width.max())],
                   common_geodesic_turn_deg=float(np.rad2deg(np.linalg.norm(axis_angle))),
                   max_midpoint_edit_mm=float(1000*np.linalg.norm(dp.mean(axis=1), axis=1).max()),
                   max_per_hand_edit_mm=float(1000*np.linalg.norm(dp, axis=2).max()),
                   max_per_hand_edit_deg=float(np.rad2deg(np.linalg.norm(dr, axis=2).max())))
    return dp, dr, details, references
