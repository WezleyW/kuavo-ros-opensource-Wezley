"""Repair paired S400062 TCP/joint actions on three recorded clocks, without ROS.

All timestamps and annotation bounds are seconds relative to the same episode
origin. tcp_position is left/right TCP in waist_yaw_link axes and origin, in m.
measured_q is 14 arm angles, optionally prefixed by the four lower-body angles.
action_q consists of left arm 1..7, then right arm 1..7, all in radians.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from .episode_commands import propose_episode, trajectory_fit_candidates
from .endpoint_fixed_grasp import landing_windows
from .endpoint_preserve_pinch import fit_contact_joints
from .observed_commands import checked_time, model_limits
from .observed_stages import annotated_stages
from .observed_vision import load_visual_intervals
from .paths import COMMAND_PROFILES, DEFAULT_PROFILE, GRASP_PROFILES
from .repair_joint_actions import interp_columns, repair_observed_joint_array


def repair_array_episode(arrays, annotation, *, require_visual=False, aligned_available=None, aligned_stages=None,
                         command_profile=DEFAULT_PROFILE):
    """Return a shallow copy with repaired action arrays and a JSON-ready audit."""
    t, tm, tq = (checked_time(arrays[key]) for key in ('tcp_time_s', 'measured_time_s', 'action_time_s'))
    p, qm, qa = (np.asarray(arrays[key]) for key in ('tcp_position', 'measured_q', 'action_q'))
    if 'tcp_quaternion_xyzw' not in arrays:
        raise ValueError('The 6D episode prior requires recorded left and right TCP orientations (tcp_quaternion_xyzw)')
    quat = np.asarray(arrays['tcp_quaternion_xyzw'])
    if (p.shape != (len(t),2,3) or qa.shape != (len(tq),14) or qm.ndim != 2
            or qm.shape[0] != len(tm) or qm.shape[1] not in (14,18)):
        raise ValueError('Check TCP, measured and commanded joint shapes and their respective clocks')
    if quat.shape != (len(t),2,4):
        raise ValueError('TCP quaternions must have shape (N_tcp,2,4), in xyzw order')
    if any(not np.issubdtype(x.dtype, np.floating) for x in (p, qa, quat)):
        raise ValueError('TCP and joint targets must be floating-point arrays')
    avail = np.ones(len(t), dtype=bool)
    if aligned_available is not None:
        if np.shape(aligned_available) != t.shape or np.asarray(aligned_available).dtype != bool:
            raise ValueError('Pre-aligned availability mask must be boolean on the TCP clock')
        avail &= aligned_available
    if 'camera_available' in arrays:
        frames = np.asarray(arrays['camera_available'])
        if frames.shape != (len(t),3) or frames.dtype != bool:
            raise ValueError('camera_available must have shape (N_tcp,3) of booleans')
        if command_profile != 'endpoint_preserve_pinch' or require_visual:
            avail &= frames.all(axis=1)
    if ('joint_lower_rad' in arrays) != ('joint_upper_rad' in arrays):
        raise ValueError('Supply both joint_lower_rad and joint_upper_rad, or use the S400062 URDF')
    lo, hi = ((arrays['joint_lower_rad'], arrays['joint_upper_rad'])
              if 'joint_lower_rad' in arrays else model_limits())
    lo, hi = np.asarray(lo,float), np.asarray(hi,float)
    if lo.shape != (14,) or hi.shape != (14,) or not np.isfinite([lo, hi]).all() or np.any(lo>=hi):
        raise ValueError('Invalid 14-axis arm joint limits (radians)')

    origin = int(arrays['bag_start_ns']) if 'bag_start_ns' in arrays else None
    visual = load_visual_intervals(annotation, origin_ns=origin)
    stages = annotated_stages(t, annotation) if aligned_stages is None else aligned_stages
    trajectory = command_profile in GRASP_PROFILES
    reference_arrays = {}
    dp, dr, report = propose_episode(t, p, quat, tm, qm, tq, qa, stages, visual, avail,
                                               require_visual=require_visual, original_outcome=annotation.get('original_outcome'),
                                               command_profile=command_profile,
                                               reference_output=reference_arrays)
    new_p, new_q, new_quat = p.copy(), qa.copy(), quat.copy()
    lower_actions = arrays.get('action_lower_q') if command_profile == 'endpoint_preserve_pinch' else None
    if lower_actions is not None:
        lower_actions = np.asarray(lower_actions, dtype=float)
        if lower_actions.shape != (len(tq),4) or not np.isfinite(lower_actions).all():
            raise ValueError('Expected four finite waist commands on each joint reference frame')
        new_lower = lower_actions.copy()
    changed = np.any((dp!=0) | (dr!=0), axis=(1,2))
    indices = np.flatnonzero(changed)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1) if len(indices) else []
    results = []
    for run in runs:
        start, end = t[run[[0,-1]]]
        ref = slice(np.searchsorted(tq,start), np.searchsorted(tq,end,side='right'))
        entry = dict(start_s=float(start), end_s=float(end), tcp_samples=len(run))
        candidates = (trajectory_fit_candidates(dp[run], dr[run],
                                               uniform=True, full_only=command_profile == 'endpoint_fixed_grasp')
                      if trajectory else [(1., None, dp[run], dr[run])])
        reason = 'No feasible nonzero trajectory edit'
        for gain, shared_gain, use_dp, use_dr in candidates:
            if not (use_dp.any() or use_dr.any()):
                continue
            try:
                if command_profile == 'endpoint_preserve_pinch':
                    if ref.stop-ref.start < 10:
                        raise ValueError('Insufficient aligned joint samples')
                    q = qa[ref]
                    low, high = lo, hi
                    if lower_actions is not None:
                        q = np.column_stack((lower_actions[ref], q))
                        bounds = model_limits(include_waist=True)
                        low, high = np.r_[bounds[0][:4],lo], np.r_[bounds[1][:4],hi]
                    metrics = dict(solver_dof=q.shape[1])
                    offset, _, _ = fit_contact_joints(
                        tq[ref], q, interp_columns(t[run],use_dp,tq[ref]),
                        interp_columns(t[run],use_dr,tq[ref]),
                        np.broadcast_to(low,q.shape),np.broadcast_to(high,q.shape), metrics=metrics)
                    solved = q+offset
                    updated = solved[:,-14:]
                    if lower_actions is not None:
                        new_lower[ref] = solved[:,:4]
                else:
                    updated, metrics = repair_observed_joint_array(
                        tq[ref], qa[ref], t[run], use_dp, use_dr, lo, hi, check_relative=trajectory,
                        track_measured_path=trajectory,
                        source_tcp=(p[run], quat[run]) if trajectory else None,
                        landing_windows=landing_windows(t[run], report['command_segments']) if command_profile == 'endpoint_fixed_grasp' else ())
            except (ValueError, np.linalg.LinAlgError) as exc:
                reason = str(exc)
                continue
            if trajectory:
                entry.update(gain=gain, shared_gain=shared_gain)
            break
        else:
            results.append(dict(entry, status='kept_original', reason=reason))
            continue
        new_p[run] = p[run] + use_dp
        new_q[ref] = updated
        original = quat[run].reshape(-1,4)
        adjusted = (Rotation.from_rotvec(use_dr.reshape(-1,3)) * Rotation.from_quat(original)).as_quat()
        adjusted[np.einsum('ij,ij->i',adjusted,original)<0] *= -1
        new_quat[run] = adjusted.reshape(-1,2,4)
        results.append(dict(entry, status='repaired', ik=metrics))
    report.update(ik_runs=results, repaired_runs=sum(r['status']=='repaired' for r in results),
                  camera_coverage_source='aligned_three_view_mask' if 'camera_available' in arrays else 'not_provided',
                  joint_limits_source='episode' if 'joint_lower_rad' in arrays else 'S400062_URDF')
    if command_profile == 'endpoint_preserve_pinch':
        mask = reference_arrays['path_valid']
        reference_arrays['grasp_command_width_m'][mask] = np.linalg.norm(new_p[mask, 1]-new_p[mask, 0], axis=1)
    if lower_actions is not None:
        reference_arrays['action_lower_q_original'] = lower_actions
        reference_arrays['action_lower_q'] = new_lower
    return dict(arrays, tcp_position=new_p, tcp_quaternion_xyzw=new_quat, action_q=new_q, **reference_arrays), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='single-episode NPZ, no pickle')
    parser.add_argument('stages', type=Path, help='JSON with stages and optional visual_intervals')
    parser.add_argument('output', type=Path, help='new NPZ path')
    parser.add_argument('--require-visual', action='store_true', help='only edit visually confirmed bilateral intervals')
    parser.add_argument('--command_profile', choices=COMMAND_PROFILES, default=DEFAULT_PROFILE)
    parser.add_argument('--prior-mode', choices=('episode',), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    with np.load(args.input, allow_pickle=False) as source:
        arrays = {k: source[k] for k in source.files}
    result, report = repair_array_episode(arrays, json.loads(args.stages.read_text()), require_visual=args.require_visual,
                                         command_profile=args.command_profile)
    result['repair_report_json'] = json.dumps(report, allow_nan=False, ensure_ascii=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
        np.savez_compressed(tmp, **result)
        tmp.flush()
        os.link(tmp.name, args.output)
    print(f"{args.output}: {report['repaired_runs']} of {len(report['ik_runs'])} proposed runs repaired")


if __name__ == '__main__':
    main()
