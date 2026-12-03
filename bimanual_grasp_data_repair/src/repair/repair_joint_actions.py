"""Carry a screened TCP edit into paired, offline joint-action labels for S400062."""
from itertools import zip_longest

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .geometry import inverse, pose_error
from .endpoint_preserve_pinch import fit_contact_joints
from .joint_ik import ARM_VMAX, PATH_POSTURE_WEIGHT, POSTURE_WEIGHT, arm_fk, solve_arm_corrections
from .observed_commands import model_limits
from .topics import IK, IK_NAMES, TCP, editable_ik_reference
from .grasp_ik import BIAS_SIGMA_S, JOINT_SIGMA_S, native_wrist_targets, smooth_native_path


# Uniform cubic basis. The finite support both suppresses frame-wise redundancy
# flips and lets q, dq and ddq join the original track with zero correction.
KNOT_SECONDS = 0.09
# Only used when a Cartesian channel is deliberately held fixed. A strictly
# smaller error than zero is impossible in that channel; limit IK cross-talk.
HELD_POSITION_RMS_MM = 1.0
HELD_ROTATION_RMS_DEG = 0.5


def _runs(mask):
    ids = np.flatnonzero(mask)
    return np.split(ids, np.flatnonzero(np.diff(ids) != 1)+1) if len(ids) else []


def paired_tcp_deltas(source, candidate):
    import rosbag

    times, translations, rotations, changed, epochs = [], [], [], [], []
    with rosbag.Bag(str(source)) as old, rosbag.Bag(str(candidate)) as new:
        for a, b in zip_longest(old.read_messages([TCP], raw=True), new.read_messages([TCP], raw=True)):
            if a is None or b is None or a.timestamp != b.timestamp or a.message[2] != b.message[2]:
                raise ValueError('TCP overlay must match the complete source stream and clock')
            original = a.message[4]().deserialize(a.message[1])
            times.append(original.header.stamp.to_nsec())
            epochs.append((original.session_id, original.generation))
            edited = a.message[1] != b.message[1]
            changed.append(edited)
            if edited:
                if not (original.control_valid and original.left_valid and original.right_valid
                        and original.control_state == 2 and not original.arm_hold
                        and original.header.frame_id == 'ik_session_base'
                        and (original.left_controlled_frame, original.right_controlled_frame)
                        == ('left_teleop_tcp', 'right_teleop_tcp')):
                    raise ValueError('Unexpected frame or inactive control in repaired window')
                repaired = a.message[4]().deserialize(b.message[1])
                dp, dr = [], []
                for field in ('left_tcp_pose', 'right_tcp_pose'):
                    old_pose, new_pose = getattr(original, field), getattr(repaired, field)
                    dp.append([getattr(new_pose.position,c)-getattr(old_pose.position,c) for c in 'xyz'])
                    old_q, new_q = ([getattr(p.orientation,c) for c in 'xyzw'] for p in (old_pose, new_pose))
                    # XYZ-only edits do not require a usable recorded target orientation.
                    dr.append(np.zeros(3) if old_q == new_q else
                              (Rotation.from_quat(new_q)*Rotation.from_quat(old_q).inv()).as_rotvec())
                translations.append(dp)
                rotations.append(dr)
            else:
                translations.append(np.zeros((2, 3)))
                rotations.append(np.zeros((2, 3)))
    times = np.array(times, dtype=np.int64)
    if np.any(np.diff(times) <= 0) or not any(changed):
        raise ValueError('Expected a timestamped, nonempty TCP repair window')
    runs = _runs(changed)
    for ids in runs:
        if len(set(epochs[ids[0]:ids[-1]+1])) != 1 or np.any(np.diff(times[ids]) > 100_000_000):
            raise ValueError('Discontinuous TCP control session inside repair window')
    return times, np.array(translations), np.array(rotations), runs, epochs


def interp_columns(t, x, query):
    cols = x.reshape(len(x), -1)
    return np.column_stack([np.interp(query, t, col) for col in cols.T]).reshape((len(query),) + x.shape[1:])


def bounded_coefficients(ideal, basis, limits):
    """Project coefficients locally so q/v/a samples respect their available margins.

    The constraints are linear in spline coefficients; zero is always feasible.
    Only add binding constraints to the small quadratic program on each iteration.
    """
    rows = np.vstack((basis, -basis))
    scale = np.linalg.norm(rows, axis=1)
    usable = scale > 1e-12
    rows = rows[usable] / scale[usable, None]
    limits = limits[usable] / scale[usable]
    if np.min(limits) < -1e-7:
        raise ValueError('Original joint reference outside admissible envelope')
    limits = np.maximum(limits, 0.)
    out = ideal.copy()
    active = np.zeros(len(limits), dtype=bool)
    for _ in range(50):
        residual = rows @ out - limits
        if residual.max() < 1e-11:
            return out
        # Neighbouring samples often describe almost the same inequality.
        # Add the most violated constraints in batches and recheck the full track.
        selected = np.flatnonzero((residual > 1e-11) & ~active)
        if not len(selected):
            break
        selected = selected[np.argsort(residual[selected])[-32:]]
        active[selected] = True
        A, b = rows[active], limits[active]
        # A cubic basis function only affects nearby samples. Constraints on a
        # few knots do not require a dense quadratic solve for the entire carry.
        touched = np.any(A != 0, axis=0)
        target = ideal[touched]
        A = A[:, touched]
        result = minimize(lambda c: .5*np.sum((c-target)**2), np.zeros_like(target),
                          jac=lambda c: c-target, method='SLSQP',
                          constraints=[dict(type='ineq', fun=lambda c: b-A@c, jac=lambda c: -A)],
                          options=dict(ftol=1e-13, maxiter=100))
        if not result.success:
            raise ValueError(f'Joint spline fit failed: {result.message}')
        out = ideal.copy()
        out[touched] = result.x
    raise ValueError('Unresolved spline constraints')


def smooth_offset(times, raw_offset, lower_margin, upper_margin, dynamics=None, *, fit_path=False):
    duration = times[-1]
    steps = int(np.ceil(duration / (.06 if fit_path else KNOT_SECONDS)))
    if steps < 4:
        raise ValueError('Edit interval too short for a cubic correction with zero endpoint derivatives')
    h = duration / steps
    knots = np.arange(-3, steps+4) * h
    ncoeff = len(knots)-4
    # All free basis functions have support entirely inside this interval.
    # The three zero coefficients at each end give a C2 join to the source.
    free = np.arange(3, ncoeff-3)
    spline = BSpline(knots, np.eye(ncoeff)[:, free], 3, extrapolate=False)
    sample_times = np.clip(times, knots[3], knots[-4])
    B, V, A = (spline(sample_times, nu=d) for d in range(3))
    for mat in (B, V, A):
        mat[[0,-1]] = 0.
    if fit_path:
        # Fit the actual evaluated spline: samples are not control points.
        # Averaging each joint independently before applying B can move the
        # two wrists apart when a large shared Cartesian edit bends the elbows.
        gram = B.T @ B
        coef = solve(gram + 1e-8 * np.eye(len(free)), B.T @ raw_offset, assume_a='pos')
    else:
        coef = np.zeros((len(free), raw_offset.shape[1]))
        for i, j in enumerate(free):
            left, right = knots[j], knots[j+4]
            mask = (times >= left) & (times <= right)
            if not mask.any():
                raise ValueError('Missing joint references inside spline support')
            weights = np.exp(-0.5 * ((times[mask] - (left+right)/2) / (.45*h))**2)
            coef[i] = np.average(raw_offset[mask], axis=0, weights=weights)
    if dynamics is None:
        basis, limits = B, np.vstack((upper_margin, -lower_margin))
    else:
        old_v, old_a, amax = dynamics
        rates = np.maximum(ARM_VMAX, np.abs(old_v))
        accels = np.maximum(amax, np.abs(old_a))
        basis = np.vstack((B, V, A))
        limits = np.vstack((upper_margin, rates-old_v, accels-old_a,
                            -lower_margin, rates+old_v, accels+old_a))
    before = coef.copy()
    for j in range(coef.shape[1]):
        coef[:, j] = bounded_coefficients(before[:, j], basis, limits[:, j])
    return B@coef, V@coef, A@coef, float(np.max(np.abs(coef-before)))


def _redistribute_dynamic_clipping(t, q, raw_offset, lower, upper, dynamics, offset, vel, acc):
    """Restore the wrist targets with the joints that have remaining margin."""
    # Compare two splines on the same clock; isolate the change caused by
    # velocity/acceleration constraints from the usual fit to the joint labels.
    ideal = smooth_offset(t, raw_offset, lower-q, upper-q, fit_path=True)[0]
    limited = np.max(np.abs(ideal-offset), axis=0) > 1e-5
    if not limited.any() or limited.all():
        return offset, vel, acc, []
    active = np.max(np.abs(ideal-offset), axis=1) > 1e-7
    current = q+offset
    target = arm_fk((q+ideal)[active])
    poses = arm_fk(current[active])
    dp = target[:, :, :3, 3]-poses[:, :, :3, 3]
    dr = Rotation.from_matrix((target[:, :, :3, :3] @ poses[:, :, :3, :3].transpose(0,1,3,2))
                              .reshape(-1,3,3)).as_rotvec().reshape(-1,2,3)
    lo, hi = lower[active].copy(), upper[active].copy()
    # Freeze the constrained axes at their feasible values. The final spline
    # below checks the full native position/rate/acceleration margins again.
    lo[:, limited] = current[active][:, limited]-1e-11
    hi[:, limited] = current[active][:, limited]+1e-11
    rerouted, _ = solve_arm_corrections(current[active], dp, dr, lo, hi, coupled=True,
                                         posture_weight=.02, bend_elbows=False)
    correction = np.zeros_like(offset)
    correction[active] = rerouted-current[active]
    correction[:, limited] = 0.
    old_v, old_a, amax = dynamics
    extra, extra_v, extra_a, _ = smooth_offset(t, correction, lower-current, upper-current,
                                               (old_v+vel, old_a+acc, amax), fit_path=True)
    return offset+extra, vel+extra_v, acc+extra_a, np.flatnonzero(limited).tolist()


def _fk_errors(seed, repaired, dp, dr, *, include_relative=False):
    original = arm_fk(seed)
    new = arm_fk(repaired)
    target_r = Rotation.from_rotvec(dr.reshape(-1, 3)) * Rotation.from_matrix(
        original[:, :, :3, :3].reshape(-1, 3, 3))
    errors = {
        'original_position_mm': 1000*np.linalg.norm(dp, axis=2),
        'repaired_position_mm': 1000*np.linalg.norm(original[:, :, :3, 3]+dp-new[:, :, :3, 3], axis=2),
        'original_rotation_deg': np.rad2deg(np.linalg.norm(dr, axis=2)),
        'repaired_rotation_deg': np.rad2deg((target_r * Rotation.from_matrix(
            new[:, :, :3, :3].reshape(-1, 3, 3)).inv()).magnitude()),
    }
    if include_relative:
        # TCP corrections use common torso axes. Compare both versions in
        # their respective left TCP frame to the intended right-in-left pose.
        goal = original.copy()
        goal[:, :, :3, 3] += dp
        goal[:, :, :3, :3] = target_r.as_matrix().reshape(-1, 2, 3, 3)
        target_relative = inverse(goal[:, 0]) @ goal[:, 1]
        for prefix, pair in (('original', original), ('repaired', new)):
            dist, angle = pose_error(target_relative, inverse(pair[:, 0]) @ pair[:, 1])
            errors[prefix + '_relative_position_mm'] = 1000. * dist
            errors[prefix + '_relative_rotation_deg'] = np.rad2deg(angle)
    return errors


def _summarize_errors(distances):
    return {key: dict(rms=float(np.sqrt(np.mean(x*x))), p95=float(np.percentile(x,95)),
                      peak=float(x.max())) for key, x in distances.items()}


def _check_fk_scores(scores, *, require_improvement=True):
    improved = False
    for key, held_limit in [('position_mm', HELD_POSITION_RMS_MM), ('rotation_deg', HELD_ROTATION_RMS_DEG)]:
        before = scores['original_'+key]['rms']
        after = scores['repaired_'+key]['rms']
        if not np.isfinite([before, after]).all():
            raise ValueError('Non-finite FK residual')
        if before < 1e-6:
            if after > held_limit:
                raise ValueError(f'Held FK channel {key} moved by {after:g}, exceeding {held_limit:g}')
        elif after >= before:
            raise ValueError(f'FK verification failed for {key}: {before:g} -> {after:g}')
        else:
            improved = True
    if require_improvement and not improved:
        raise ValueError('No identifiable Cartesian correction in this interval')


def _joint_interval(ns, tcp_interval):
    start, end = tcp_interval[[0, -1]]
    ix = np.arange(np.searchsorted(ns, start), np.searchsorted(ns, end, side='right'))
    if (len(ix) < 10 or np.any(np.diff(tcp_interval) > 100_000_000)
            or np.any(np.diff(ns[ix]) > 100_000_000)
            or ns[ix[0]] - start > 100_000_000 or end - ns[ix[-1]] > 100_000_000):
        raise ValueError('Missing TCP or IK reference packets inside an edit interval')
    return ix


def _apply_runs(ns, q_out, tcp_ns, dp, dr, runs, bounds_for_run, dq_out=None, ddq_out=None, *,
                check_relative=False, track_measured_path=False, source_tcp=None, landing_windows=()):
    """Apply disjoint runs to fresh copies of the recorded action arrays."""
    if not len(ns) or np.any(np.diff(ns) <= 0) or np.any(np.diff(tcp_ns) <= 0):
        raise ValueError('Expected strictly increasing TCP and joint reference clocks')
    if q_out.shape != (len(ns), 14) or not np.isfinite(q_out).all():
        raise ValueError('Expected 14 finite arm angles for each timestamp')
    stats, all_errors = [], []
    for run in runs:
        start, end = tcp_ns[run[[0, -1]]]
        ix = _joint_interval(ns, tcp_ns[run])
        q = q_out[ix].copy()
        lo, hi, dynamics = bounds_for_run(ix, run)
        clock = (ns[ix]-start)*1e-9
        tp = (tcp_ns[run]-start)*1e-9
        dpos, drot = (interp_columns(tp, v[run], clock) for v in (dp, dr))
        if source_tcp is not None:
            start_s = (start-tcp_ns[0])*1e-9
            windows = [window - start_s for window in landing_windows]
            dpos, drot = native_wrist_targets(clock, q, dpos, drot, tp, source_tcp[0][run], source_tcp[1][run], windows)
        posture_weight = PATH_POSTURE_WEIGHT if track_measured_path else POSTURE_WEIGHT
        solved, raw = solve_arm_corrections(q, dpos, drot, lo, hi, posture_weight=posture_weight,
                                            coupled=track_measured_path)
        if source_tcp is not None:
            offset, vel, acc = smooth_native_path(clock, q, solved, lo, hi, dynamics, ARM_VMAX)
            coefficient_adjustment = 0.  # no projection of individual dynamic coefficients
            raw.update(joint_absolute_spline_sigma_s=JOINT_SIGMA_S, native_tracking_bias_sigma_s=BIAS_SIGMA_S)
        else:
            offset, vel, acc, coefficient_adjustment = smooth_offset(
                clock-clock[0], solved-q, lo-q, hi-q, dynamics, fit_path=track_measured_path)
            if track_measured_path and dynamics is not None and coefficient_adjustment > 1e-7:
                offset, vel, acc, limited = _redistribute_dynamic_clipping(
                    clock-clock[0], q, solved-q, lo, hi, dynamics, offset, vel, acc)
                raw['redistributed_limited_joint_indices'] = limited
        result = q + offset
        if np.any(result < lo-1e-8) or np.any(result > hi+1e-8):
            raise ValueError('Spline violates recorded joint position limits')
        errors = _fk_errors(q, result, dpos, drot, include_relative=check_relative)
        scores = _summarize_errors(errors)
        _check_fk_scores(scores)
        if check_relative:
            relative_scores = {k.replace('_relative_', '_'): v for k, v in scores.items() if '_relative_' in k}
            try:
                # A pure common motion requests no change in the relative pose.
                # In that case both relative channels must pass their held
                # tolerances; the absolute channels above must still improve.
                _check_fk_scores(relative_scores, require_improvement=False)
            except ValueError as exc:
                raise ValueError(f'Relative hand-pair FK check: {exc}') from exc
        q_out[ix] = result
        if dq_out is not None:
            dq_out[ix] += vel
            ddq_out[ix] += acc
        stats.append(dict(fk_against_intended_tcp_change=scores, instantaneous_ik=raw,
                          time_window_header_ns=[int(start), int(end)], reference_samples_in_window=len(ix),
                          max_joint_change_rad=float(np.abs(offset).max()),
                          max_added_speed_rad_s=float(np.abs(vel).max()),
                          max_added_acceleration_rad_s2=float(np.abs(acc).max()),
                          max_constraint_adjustment_to_spline_rad=coefficient_adjustment))
        all_errors.append(errors)
    if not stats:
        return dict(windows=[], reference_samples_in_window=0)
    if len(stats) == 1:
        return dict(stats[0], windows=stats)
    combined = {k: np.concatenate([e[k].ravel() for e in all_errors]) for k in all_errors[0]}
    return dict(windows=stats, fk_against_intended_tcp_change=_summarize_errors(combined),
                reference_samples_in_window=sum(x['reference_samples_in_window'] for x in stats),
                max_joint_change_rad=max(x['max_joint_change_rad'] for x in stats),
                max_added_speed_rad_s=max(x['max_added_speed_rad_s'] for x in stats),
                max_added_acceleration_rad_s2=max(x['max_added_acceleration_rad_s2'] for x in stats),
                max_constraint_adjustment_to_spline_rad=max(x['max_constraint_adjustment_to_spline_rad'] for x in stats))


def repair_observed_joint_array(time_s, q_arm_action, tcp_time_s, delta_position, delta_rotation,
                                lower, upper, *, check_relative=False, track_measured_path=False, source_tcp=None, landing_windows=()):
    """Relabel 14 S400062 arm command angles, independently in each nonzero TCP edit run.

    Supply monotone joint/TCP timestamps in seconds on the same clock, and
    S400062 L1..7,R1..7 joint positions/limits in radians. Per-hand position
    deltas (metres) and rotation vectors Log(R_new @ R_old.T) (radians) use
    torso axes. Both have shape (N_tcp,2,3); pass None for a held orientation.
    Returns the original time grid's updated angles and FK diagnostics.
    No command velocities, torques, simulator fields or absolute box pose are
    required. The spline enforces joint position limits with C2 transitions;
    its derivative statistics describe only the added offset, not motor motion.
    """
    t, u = (np.asarray(x, float) for x in (time_s, tcp_time_s))
    if any(x.ndim != 1 or not len(x) or not np.isfinite(x).all() for x in (t, u)):
        raise ValueError('Expected finite, nonempty clock vectors in seconds')
    origin = min(t[0], u[0])
    ns, tcp_ns = (np.rint((x-origin)*1e9).astype(np.int64) for x in (t, u))
    q = np.asarray(q_arm_action, float).copy()
    dp = np.asarray(delta_position, float)
    dr = np.zeros_like(dp) if delta_rotation is None else np.asarray(delta_rotation, float)
    if any(x.shape != (len(u),2,3) or not np.isfinite(x).all() for x in (dp, dr)):
        raise ValueError('Expected finite (N_tcp,2,3) changes in metres and radians')
    lo, hi = (np.broadcast_to(np.asarray(x, float), q.shape) for x in (lower, upper))
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo>=hi):
        raise ValueError('Invalid arm joint position limits')
    runs = _runs(np.any((dp != 0) | (dr != 0), axis=(1,2)))
    def bounds(ix, run):
        return lo[ix], hi[ix], None
    metrics = _apply_runs(ns, q, tcp_ns, dp, dr, runs, bounds, check_relative=check_relative,
                          track_measured_path=track_measured_path, source_tcp=source_tcp, landing_windows=landing_windows)
    # These integer window timestamps above use the rebased array time axis.
    metrics['clock_origin_seconds'] = float(origin)
    return q, metrics


def repair_joint_labels(source, candidate, *, track_measured_path=False, source_tcp=None, landing_windows=(), contact_ik=False):
    """Fit and verify corrected q/dq/ddq within the recorded controller bounds."""
    import rosbag

    tcp_ns, dp, dr, runs, epochs = paired_tcp_deltas(source, candidate)
    with rosbag.Bag(str(source)) as bag:
        stream = [(m, t.to_nsec()) for _, m, t in bag.read_messages([IK])]
    refs = [m for m, _ in stream]
    ns = np.array([m.header.stamp.to_nsec() for m in refs], dtype=np.int64)
    arrays = {k: np.asarray([getattr(m, k) for m in refs], dtype=float) for k in ('q','dq','ddq')}
    arrays['record_ns'] = np.array([t for _, t in stream], dtype=np.int64)
    urdf_bounds = model_limits()

    def bounds(ix, run):
        for i in ix:
            m = refs[i]
            if not editable_ik_reference(m):
                raise ValueError(f'Inactive IK reference inside edit interval at receipt {stream[i][1]}: '
                                 f'authority_state={m.authority_state}, valid={m.valid}, '
                                 f'takeover_active={m.takeover_active}, safety_braking={m.safety_braking}')
            if (list(m.dof_names) != IK_NAMES or m.dof_layout_version != 1
                    or (m.session_id, m.generation) != epochs[run[0]]):
                raise ValueError('Invalid IK state or session mismatch inside an edit interval')
        lo, hi, amax = (np.array([getattr(refs[i], k)[7:] for i in ix]) for k in
                        ('position_lower','position_upper','stopping_acceleration'))
        if np.any(amax <= 0) or not np.isfinite(amax).all():
            raise ValueError('Invalid acceleration bounds')
        lo = np.maximum(lo, urdf_bounds[0])
        hi = np.minimum(hi, urdf_bounds[1])
        return lo, hi, (arrays['dq'][ix, 7:], arrays['ddq'][ix, 7:], amax)

    if contact_ik:
        windows = []
        if not len(ns) or np.any(np.diff(ns) <= 0):
            raise ValueError('Expected strictly increasing native IK timestamps')
        for run in runs:
            begin = tcp_ns[run[0]]
            ix = _joint_interval(ns, tcp_ns[run])
            arm_lo, arm_hi, _ = bounds(ix, run)
            limits = [np.array([getattr(refs[i], field)[3:7] for i in ix])
                      for field in ('position_lower','position_upper')]
            lo, hi = np.column_stack((limits[0],arm_lo)), np.column_stack((limits[1],arm_hi))
            t, tp = (ns[ix]-begin)*1e-9, (tcp_ns[run]-begin)*1e-9
            q = arrays['q'][ix,3:].copy()
            dynamics = (arrays['dq'][ix,3:],arrays['ddq'][ix,3:],
                        np.array([refs[i].stopping_acceleration[3:] for i in ix]))
            window = dict(frames=len(ix))
            delta = fit_contact_joints(t, q, interp_columns(tp, dp[run], t), interp_columns(tp, dr[run], t),
                                       lo, hi, dynamics, metrics=window)
            for field, correction in zip(('q','dq','ddq'),delta):
                arrays[field][ix,3:] += correction
            window.update(max_waist_edit_deg=np.rad2deg(np.abs(delta[0][:, :4]).max(axis=0)).tolist(),
                          max_arm_edit_deg=float(np.rad2deg(np.abs(delta[0][:, 4:]).max())))
            windows.append(window)
        return arrays, dict(solver='coupled_18dof',windows=windows)

    metrics = _apply_runs(ns, arrays['q'][:, 7:], tcp_ns, dp, dr, runs, bounds,
                          arrays['dq'][:, 7:], arrays['ddq'][:, 7:], check_relative=True,
                          track_measured_path=track_measured_path, source_tcp=source_tcp, landing_windows=landing_windows)
    metrics['native_dynamics_in_spline_fit'] = True
    if track_measured_path:
        metrics['posture_weight_m_per_rad'] = PATH_POSTURE_WEIGHT
    for run in runs:
        start, end = tcp_ns[run[[0,-1]]]
        for i in range(np.searchsorted(ns, start), np.searchsorted(ns, end, side='right')):
            m = refs[i]
            q, dq, ddq = (arrays[k][i, 7:] for k in ('q','dq','ddq'))
            if np.array_equal(q,m.q[7:]) and np.array_equal(dq,m.dq[7:]) and np.array_equal(ddq,m.ddq[7:]):
                continue
            if not np.all((q>=np.asarray(m.position_lower[7:])-1e-8) & (q<=np.asarray(m.position_upper[7:])+1e-8)):
                raise ValueError('Native export rejected: fitted angles exceed packet position limits')
            for name, values, original, limit in [('dq',dq,m.dq[7:],ARM_VMAX),
                                                   ('ddq',ddq,m.ddq[7:],m.stopping_acceleration[7:])]:
                if not np.all(np.abs(values) <= np.maximum(np.abs(original),limit)+1e-8):
                    raise ValueError(f'Native export rejected: fitted {name} exceeds original/controller envelope')
    return arrays, metrics
