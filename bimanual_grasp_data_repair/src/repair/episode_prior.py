"""Choose one measured right-in-left TCP transform for a labelled carrying episode."""
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np

from .geometry import mean_pose, pose_error


SUBANCHOR_S = 2.0


@dataclass(frozen=True)
class PriorSettings:
    # Times in seconds, translations in metres and angles in degrees.
    max_gap_s: float = 0.12
    phase_margin_s: float = 0.18
    window_s: float = 0.80
    window_stride_s: float = 0.10
    min_plateau_s: float = 1.35
    local_position_m: float = 0.004
    local_rotation_deg: float = 1.5
    holdout_position_m: float = 0.008
    holdout_rotation_deg: float = 3.0
    # Additional guard against fitting two stationary, untouched robot hands.
    min_midpoint_motion_m: float = 0.015
    ramp_s: float = 0.40


def _runs(indices, time, max_gap):
    if not len(indices):
        return []
    cuts = (np.diff(indices) != 1) | (np.diff(time[indices]) > max_gap)
    return np.split(indices, np.flatnonzero(cuts) + 1)


def _worst_holdout(t, poses, config):
    # Give each contiguous time quarter a turn as the unseen portion. The fit
    # never includes its test quarter. Robustness is applied to the fit only.
    n = len(t)
    folds = np.minimum(3, np.floor(4.*(t - t[0]) / (t[-1] - t[0])).astype(int))
    # Duration weights avoid fitting bursts of high-frequency feedback more
    # heavily than equally long parts of a slower stream.
    weights = np.gradient(t)
    errors = []
    for k in range(4):
        test = folds == k
        if test.sum() < 4 or n-test.sum() < 12:
            return None, [], False
        ref, _ = mean_pose(poses[~test], weights=weights[~test], robust=True)
        dp, dr = pose_error(ref, poses[test])
        errors.append([float(np.percentile(dp, 95)*1000.), float(np.rad2deg(np.percentile(dr, 95)))])
    worst = np.max(errors, axis=0)
    ok = worst[0] <= 1000.*config.holdout_position_m and worst[1] <= config.holdout_rotation_deg
    ref = mean_pose(poses, weights=weights, robust=True)[0] if ok else None
    return ref, errors, bool(ok)


def _local_plateaus(t, poses, config):
    """Find continuous windows with repeatable relative translation and rotation."""
    margin = config.phase_margin_s + config.window_s/2.
    centres = np.arange(margin, t[-1]-t[0]-margin+1e-9, config.window_stride_s) + t[0]
    good = np.zeros(len(centres), dtype=bool)
    for i, c in enumerate(centres):
        # Use the outer quarters of each centered window to detect slow sliding
        # or turning. A separate within-window spread check catches out-and-back.
        cut = np.searchsorted(t, c + config.window_s*np.array([-.5, -.25, .25, .5]))
        a, b, d, e = cut
        if b-a < 3 or e-d < 3:
            continue
        left = mean_pose(poses[a:b], robust=True)[0]
        right = mean_pose(poses[d:e], robust=True)[0]
        dp, dr = pose_error(left, right)
        if dp > config.local_position_m or np.degrees(dr) > config.local_rotation_deg:
            continue
        anchor = mean_pose(poses[a:e], robust=True)[0]
        dp, dr = pose_error(anchor, poses[a:e])
        good[i] = (np.percentile(dp,95) <= config.holdout_position_m and
                   np.degrees(np.percentile(dr,95)) <= config.holdout_rotation_deg)
    return centres, good


def _validated_data(time_s, measured_relative, carry, visual_support, midpoint, cfg):
    if any(not np.isfinite(x) or x <= 0 for x in asdict(cfg).values()):
        raise ValueError("Prior thresholds and durations must be finite and positive")
    t = np.asarray(time_s, dtype=float)
    poses = np.asarray(measured_relative, dtype=float)
    mask = np.asarray(carry)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected a finite, strictly increasing FK time axis")
    if poses.shape != (len(t),4,4) or mask.shape != t.shape or mask.dtype != np.dtype(bool):
        raise ValueError("Expected measured right-in-left poses (N,4,4) and a boolean carrying mask")
    vision = np.zeros(len(t), dtype=int) if visual_support is None else np.asarray(visual_support)
    if vision.shape != t.shape or not np.isin(vision, [-1, 0, 1]).all():
        raise ValueError("Visual support must be -1, 0 or 1 per input frame")
    valid = np.isfinite(poses).all(axis=(1,2))
    r = poses[valid, :3,:3]
    valid[valid] = ((np.abs(r.transpose(0,2,1) @ r - np.eye(3)).max(axis=(1,2)) < 1e-5) &
                    (np.abs(np.linalg.det(r)-1.) < 1e-5) &
                    (np.abs(poses[valid,3] - [0.,0.,0.,1.]).max(axis=1) < 1e-5))
    if midpoint is not None:
        midpoint = np.asarray(midpoint, dtype=float)
        if midpoint.shape != (len(t),3):
            raise ValueError("Expected measured bilateral midpoint in a common frame, shape (N,3)")
        valid &= np.isfinite(midpoint).all(axis=1)
    return t, poses, mask, valid, vision


def estimate_priors(time_s, measured_relative, carry, visual_support=None, *, midpoint=None, config=None):
    """Estimate one measured relative transform per qualified stable subsegment.

    time_s must be strictly increasing. measured_relative is FK(left TCP)^-1
    @ FK(right TCP) with shape (N,4,4). carry is an aligned bool array from
    human/VLM stage labels. visual_support has -1=veto, 0=unknown, +1=visible
    stable bilateral grasp. A veto breaks a run; unknown never confirms contact.
    Optional midpoint (N,3) in one common frame checks transport excitation.

    Returns (segments, audit). Each accepted segment includes 'reference' as
    a numpy 4x4 matrix and start_s/end_s/ramp_s. The audit is JSON-compatible.
    """
    cfg = PriorSettings() if config is None else config
    t, poses, mask, valid, vision = _validated_data(time_s, measured_relative, carry, visual_support, midpoint, cfg)
    usable = mask & valid & (vision >= 0)
    audit = dict(settings=asdict(cfg), input_frames=len(t), carrying_frames=int(mask.sum()),
                 carrying_invalid_fk_frames=int((mask & ~valid).sum()),
                 carrying_visual_veto_frames=int((mask & (vision < 0)).sum()), runs=[], candidates=[])
    segments = []
    for run in _runs(np.flatnonzero(usable), t, cfg.max_gap_s):
        ts, ps = t[run], poses[run]
        centres, good = _local_plateaus(ts, ps, cfg)
        info = dict(start_s=float(ts[0]), end_s=float(ts[-1]), scanned_windows=len(good),
                    stable_windows=int(good.sum()), accepted_segments=0)
        audit['runs'].append(info)
        for ids in _runs(np.flatnonzero(good), centres, 1.5*cfg.window_stride_s):
            a = int(np.searchsorted(ts, centres[ids[0]]))
            b = int(np.searchsorted(ts, centres[ids[-1]], side='right'))
            if b <= a:
                continue
            # Only window centres provide evidence for this anchor. The caller
            # applies the chosen episode reference across the full carry.
            lo, hi = run[a], run[b-1]
            duration = t[hi] - t[lo]
            candidate = dict(start_s=float(t[lo]), end_s=float(t[hi]), samples=int(b-a),
                             visual_supported_fraction=float(np.mean(vision[lo:hi+1] > 0)))
            audit['candidates'].append(candidate)
            if duration < cfg.min_plateau_s:
                candidate['status'] = 'too_short'
                continue
            if midpoint is not None:
                xyz = midpoint[lo:hi+1]
                # Axis-wise 10th–90th percentile extent is robust to isolated
                # feedback spikes. Use the same common robot/world frame throughout.
                excursion = float(np.linalg.norm(np.percentile(xyz,90,axis=0)-np.percentile(xyz,10,axis=0)))
                candidate['midpoint_excursion_m'] = excursion
                if excursion < cfg.min_midpoint_motion_m and candidate['visual_supported_fraction'] < .5:
                    candidate['status'] = 'insufficient_motion_evidence'
                    continue
            elif candidate['visual_supported_fraction'] < .5:
                candidate['status'] = 'missing_motion_or_visual_evidence'
                continue
            ref, errors, ok = _worst_holdout(ts[a:b], ps[a:b], cfg)
            candidate['holdout_p95_mm_deg'] = errors
            if not ok:
                candidate['status'] = 'holdout_failed' if errors else 'insufficient_fold_samples'
                continue
            candidate.update(status='accepted',
                             evidence=('visually_corroborated' if candidate['visual_supported_fraction'] >= .5
                                       else 'relative_kinematics_and_stage'),
                             ramp_s=float(min(cfg.ramp_s, .25*duration)),
                             reference_right_in_left=ref.tolist())
            segments.append(dict(start_s=candidate['start_s'], end_s=candidate['end_s'],
                                 ramp_s=candidate['ramp_s'], reference=ref, evidence=candidate['evidence']))
            info['accepted_segments'] += 1
        if info['accepted_segments']:
            info['status'] = 'has_accepted_plateau'
        elif not len(centres):
            info['status'] = 'too_short_to_examine'
        elif not good.any():
            info['status'] = 'locally_changing_or_sparse'
        else:
            info['status'] = 'all_plateaus_rejected'
    audit['accepted_segments'] = len(segments)
    return segments, audit


def _subanchors(t, poses, midpoint, vision, candidate, settings):
    """Audit disjoint 2 s pieces of a locally steady plateau that drifts over its full length."""
    start, end = candidate['start_s'], candidate['end_s']
    proposals, audit = [], []
    for begin in np.arange(start, end, SUBANCHOR_S):
        lo = np.searchsorted(t, begin)
        hi = min(np.searchsorted(t, begin + SUBANCHOR_S), np.searchsorted(t, end, side='right'))
        if hi <= lo or t[hi - 1] - t[lo] < settings.min_plateau_s:
            continue
        local_t = t[lo:hi]
        positive = float(np.mean(vision[lo:hi] > 0))
        # The outer run is contiguous and passed every local stability window.
        # Recheck excitation and all four holdouts on the very samples used here.
        span = None
        if midpoint is not None:
            quantiles = np.percentile(midpoint[lo:hi], (10, 90), axis=0)
            span = float(np.linalg.norm(quantiles[1] - quantiles[0]))
        row = dict(start_s=float(local_t[0]), end_s=float(local_t[-1]),
                   parent_window_s=[start, end], midpoint_excursion_m=span,
                   visual_supported_fraction=positive)
        audit.append(row)
        if positive < .5 and (span is None or span < settings.min_midpoint_motion_m):
            row['status'] = 'insufficient_motion_evidence'
            continue
        ref, errors, ok = _worst_holdout(local_t, poses[lo:hi], settings)
        row.update(status='accepted' if ok else 'holdout_failed', holdout_p95_mm_deg=errors)
        if ok:
            proposals.append(dict(start_s=row['start_s'], end_s=row['end_s'], reference=ref,
                                  evidence=('visually_corroborated' if positive >= .5
                                            else 'relative_kinematics_and_stage'),
                                  anchor_source='locally_steady_subwindow'))
    return proposals, audit


def _execution_windows(t, runs, success, vision, midpoint, settings):
    """Yield observable placement or lift windows, in the preferred temporal order."""
    for run in reversed(runs) if success else runs:
        ts = t[run]
        # During placement the hands begin unloading. Scan backwards through
        # just this lower phase to exclude a loose or opening hand pair.
        if success:
            duration = min(SUBANCHOR_S, ts[-1] - ts[0])
            if duration < settings.window_s:
                continue
            last_start = ts[-1] - duration
            starts = np.append(np.arange(last_start, ts[0], -settings.window_stride_s), ts[0])
        else:
            duration = settings.min_plateau_s
            if ts[-1] - ts[0] < duration:
                continue
            last_start = ts[-1] - duration
            starts = np.append(np.arange(ts[0], last_start, settings.window_stride_s), last_start)
        for start in starts:
            window = run[(ts >= start-1e-9) & (ts <= start+duration+1e-9)]
            if len(window) < 16:
                continue
            if not success and np.mean(vision[window] > 0) < .5:
                if midpoint is None:
                    continue
                xyz = np.asarray(midpoint)[window]
                q10, q90 = np.percentile(xyz, (10, 90), axis=0)
                if np.linalg.norm(q90-q10) < settings.min_midpoint_motion_m:
                    continue
            yield window


def _execution_prior(t, poses, carry, visual_support, stages, outcome, midpoint, settings, *, prefer_lift=False):
    """Select one measured reference, ranking out-of-tolerance windows when necessary."""
    t, poses, carry, valid, vision = _validated_data(t, poses, carry, visual_support, midpoint, settings)
    support = np.zeros(len(t), dtype=bool)
    audit = dict(selection='none', outcome=outcome, fit_source='measured_joint_fk',
                 prior_frame='right_TCP_in_left_TCP', selected_anchor_indices=[], anchors=[],
                 reference_right_in_left=None, settings=asdict(settings), scored_windows=0)
    if outcome == 'unknown' and not prefer_lift:
        audit['reason'] = 'no_original_physical_verdict'
        return None, support, audit
    success = outcome == 'success' and not prefer_lift
    phase_name = 'lower' if success else 'lift'
    stages = np.asarray(stages)
    if stages.shape != t.shape:
        raise ValueError('Outcome-conditioned reference needs per-frame lift/lower stage labels')
    # An outage splits the FK evidence but does not delimit a separate semantic
    # attempt. A separately labelled release/regrasp does delimit an attempt.
    phase_ids = np.flatnonzero(stages == phase_name)
    if not phase_ids.size:
        audit['reason'] = 'no_labelled_' + phase_name
        return None, support, audit
    attempts = np.split(phase_ids, np.flatnonzero(np.diff(phase_ids) != 1) + 1)
    phase = attempts[-1] if success else attempts[0]
    begin, end = t[phase[0]] + settings.phase_margin_s, t[phase[-1]] - settings.phase_margin_s
    usable = carry & valid & (vision >= 0) & (t >= begin) & (t <= end)
    runs = _runs(phase[usable[phase]], t, settings.max_gap_s)

    limits = np.array([1000. * settings.holdout_position_m, settings.holdout_rotation_deg])
    best_score = np.inf
    selected = None
    for window in _execution_windows(t, runs, success, vision, midpoint, settings):
        reference, errors, ok = _worst_holdout(t[window], poses[window], settings)
        if not errors or not np.isfinite(errors).all():
            continue
        audit['scored_windows'] += 1
        worst = np.max(errors, axis=0)
        score = float(np.linalg.norm(worst / limits))
        # A passing window always wins. Exact ties between failed windows
        # retain the latest lower window (success) or earliest lift (failure).
        if ok or score < best_score:
            best_score = score
            selected = window, errors, worst, ok, reference
        if ok:
            break
    if selected is None:
        audit['reason'] = 'no_evaluable_' + phase_name + '_window'
        return None, support, audit

    window, errors, worst, passed, reference = selected
    weights = np.gradient(t[window])
    if success:
        # Average the placement pose over observed time (including SO(3)).
        weights[[0, -1]] *= .5
        reference = mean_pose(poses[window], weights=weights)[0]
    elif not passed:
        reference = mean_pose(poses[window], weights=weights, robust=True)[0]
    if passed:
        selection = 'successful_final_lower_mean' if success else 'failed_earliest_stable_lift'
    else:
        selection = 'lowest_error_' + phase_name
    if prefer_lift and passed:
        selection = 'earliest_stable_lift'
    support[window] = True
    anchor = dict(start_s=float(t[window[0]]), end_s=float(t[window[-1]]),
                  frames=int(len(window)), anchor_source=phase_name, holdout_passed=passed,
                  holdout_p95_mm_deg=errors, worst_p95_mm_deg=worst.tolist(),
                  normalized_l2_score=best_score, reference_right_in_left=reference.tolist())
    audit.update(selection=selection, anchors=[anchor], selected_anchor_indices=[0],
                 reference_right_in_left=reference.tolist())
    return reference, support, audit


def estimate_episode_prior(time_s, measured_relative, carry, visual_support=None, *,
                           midpoint=None, config=None, stages=None, outcome=None, prefer_lift=False):
    """Return (one 4x4 reference or None, support mask, JSON-compatible audit).

    measured_relative comes exclusively from FK of the observed joints. carry
    marks the usable lift, transfer and lower samples. The support mask selects
    the frames used to infer the reference; the caller applies that reference
    to the entire eligible carry, including intervening kinematic instability.

    A known original outcome uses only the final lower or first lift. For
    unlabelled external arrays, the fallback below uses only observed motion.
    Stable segments pass the local motion and four-block checks in
    estimate_priors. A locally steady run that drifts over its full duration
    gets one pass over disjoint two-second pieces with the same excitation,
    duration and holdout requirements. Compare every pair of accepted segment
    references in the measured left hand's frame. Pool their robust estimates with equal segment weight
    only when every pair agrees. A disagreement or an explicit visual veto
    separating two anchors selects the first supported grasp.
    """
    settings = PriorSettings() if config is None else config
    t = np.asarray(time_s, dtype=float)
    vision = np.zeros(len(t), dtype=int) if visual_support is None else np.asarray(visual_support)
    if outcome not in (None, 'success', 'failure', 'unknown'):
        raise ValueError('Expected original outcome success, failure or unknown')
    if outcome is not None or prefer_lift:
        return _execution_prior(t, measured_relative, carry, visual_support, stages, outcome, midpoint, settings,
                                prefer_lift=prefer_lift)
    segments, detector = estimate_priors(t, measured_relative, carry, visual_support,
                                         midpoint=midpoint, config=settings)
    retries = []
    for candidate in detector['candidates']:
        if candidate['status'] == 'holdout_failed':
            pieces, records = _subanchors(t, np.asarray(measured_relative), midpoint, vision,
                                          candidate, settings)
            segments.extend(pieces)
            retries.extend(records)
    segments.sort(key=lambda s: s['start_s'])
    anchors = [dict(anchor_source=s.get('anchor_source', 'stable_plateau'), start_s=s['start_s'], end_s=s['end_s'], evidence=s['evidence'],
                    reference_right_in_left=s['reference'].tolist()) for s in segments]
    support = np.zeros(len(t), dtype=bool)
    position_limit = settings.holdout_position_m
    angle_limit = settings.holdout_rotation_deg
    audit = dict(selection='none', reference_right_in_left=None, selected_anchor_indices=[],
                 anchors=anchors, pairwise_errors=[], detector=detector,
                 subanchor_duration_s=SUBANCHOR_S, subanchor_attempts=retries,
                 agreement_position_m=position_limit, agreement_rotation_deg=angle_limit,
                 fit_source='measured_joint_fk', prior_frame='right_TCP_in_left_TCP')
    if not segments:
        return None, support, audit

    comparisons = audit['pairwise_errors']
    for (i, first), (j, second) in combinations(enumerate(segments), 2):
        dp, dr = pose_error(first['reference'], second['reference'])
        angle = float(np.rad2deg(dr))
        between = (t > first['end_s']) & (t < second['start_s'])
        comparisons.append(dict(anchor_indices=[i, j], position_m=float(dp), rotation_deg=angle,
                                agree=bool(dp <= position_limit and angle <= angle_limit),
                                visual_veto_between=bool(np.any(vision[between] < 0))))

    selected = [0]
    reason = 'single_anchor'
    if comparisons:
        if any(not pair['agree'] for pair in comparisons):
            reason = 'earliest_on_disagreement'
        elif any(pair['visual_veto_between'] for pair in comparisons):
            reason = 'earliest_on_visual_break'
        else:
            selected = list(range(len(segments)))
            reason = 'agreeing_mean'
    for i in selected:
        support |= (t >= segments[i]['start_s']) & (t <= segments[i]['end_s'])
    if len(selected) == 1:
        ref = segments[selected[0]]['reference'].copy()
    else:
        # Each input is already time-weighted and robustly estimated within
        # its segment. A long later plateau gets the same vote as the first.
        ref, _ = mean_pose(np.stack([s['reference'] for s in segments]))
    audit.update(selection=reason, selected_anchor_indices=selected, reference_right_in_left=ref.tolist())
    return ref, support, audit
