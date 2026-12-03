"""Fit a phase-aware carry reference to recorded FK midpoints, in metres.

The straight horizontal corridor is a task prior for the unobstructed sort-box
scene. It is applied only to a complete, continuous lift/transfer/lower.
"""
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize

JERK_PENALTY_S6 = .09
ROBUST_RADIUS_M = .016


def smootherstep(x):
    x = np.clip(x, 0., 1.)
    return x**3 * (10. - 15.*x + 6.*x*x)


def _fit_coordinates(t, observations, breaks, monotone_axis, clearance):
    # Clamped cubics pass exactly through the two measured endpoints. Simple
    # interior knots preserve velocity and acceleration at phase transitions.
    knots = np.r_[np.repeat(t[0], 3), breaks, np.repeat(t[-1], 3)]
    basis = BSpline(knots, np.eye(len(knots)-4), 3)
    B = basis(t)
    jerk = basis.derivative(3)(.5*(breaks[1:]+breaks[:-1]))
    h = np.diff(t)
    duration_weights = .5*np.r_[h[0], h[:-1]+h[1:], h[-1]]
    gram_jerk = jerk.T @ (np.diff(breaks)[:, None]*jerk)
    # A short segment must not be made arbitrarily rigid by the seconds-based penalty.
    lam = min(JERK_PENALTY_S6, ((t[-1]-t[0])*.15)**6)
    weights = duration_weights.copy()
    y0, y1 = observations[[0, -1]]
    for _ in range(3):
        H = B.T @ (weights[:, None]*B) + lam*gram_jerk
        rhs = B.T @ (weights[:, None]*observations) - np.outer(H[:,0], y0) - np.outer(H[:,-1], y1)
        A, b = H[1:-1,1:-1], rhs[1:-1]
        c = np.linalg.solve(A, b)
        for j in range(c.shape[1]):
            if monotone_axis and j == 0:
                # The derivative of a cubic B-spline has nonnegative basis.
                # Ordered control points prevent reversals of transport progress.
                E = np.diff(np.eye(len(B[0])), axis=0)
                limits = -E[:,0]*y0[j] - E[:,-1]*y1[j]
            elif clearance is not None and j == c.shape[1]-1:
                check_t, floor = clearance
                E = basis(check_t)
                limits = floor - E[:,0]*y0[j] - E[:,-1]*y1[j]
            else:
                continue
            E = E[:,1:-1]
            if np.min(E @ c[:,j] - limits) < -1e-9:
                v = c[:, j]
                # The objective differs from the robust smoothing loss only by a constant.
                opt = minimize(lambda z: .5*(z-v) @ A @ (z-v), v,
                               jac=lambda z: A @ (z-v), method='SLSQP',
                               constraints=[dict(type='ineq', fun=lambda z: E @ z - limits, jac=lambda z: E)],
                               options=dict(ftol=1e-12, maxiter=150))
                if not opt.success or np.min(E @ opt.x-limits) < -1e-7:
                    raise ValueError('Measured carry reference constraints are infeasible: ' + opt.message)
                c[:,j] = opt.x
        prediction = B @ np.vstack((y0, c, y1))
        residual = np.linalg.norm(observations-prediction, axis=1)
        weights = duration_weights*np.minimum(1., ROBUST_RADIUS_M/np.maximum(residual, 1e-12))
    return prediction


def fit_measured_path(t, xyz, labels, *, complete_base_interval=True):
    """Return the complete fitted path and fit provenance."""
    stage_start = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1])+1]
    phases = labels[stage_start].tolist()
    complete = complete_base_interval and phases == ['lift','transfer','lower']
    # Use phase boundaries and additional knots roughly four seconds apart. The fit uses
    # the measured points and their actual time intervals, never a planner log.
    transitions = np.unique(np.r_[t[stage_start], t[-1]])
    pieces = [np.linspace(a,b,max(1,int(np.ceil((b-a)/4.)))+1)[:-1]
              for a,b in zip(transitions[:-1],transitions[1:])]
    breaks = np.r_[np.concatenate(pieces),t[-1]]
    xy_delta = xyz[-1,:2]-xyz[0,:2]
    distance = np.linalg.norm(xy_delta)
    corridor = complete and distance >= .12
    clearance = None
    if complete:
        transfer = np.flatnonzero(labels=='transfer')
        # Preserve transport height in the central 80% of the forward transit.
        # Heights near the takeoff/landing bends are excluded from this constraint.
        if len(transfer) >= 5:
            core = np.linspace(t[transfer[0]], t[transfer[-1]], 21)[2:-2]
            floor = float(np.percentile(xyz[transfer,2],15)-.006)
            clearance = (core, floor)
    if corridor:
        unit = xy_delta/distance
        coords = np.column_stack(((xyz[:,:2]-xyz[0,:2]) @ unit, xyz[:,2]))
        fit = _fit_coordinates(t, coords, breaks, True, clearance)
        reference = np.column_stack((xyz[0,:2]+fit[:,0,None]*unit, fit[:,1]))
    else:
        reference = _fit_coordinates(t, xyz, breaks, False, clearance)
    reference[[0,-1]] = xyz[[0,-1]]
    raw = np.linalg.norm(reference-xyz,axis=1)
    audit = dict(fit_kind='horizontal_chord_and_height' if corridor else 'free_xyz_spline',
                 phase_sequence=phases, knots_s=breaks.tolist(),
                 central_transfer_floor_m=clearance[1] if clearance is not None else None,
                 measured_to_reference_rms_mm=float(1000*np.sqrt(np.mean(raw**2))),
                 measured_to_reference_max_mm=float(1000*raw.max()))
    return reference, audit
