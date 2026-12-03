"""Smooth both the native wrist target and the executed joint reference over time."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation, Slerp

from .joint_ik import arm_fk
from .midpoint_path import smootherstep


# Distinct time scales for the old IK tracking bias and for the arm dynamics.
BIAS_SIGMA_S = .90
JOINT_SIGMA_S = .26


def _low_band_spline(t, values, sigma):
    """Time-weighted Gaussian averages as control points of a positive cubic basis."""
    intervals = max(2, int(np.ceil((t[-1]-t[0]) / (sigma*.7))))
    breaks = np.linspace(t[0], t[-1], intervals+1)
    knots = np.r_[np.repeat(t[0], 3), breaks, np.repeat(t[-1], 3)]
    centres = (knots[1:-3]+knots[2:-2]+knots[3:-1])/3
    dt = np.gradient(t)
    coefficients = []
    for centre in centres:
        left, right = np.searchsorted(t, [centre-4*sigma, centre+4*sigma], side='left')
        weights = dt[left:right]*np.exp(-.5*((t[left:right]-centre)/sigma)**2)
        coefficients.append(np.average(values[left:right], axis=0, weights=weights))
    return BSpline(knots, np.asarray(coefficients), 3, extrapolate=False)


def _join_weights(t):
    """Quintic blend to the native source, with analytic first/second derivatives."""
    ramp = min(.85, (t[-1]-t[0])*.25)
    left, right = t-t[0], t[-1]-t
    u = np.minimum(np.minimum(left, right)/ramp, 1.)
    w = u**3*(10.-15.*u+6.*u*u)
    dw = 30.*u**2*(1.-u)**2*np.where(left <= right, 1., -1.)/ramp
    ddw = 60.*u*(1.-u)*(1.-2.*u)/ramp**2
    return w[:,None], dw[:,None], ddw[:,None]


def native_wrist_targets(t, q, dp, dr, tcp_t, tcp_position, tcp_quaternion, landing_windows=()):
    """Apply the repaired TCP pose with only the slow part of the native IK bias.

    A raw pre-IK target can lie several cm inside the object. Preserve the
    low-bandwidth FK-minus-TCP bias rather than imposing the unreachable pose
    or copying the original IK's high-frequency tracking error into the goal.
    """
    fk = arm_fk(q)
    w = _join_weights(t)[0]
    position, rotation = np.empty_like(dp), np.empty_like(dr)
    for hand in range(2):
        raw_p = np.column_stack([np.interp(t, tcp_t, v) for v in tcp_position[:, hand].T])
        error = fk[:, hand, :3, 3]-raw_p
        slow = _low_band_spline(t, error, BIAS_SIGMA_S)(t)
        raw_r = Slerp(tcp_t, Rotation.from_quat(tcp_quaternion[:,hand]))(np.clip(t, tcp_t[0], tcp_t[-1]))
        fk_r = Rotation.from_matrix(fk[:,hand,:3,:3])
        bias = raw_r.inv()*fk_r
        # Continuous quaternion lift to filter wrist rotations near the pi cut.
        quat = bias.as_quat()
        signs = np.where(np.sum(quat[1:]*quat[:-1], axis=1)<0, -1., 1.)
        quat *= np.r_[1., np.cumprod(signs)][:,None]
        smooth = Rotation.from_quat(_low_band_spline(t, quat, BIAS_SIGMA_S)(t))
        repaired_r = Rotation.from_rotvec(dr[:,hand]) * raw_r
        for approach, lock, landed, end in landing_windows:
            if t[-1] < approach or t[0] > end:
                continue
            anchor = min(np.searchsorted(t, landed), len(t)-1)
            weight = smootherstep((t-approach)/(lock-approach)) if lock > approach else (t >= lock).astype(float)
            if end > landed:
                weight *= smootherstep((end-t)/(end-landed))
            else:
                weight *= t <= landed
            # A fixed wrist-local tracking bias gives a fixed base-frame bias as the
            # torso moves under the held wrist. Preserve the offset at release.
            held = repaired_r.apply(repaired_r[anchor].inv().apply(slow[anchor]))
            slow += weight[:,None]*(held-slow)
            smooth = smooth * Rotation.from_rotvec(weight[:,None]*(smooth.inv()*smooth[anchor]).as_rotvec())
        position[:, hand] = dp[:, hand]+w*(slow-error)
        residual = Rotation.from_rotvec(w*(bias.inv()*smooth).as_rotvec())
        goal = Rotation.from_rotvec(dr[:,hand])*fk_r*residual
        rotation[:,hand] = (goal*fk_r.inv()).as_rotvec()
    return position, rotation


def smooth_native_path(t, q, solved, lower, upper, dynamics, vmax, *, sigma_s=JOINT_SIGMA_S):
    """Fit absolute q(t), blending the source q/dq/ddq only at the two boundaries."""
    path = _low_band_spline(t, solved, sigma_s)
    value, speed, accel = (path(t, nu=i) for i in range(3))
    w, dw, ddw = _join_weights(t)
    if dynamics is None:
        v = np.gradient(q, t, axis=0)
        a = np.gradient(v, t, axis=0)
    else:
        v, a, max_a = dynamics
    delta = value-q
    offset = w*delta
    dv = w*(speed-v)+dw*delta
    da = w*(accel-a)+2.*dw*(speed-v)+ddw*delta
    if not np.isfinite([offset, dv, da]).all():
        raise ValueError('Nonfinite strong smoothing correction')
    if np.any(q+offset < lower-1e-8) or np.any(q+offset > upper+1e-8):
        raise ValueError('Smooth absolute joint path exceeds position margins')
    if dynamics is not None:
        if np.any(np.abs(v+dv)>np.maximum(np.abs(v),vmax)+1e-8):
            raise ValueError('Smooth absolute joint path exceeds the native rate envelope')
        if np.any(np.abs(a+da)>np.maximum(np.abs(a),max_a)+1e-8):
            raise ValueError('Smooth absolute joint path exceeds the native acceleration envelope')
    return offset, dv, da
