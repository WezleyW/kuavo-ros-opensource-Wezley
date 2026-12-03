"""Grade stable floor placement from the replay's live sort-box observer samples."""
import sys

import numpy as np

from ..repair.paths import WORKSPACE


VERIFY_SECONDS = 8.
DWELL_SECONDS = 1.5
PLACEMENT_PROTOCOL = 'flat_floor_v2'
REPLAY_PLACEMENT_PROTOCOL = 'flat_floor_allow_hand_contact_v3'
# TaskObserver publishes every 20 ms of simulation time. Do not count an
# interval across more than five missing observations as continuous support.
MAX_OBSERVATION_GAP_S = .12
BOX_HALF_SIZE = np.full(3, .15)


def _pose(body):
    mat = np.eye(4)
    mat[:3, :3] = np.asarray(body['R'], dtype=float).reshape(3, 3)
    mat[:3, 3] = np.asarray(body['p'], dtype=float).reshape(3)
    if not np.isfinite(mat).all():
        raise ValueError('Non-finite box or container pose')
    return mat


def score_placement(states, *, start_sim_time, verify_start_sim_time, end_sim_time):
    """Score fresh /auto_collect/state dictionaries, all clocks in new simulation seconds.

    Supply a sample from immediately before playback for the initial carton
    height. verify_start_sim_time is the start of final verification. Keep the
    final command active for up to eight seconds; a failure requires the full
    verification interval. All contact, motion, and geometry are read from
    these observations. Missing measurement coverage is reported as an error.
    """
    modules = str(WORKSPACE / 'src/kuavo_sim_scenarios/scripts')
    if modules not in sys.path:
        sys.path.insert(0, modules)
    from sort_box_planning import CAVITY_HALF_WIDTH_M, box_in_container_frame, rests_on_container_floor

    metrics = dict(placement_protocol=REPLAY_PLACEMENT_PROTOCOL, success=False, status='error', peak_lift_m=None, stable_seconds=0.)

    def verdict(status, reason):
        return dict(metrics, success=status == 'success', status=status, reason=reason)

    try:
        times = np.asarray([float(row['sim_time']) for row in states])
        endpoints = [start_sim_time, verify_start_sim_time, end_sim_time]
        if (not len(times) or not np.isfinite(times).all() or not np.isfinite(endpoints).all() or
                not start_sim_time <= verify_start_sim_time <= end_sim_time or np.any(np.diff(times) < 0)):
            return verdict('error', '缺少有效的新仿真状态或实时仿真时钟出现异常')
        # Prefer the last measurement at/before the first action. The observer
        # and the action publisher can start a frame apart.
        start = max(0, times.searchsorted(start_sim_time, side='right') - 1)
        stop = times.searchsorted(end_sim_time, side='right')
        if stop <= start or abs(times[start] - start_sim_time) > MAX_OBSERVATION_GAP_S:
            return verdict('error', '缺少开始回放时的箱体高度')
        if end_sim_time - times[stop - 1] > MAX_OBSERVATION_GAP_S:
            return verdict('error', '结束回放时实时箱体观测已中断')
        times = times[start:stop]
        states = states[start:stop]
        heights = np.asarray([row['bodies']['sort_box']['p'][2] for row in states], dtype=float)
        if not np.isfinite(heights).all():
            return verdict('error', '箱体高度观测含非有限值')
        initial = heights[0]
        metrics.update(initial_box_z_m=float(initial), peak_lift_m=float(heights.max() - initial))
        valid_since = previous = None
        limit = verify_start_sim_time + VERIFY_SECONDS
        in_window = np.flatnonzero((times >= verify_start_sim_time) & (times <= limit))
        if not in_window.size:
            return verdict('error', '回放结束后缺少新的落稳观测')
        window_gaps = np.diff(np.r_[verify_start_sim_time, times[in_window], min(end_sim_time, limit)])
        longest_gap = float(window_gaps.max())
        metrics.update(verify_samples=int(len(in_window)), max_verify_gap_s=longest_gap)

        for i in in_window:
            row, now = states[i], times[i]
            body = row['bodies']['sort_box']
            box = _pose(body)
            container = _pose(row['bodies']['sort_container'])
            velocity = np.asarray(body['velocity'], dtype=float).reshape(6)
            contacts = row['contacts']
            bottom_force = float(contacts['bottom'])
            if not np.isfinite(velocity).all() or not np.isfinite(bottom_force):
                return verdict('error', '落稳观测中的速度或盒底支撑力无效')
            placed = rests_on_container_floor(box, velocity, BOX_HALF_SIZE, container, bottom_force)
            if previous is not None and now - previous > MAX_OBSERVATION_GAP_S:
                valid_since = None
            if placed:
                if valid_since is None:
                    valid_since = now
                metrics['stable_seconds'] = max(metrics['stable_seconds'], float(now - valid_since))
            else:
                valid_since = None
            previous = now
            if metrics['stable_seconds'] > DWELL_SECONDS:
                return verdict('success', '箱子平放在盒底并连续稳定超过 1.5 秒')
        local = box_in_container_frame(box, BOX_HALF_SIZE, container)
        metrics.update(final_xy_clearance_m=float(CAVITY_HALF_WIDTH_M - np.abs(local[:, :2]).max()),
                       final_floor_height_m=float(local[:, 2].min()),
                       final_bottom_face_spread_m=float(np.ptp(np.sort(local[:, 2])[:4])),
                       final_angular_speed_rad_s=float(np.linalg.norm(velocity[:3])),
                       final_linear_speed_m_s=float(np.linalg.norm(velocity[3:])),
                       final_bottom_force_n=bottom_force)
        hand_forces = [contacts.get(side) for side in ('left', 'right')]
        if all(isinstance(force, (int, float)) and np.isfinite(force) for force in hand_forces):
            metrics['final_hand_force_n'] = sum(hand_forces)
        if end_sim_time + MAX_OBSERVATION_GAP_S < limit or longest_gap > MAX_OBSERVATION_GAP_S:
            return verdict('error', '8 秒落稳窗口的实时观测不完整')
        return verdict('task_failure',
                       '未能在盒内平放并连续稳定超过 1.5 秒。末帧盒内侧向余量 %.1f mm，'
                       '底面四角高度差 %.1f mm，盒底支撑 %.2f N'
                       % (1000 * metrics['final_xy_clearance_m'], 1000 * metrics['final_bottom_face_spread_m'],
                          bottom_force))
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return verdict('error', f'实时 MuJoCo 箱体观测格式错误：{exc}')
