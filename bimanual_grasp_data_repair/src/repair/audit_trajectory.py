"""Compare bimanual trajectories using recorded commands and kinematics only.

Run from the research root, with ROS Noetic sourced:
    python3 -m src.repair.audit_trajectory --baseline OLD_PILOT --candidate NEW_PILOT --output EXISTING_EXPERIMENT_DIR
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from .joint_ik import arm_fk
from .observed_commands import interpolate, torso_poses
from .topics import IK, IK_NAMES


STAGES = ('lift', 'transfer', 'lower')
VARIANTS = ('original', 'contact_trend', 'trajectory_trend')
BAND_HZ = (0.7, 3.0)
MAX_GAP_S = 0.1
TRIM_S = 0.75


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for buf in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(buf)
    return digest.hexdigest()


def same_original(a, b):
    if a.shape != b.shape:
        return False
    if a.dtype.kind == 'f':
        return np.all((a == b) | (np.isnan(a) & np.isnan(b)))
    return np.array_equal(a, b)


def native_waist(path, source):
    """Use the actual lower-body command, on the same timestamps as the arm reference."""
    import rosbag

    ns, q = [], []
    with rosbag.Bag(str(path)) as bag:
        for _, msg, _ in bag.read_messages([IK]):
            if list(msg.dof_names) != IK_NAMES:
                raise ValueError('Unsupported IK layout in ' + str(path))
            ns.append(msg.header.stamp.to_nsec())
            q.append(msg.q[3:21])
    ns = np.asarray(ns, dtype=np.int64)
    expected = np.rint(source['action_time_s'] * 1.0e9).astype(np.int64) + source['bag_start_ns']
    q = np.asarray(q)
    if not np.array_equal(ns, expected) or not same_original(q[:, 4:], source['action_q_original']):
        raise ValueError('Exported action array or timestamp differs from source bag')
    return q[:, :4]


def common_pose(positions, rotations, torso, t, carry):
    # The geometric midpoint of two rotations is the shortest-arc quaternion
    # midpoint. Fail rather than change branches silently in a future recording.
    left = Rotation.from_matrix(rotations[:, 0])
    relative = left.inv() * Rotation.from_matrix(rotations[:, 1])
    right_in_left = relative.as_rotvec()
    adjacent = carry[1:] & carry[:-1] & (np.diff(t) <= MAX_GAP_S)
    if np.max(np.linalg.norm(right_in_left[carry], axis=1)) >= np.pi - 0.01 or np.any(
        np.linalg.norm(np.diff(right_in_left, axis=0)[adjacent], axis=1) > np.pi
    ):
        raise ValueError('Opposed wrist orientations need an explicitly tracked midpoint branch')
    common = left * Rotation.from_rotvec(0.5 * right_in_left)
    base = Rotation.from_matrix(torso[:, :3, :3])
    return dict(
        midpoint=torso[:, :3, 3] + base.apply(positions.mean(axis=1)),
        rotation=base * common,
        left=base * left,
        right=base * Rotation.from_matrix(rotations[:, 1]),
        local_separation=common.inv().apply(positions[:, 1] - positions[:, 0]),
    )


def band_energy(t, labels, signals, valid, fs):
    """Band-pass uninterrupted carry signals, then split filtered frames by stage."""
    sos = butter(3, BAND_HZ, fs=fs, btype='bandpass', output='sos')
    ids = np.flatnonzero(valid & np.isin(labels, STAGES))
    runs = np.split(ids, np.flatnonzero((np.diff(ids) != 1) | (np.diff(t[ids]) > MAX_GAP_S)) + 1)
    samples = {phase: [] for phase in ('carry', *STAGES)}
    for run in runs:
        if len(run) < 3 or t[run[-1]] - t[run[0]] <= 2 * TRIM_S + 0.3:
            continue
        grid = np.arange(t[run[0]], t[run[-1]], 1 / fs)
        positions = np.column_stack([np.interp(grid, t[run], x) for x in signals['midpoint'][run].T]) * 1000.0
        charts = [positions]
        for key in ('rotation', 'left', 'right'):
            ori = signals[key][run]
            rotvec = (ori[0].inv() * ori).as_rotvec()
            if np.max(np.linalg.norm(rotvec, axis=1)) > np.pi - 0.1:
                raise ValueError('Orientation crosses the chart boundary in ' + key)
            charts.append(np.degrees(np.column_stack([np.interp(grid, t[run], x) for x in rotvec.T])))
        filtered = sosfiltfilt(sos, np.column_stack(charts), axis=0)
        energy = np.sum(filtered.reshape(len(grid), 4, 3) ** 2, axis=2)
        stage = labels[np.searchsorted(t, grid, side='right') - 1]
        core = (grid >= grid[0] + TRIM_S) & (grid <= grid[-1] - TRIM_S)
        for phase in samples:
            selected = core if phase == 'carry' else core & (stage == phase)
            if selected.any():
                samples[phase].append(energy[selected])
    names = ('midpoint_mm', 'common_orientation_deg', 'left_orientation_deg', 'right_orientation_deg')
    return {
        phase: dict(zip(names, np.sqrt(np.mean(np.concatenate(parts), axis=0))))
        for phase, parts in samples.items()
        if parts
    }


def path_travel(t, labels, signals, valid):
    """Integrated travel on adjacent valid samples, without spanning gaps."""
    steps = np.diff(signals['midpoint'], axis=0)
    angular = (signals['rotation'][:-1].inv() * signals['rotation'][1:]).magnitude()
    adjacent = valid[:-1] & valid[1:] & (np.diff(t) < MAX_GAP_S)
    distances, angles = np.linalg.norm(steps, axis=1), np.degrees(angular)
    totals = {}
    for phase in ('carry', *STAGES):
        mask = np.isin(labels, STAGES) if phase == 'carry' else labels == phase
        take = adjacent & mask[:-1] & mask[1:]
        totals[phase] = dict(
            midpoint_mm=float(1000 * distances[take].sum()), common_orientation_deg=float(angles[take].sum())
        )
    return totals


def changes(original, candidate, normal, t, labels, valid, carry, lower_mid):
    distances = 1000 * np.linalg.norm(candidate['midpoint'] - original['midpoint'], axis=1)
    angles = np.degrees((candidate['rotation'] * original['rotation'].inv()).magnitude())
    delta = candidate['local_separation'] - original['local_separation']
    signed_normal = 1000 * abs(delta @ normal)
    width = 1000 * abs(
        np.linalg.norm(candidate['local_separation'], axis=1)
        - np.linalg.norm(original['local_separation'], axis=1)
    )
    return dict(
        midpoint_max_mm=float(max(distances[carry])),
        midpoint_p95_mm=float(np.percentile(distances[carry], 95)),
        common_angle_max_deg=float(max(angles[carry])),
        common_angle_p95_deg=float(np.percentile(angles[carry], 95)),
        normal_gap_p95_mm=float(np.percentile(signed_normal[carry], 95)),
        normal_gap_max_mm=float(max(signed_normal[carry])),
        width_p95_mm=float(np.percentile(width[carry], 95)),
        late_lower_to_end_midpoint_max_mm=float(max(distances[valid & (t >= lower_mid)])),
        late_lower_to_end_common_angle_max_deg=float(max(angles[valid & (t >= lower_mid)])),
        release_onward_midpoint_max_mm=float(max(distances[valid & (t > t[labels == 'lower'][-1])])),
        release_onward_common_angle_max_deg=float(max(angles[valid & (t > t[labels == 'lower'][-1])])),
    )


def evaluate(baseline, candidate, make_plot):
    old_npz, new_npz = (p / 'train_actions.npz' for p in (baseline, candidate))
    with np.load(old_npz, allow_pickle=False) as old, np.load(new_npz, allow_pickle=False) as new:
        for key in (
            'bag_start_ns',
            'tcp_time_s',
            'action_time_s',
            'stage',
            'measured_time_s',
            'measured_q',
            'action_valid',
            'action_q_original',
            'tcp_position_original',
            'tcp_quaternion_xyzw_original',
            'tcp_valid',
            'camera_covered',
        ):
            if not same_original(old[key], new[key]):
                raise ValueError(f'Two variants do not have the same original {key}: {baseline.name}')
        source_hash = file_hash(baseline / 'episode.bag')
        if not (baseline / 'episode.bag').samefile(candidate / 'episode.bag') and source_hash != file_hash(
            candidate / 'episode.bag'
        ):
            raise ValueError('Source bag SHA-256 differs')
        report = json.loads((candidate / 'report.json').read_text())
        ref = np.asarray(report['kinematics']['prior']['reference_right_in_left'])
        normal = Rotation.from_rotvec(-0.5 * Rotation.from_matrix(ref[:3, :3]).as_rotvec()).apply(ref[:3, 3])
        normal /= np.linalg.norm(normal)
        t = old['tcp_time_s']
        phases = old['stage']
        lower = t[phases == 'lower']
        if any(not np.any(phases == phase) for phase in STAGES):
            raise ValueError('Trajectory audit needs native lift, transfer and lower labels')
        lower_mid = 0.5 * (lower[0] + lower[-1])
        waist, aligned = interpolate(old['measured_time_s'], old['measured_q'][:, :4], t)
        tcp_mask = aligned & old['tcp_valid'] & old['camera_covered']
        torso = torso_poses(waist)
        ik_t = old['action_time_s']
        ik_phases = phases[np.clip(np.searchsorted(t, ik_t, side='right') - 1, 0, len(t) - 1)]
        ik_waist = native_waist(baseline / 'episode.bag', old)
        ik_mask = old['action_valid'] & np.isfinite(ik_waist).all(axis=1) & (ik_t >= t[0]) & (ik_t <= t[-1])
        ik_torso = torso_poses(np.where(ik_mask[:, None], ik_waist, 0.0))
        record = dict(source_bag_sha256=source_hash)
        for name, time, labels, valid, fs in [
            ('tcp', t, phases, tcp_mask, 100),
            ('post_ik_fk', ik_t, ik_phases, ik_mask, 500),
        ]:
            tracks = {}
            carry = valid & np.isin(labels, STAGES)
            if not carry.any() or not np.any(valid & (time > time[labels == 'lower'][-1])):
                raise ValueError('Missing valid carry or post-placement samples for ' + name)
            for variant, d, suffix in zip(VARIANTS, (old, old, new), ('_original', '', '')):
                if name == 'tcp':
                    p = np.where(valid[:, None, None], d['tcp_position' + suffix], 0.0)
                    q = np.where(valid[:, None, None], d['tcp_quaternion_xyzw' + suffix], [0.0, 0.0, 0.0, 1.0])
                    if not np.isfinite(p).all() or not np.isfinite(q).all():
                        raise ValueError('Non-finite TCP at a timestamp marked valid')
                    rot = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
                    tracks[variant] = common_pose(p, rot, torso, time, carry)
                else:
                    fk = arm_fk(np.where(valid[:, None], d['action_q' + suffix], 0.0))
                    tracks[variant] = common_pose(fk[:, :, :3, 3], fk[:, :, :3, :3], ik_torso, time, carry)
            record[name] = dict(
                band_rms={v: band_energy(time, labels, tracks[v], valid, fs) for v in VARIANTS},
                travel={v: path_travel(time, labels, tracks[v], valid) for v in VARIANTS},
                edits={
                    v: changes(tracks['original'], tracks[v], normal, time, labels, valid, carry, lower_mid)
                    for v in VARIANTS[1:]
                },
            )
            if name == 'tcp' and make_plot:
                plot(
                    time[carry],
                    labels[carry],
                    {v: {k: x[carry] for k, x in tracks[v].items()} for v in VARIANTS},
                    baseline.name,
                    make_plot,
                )
    return record


def plot(t, stage, tracks, episode, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'original': '#55595f', 'contact_trend': '#d2a044', 'trajectory_trend': '#006ebb'}
    styles = {'original': '-', 'contact_trend': ':', 'trajectory_trend': '-'}
    base = tracks['original']
    start = base['rotation'][0].inv()
    fig, axes = plt.subplots(4, 2, figsize=(11, 8), sharex=True)
    time = t - t[0]
    for v, item in tracks.items():
        xyz = item['midpoint']
        rot = np.degrees((start * item['rotation']).as_rotvec())
        for i, axis in enumerate('XYZ'):
            axes[i, 0].plot(time, xyz[:, i], styles[v], color=colors[v], lw=1.2, label=v)
            axes[i, 1].plot(time, rot[:, i], styles[v], color=colors[v], lw=1.2)
            axes[i, 0].set_ylabel(axis + ' (m)')
            axes[i, 1].set_ylabel(axis + ' (deg)')
    new = tracks['trajectory_trend']
    axes[-1, 0].plot(
        time,
        1000 * np.linalg.norm(new['midpoint'] - base['midpoint'], axis=1),
        color=colors['trajectory_trend'],
    )
    axes[-1, 1].plot(
        time,
        np.degrees((new['rotation'] * base['rotation'].inv()).magnitude()),
        color=colors['trajectory_trend'],
    )
    axes[-1, 0].set_ylabel('New vs original (mm)')
    axes[-1, 1].set_ylabel('New vs original (deg)')
    for ax in axes.ravel():
        for phase, shade in zip(STAGES, ('#e4eef3', '#f7efe5', '#e7f0e7')):
            ticks = time[stage == phase]
            ax.axvspan(ticks[0], ticks[-1], color=shade, alpha=0.6, zorder=-2)
            if ax in axes[0]:
                ax.text(
                    0.5 * (ticks[0] + ticks[-1]),
                    1.02,
                    phase,
                    ha='center',
                    transform=ax.get_xaxis_transform(),
                    fontsize=9,
                )
        ax.grid(alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel('Time from start of lift (s)')
    fig.suptitle(episode + '   |   Commanded bimanual trajectory in base_link', y=0.99)
    axes[0, 0].set_title('TCP midpoint', pad=20)
    axes[0, 1].set_title('Common orientation relative to start (rotation vector)', pad=20)
    handles, _ = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        ['Original', 'Prior repair (overlaps original)', 'Trajectory repair'],
        loc='lower center',
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def median_tree(items):
    first = items[0]
    if isinstance(first, dict):
        return {k: median_tree([x[k] for x in items]) for k in first}
    return float(np.median(items))


def measured_trajectory(source, recordings):
    """Compare world-frame MuJoCo palm observations on the source episode clock."""
    import rosbag

    checkpoint = json.loads((source / 'initial_state.json').read_text())
    names = ('l_hand_base', 'r_hand_base')
    clock, sim, positions, rotations = [], [], [], []
    with rosbag.Bag(str(source / 'episode.bag')) as bag:
        for _, msg, _ in bag.read_messages(['/auto_collect/state']):
            state = json.loads(msg.data)
            clock.append(state['stamp'])
            sim.append(state['sim_time'])
            positions.append([state['bodies'][name]['p'] for name in names])
            rotations.append([state['bodies'][name]['R'] for name in names])
    if np.any(np.diff(clock) < 0.0) or np.any(np.diff(sim) <= 0.0):
        raise ValueError('Source physical clock is not monotone')
    with np.load(source / 'train_actions.npz') as d:
        labels = d['stage']
        label_times = np.interp(d['tcp_time_s'] + float(d['bag_start_ns']) * 1e-9, clock, sim)
    tracks = {'collection': (np.array(sim), np.asarray(positions), np.asarray(rotations).reshape(-1, 2, 3, 3))}
    proof = {}
    for variant in VARIANTS[1:]:
        result = json.loads((recordings / (variant + '.json')).read_text())
        boundary = result['initial_state']
        if not boundary['boundary_verified'] or boundary['physics_sha256'] != checkpoint['physics_sha256']:
            raise ValueError('Mismatch in paired physical initial state')
        offset = checkpoint['boundary_sim_s'] - result['action_start_sim_time']
        with np.load(recordings / (variant + '.npz'), allow_pickle=False) as d:
            if tuple(d['hand_order']) != names:
                raise ValueError('Unexpected order in measured palm recording')
            tracks[variant] = d['sim_time'] + offset, d['hand_position_world_m'], d['hand_orientation_world']
        proof[variant] = dict(
            physics_sha256=boundary['physics_sha256'],
            sim_clock_offset_s=offset,
            source_bag_sha256=result['input_sha256']['preparation_episode.bag'],
            replayed_bag_sha256=result['input_sha256']['episode_repaired.bag'],
        )
    raw_hash = file_hash(source / 'episode.bag')
    if any(p['source_bag_sha256'] != raw_hash for p in proof.values()):
        raise ValueError('Replays use different source recordings')
    flags = np.isin(labels, STAGES)
    phases = label_times[flags]
    rows = {}
    for variant, (t, p, rot) in tracks.items():
        if t[0] > phases[0] or t[-1] < phases[-1] or np.any(np.diff(t) <= 0.0):
            raise ValueError('Incomplete measured carry')
        index = np.clip(np.searchsorted(label_times, t, side='right') - 1, 0, len(labels) - 1)
        active = (t >= phases[0]) & (t <= phases[-1]) & np.isin(labels[index], STAGES)
        start = np.flatnonzero(active)[0]
        # The L/R palm body axes face opposite ways and cross the pi branch.
        # Align each palm at lift onset before taking their spatially shared rotation.
        aligned = np.stack([rot[:, side] @ rot[start, side].T for side in (0, 1)], axis=1)
        world = np.broadcast_to(np.eye(4), (len(t), 4, 4))
        times, stages = t[active], labels[index][active]
        valid = np.ones(len(times), dtype=bool)
        signals = common_pose(p[active], aligned[active], world[active], times, valid)
        rows[variant] = dict(
            samples=len(times),
            median_sample_hz=float(1.0 / np.median(np.diff(times))),
            largest_gap_s=float(np.max(np.diff(times))),
            band_rms=band_energy(times, stages, signals, valid, 50),
            travel=path_travel(times, stages, signals, valid),
        )
    return dict(
        episode=source.name,
        source_bag_sha256=raw_hash,
        paired_replay_proof=proof,
        method='World-frame palm body poses from /auto_collect/state at about 47 Hz. Convert replay simulation seconds to original simulation seconds by adding source boundary minus replay action_start_sim_time; assign original carry stage labels on this clock. For common angles take the geodesic midpoint of the L/R palm rotations relative to their own orientations at lift onset, avoiding their mirrored body axes. Same 0.7–3 Hz RMS procedure as the command audit, evaluated at 50 Hz.',
        scope='One paired episode; differences between original collection and fresh simulation include replay variability. Measured palm body poses are distinct from TCP commands and from joint-reference FK.',
        variants=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True, help='contact_trend batch directory')
    parser.add_argument('--candidate', type=Path, required=True, help='trajectory_trend batch directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot-round', default='round_0051')
    parser.add_argument(
        '--physical-round',
        metavar='GROUP/ROUND',
        help='Only audit measured palm observations saved in OUTPUT/physical/ROUND.',
    )
    args = parser.parse_args()
    rows = json.loads((args.candidate / 'manifest.json').read_text())['episodes']
    args.output.mkdir(parents=True, exist_ok=True)
    if args.physical_round:
        if args.physical_round not in {row['directory'] for row in rows}:
            parser.error('The requested physical round does not exist in the candidate batch')
        recorded = args.baseline / args.physical_round
        folder = args.output / 'physical' / recorded.name
        metrics = measured_trajectory(recorded, folder)
        (folder / 'measured_trajectory_metrics.json').write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + '\n'
        )
        return
    episodes = {}
    for row in rows:
        relative = Path(row['directory'])
        comparison_plot = (
            args.output / (relative.name + '_command_trajectory.png')
            if relative.name == args.plot_round
            else None
        )
        episodes[str(relative)] = evaluate(args.baseline / relative, args.candidate / relative, comparison_plot)
    result = dict(
        units='Positions in mm; angles in degrees. Edits use Euclidean translation and geodesic angle.',
        frame='base_link. TCP uses measured waist FK; post-IK uses four recorded waist commands and all 14 arm commands (original native command on its 500 Hz grid). All variants have an identical source bag, stage clock, original action arrays and body observations.',
        statistic='Root mean square vector magnitude in the 0.7–3 Hz band; third-order, forward/backward Butterworth filters on each continuous valid carry run at 100 Hz (TCP) or 500 Hz (post-IK). Exclude 0.75s at each run boundary, then group by phase. Rotation-vector chart starts at the beginning of each run. Summaries are medians of episode RMS values.',
        interpretation='Frequency-band energy measures faster motion. Intentional corrections can also lie in this band. These are commanded trajectories, not measured contact forces or the outcome of physical replay. Grip normal is a stable bilateral centreline proxy, expressed separately in each variant’s midpoint frame.',
        episodes=episodes,
        median={k: median_tree([r[k] for r in episodes.values()]) for k in ('tcp', 'post_ik_fk')},
    )
    (args.output / 'trajectory_metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
