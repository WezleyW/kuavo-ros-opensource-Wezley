"""Score executed bilateral TCP midpoints against an independently fitted episode reference.

Run with ROS Noetic sourced: python3 -m src.repair.audit_measured_path DATASET REPLAY_DIR
Both inputs are produced by repair and replay. No planner path or box ground truth is used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .audit_trajectory import file_hash, torso_poses
from .joint_ik import arm_fk
from .observed_commands import interpolate
from .topics import JOINTS


STAGES = ('lift', 'transfer', 'lower', 'carry')
HZ = 50.0
MAX_GAP_S = 0.10


class IntegrityError(ValueError):
    """Replay evidence belongs to a different bag, checkpoint or fitted reference."""


def read_collection(bag):
    import rosbag

    ros, sim, sensors, q = [], [], [], []
    with rosbag.Bag(str(bag)) as stream:
        for topic, message, _ in stream.read_messages([JOINTS, '/auto_collect/state']):
            if topic == JOINTS:
                sensors.append(message.header.stamp.to_nsec())
                q.append(message.joint_data.joint_q[:18])
            else:
                data = json.loads(message.data)
                ros.append(data['stamp'])
                sim.append(data['sim_time'])
    return np.asarray(ros), np.asarray(sim), np.asarray(sensors), np.asarray(q)


def measured_midpoint(q):
    arms = arm_fk(q[:, 4:])[:, :, :3, 3].mean(axis=1)
    torso = torso_poses(q[:, :4])
    return torso[:, :3, 3] + np.einsum('nij,nj->ni', torso[:, :3, :3], arms)


def on_action_clock(ros, sim, sensor_ns, joints, source_times, shift, *, project=measured_midpoint):
    """Map a common *source sim clock* into this recording's ROS sensor clock."""
    sim = np.asarray(sim) + shift
    ros = np.asarray(ros)
    if len(ros) != len(sim) or np.any(np.diff(ros) < 0) or np.any(np.diff(sim) < 0):
        raise ValueError('Nonmonotone physical clock')
    if len(sensor_ns) < 2 or len(joints) != len(sensor_ns) or joints.shape[1] != 18:
        raise ValueError('Expected 18 measured lower-body and arm angles for every sensor sample')
    unique = np.r_[np.diff(sim) > 0, True]
    sim, ros = sim[unique], ros[unique]
    ros_query = np.interp(source_times, sim, ros, left=np.nan, right=np.nan)
    idx = np.searchsorted(sim, source_times).clip(1, len(sim) - 1)
    if np.any(sim[idx] - sim[idx - 1] > MAX_GAP_S) or not np.all(np.isfinite(ros_query)):
        raise ValueError('Missing physical-clock coverage in transport')
    q, good = interpolate(sensor_ns * 1e-9, joints, ros_query)
    if not np.all(good):
        raise ValueError('Missing sensor coverage in transport')
    return project(q)


def runs(mask, time, max_gap=MAX_GAP_S):
    ids = np.flatnonzero(mask)
    return [
        g
        for g in np.split(ids, np.flatnonzero((np.diff(ids) != 1) | (np.diff(time[ids]) > max_gap)) + 1)
        if len(g) >= 2
    ]


def kinematics(path, t):
    """Travel at 3 Hz and vector acceleration at 3 and 1 Hz, on identical 50 Hz samples."""
    length = 0.0
    metrics = {}
    segments = runs(np.ones(len(t), dtype=bool), t, max_gap=1.5 / HZ)
    for cutoff, name in ((3.0, 'acceleration_rms_m_s2'), (1.0, 'acceleration_rms_1hz_m_s2')):
        filt = butter(3, cutoff, fs=HZ, output='sos')
        acceleration2, count = 0.0, 0
        for ids in segments:
            if len(ids) < 31:
                continue
            smoothed = sosfiltfilt(filt, path[ids], axis=0)
            if cutoff == 3.0:
                length += np.linalg.norm(np.diff(smoothed, axis=0), axis=1).sum()
            acc = np.diff(smoothed, n=2, axis=0)[6:-6] * HZ**2
            acceleration2 += np.sum(acc**2)
            count += len(acc)
        metrics[name] = float(np.sqrt(acceleration2 / count)) if count else None
    return dict(travel_mm=float(1000 * length), **metrics)


def score(t, p, target):
    delta = 1000 * (p - target)
    distance = np.linalg.norm(delta, axis=1)
    slow, geometric = [], []
    for ids in runs(np.ones(len(t), dtype=bool), t, max_gap=1.5 / HZ):
        if len(ids) > 30:
            slow.append(sosfiltfilt(butter(3, 0.7, fs=HZ, output='sos'), delta[ids], axis=0))
        # Keep the same local portion of the path, but allow small execution lag.
        # Shortest distance to a line segment removes along-path timing error.
        for ix in range(len(ids)):
            left, right = max(0, ix - 15), min(len(ids), ix + 16)
            seg = target[ids[left:right]]
            if len(seg) < 2:
                continue
            v = np.diff(seg, axis=0)
            off = p[ids[ix]] - seg[:-1]
            vv = np.sum(v * v, axis=1)
            alpha = np.divide(np.sum(v * off, axis=1), vv, where=vv > 1e-15, out=np.zeros_like(vv))
            geometric.append(1000 * np.min(np.linalg.norm(off - np.clip(alpha, 0.0, 1.0)[:, None] * v, axis=1)))
    physical = kinematics(p, t)
    nominal = kinematics(target, t)
    return dict(
        samples=len(t),
        tracking_rms_mm=float(np.sqrt(np.mean(distance**2))),
        tracking_p95_mm=float(np.percentile(distance, 95)),
        local_polyline_rms_mm=float(np.sqrt(np.mean(np.square(geometric)))) if geometric else None,
        below_0p7hz_error_rms_mm=(
            float(np.sqrt(np.mean(np.sum(np.concatenate(slow) ** 2, axis=1)))) if slow else None
        ),
        **physical,
        travel_minus_reference_mm=physical['travel_mm'] - nominal['travel_mm'],
    )


def load_replay(directory, source_hash, original_initial, expected_repair_hash=None):
    result = json.loads((directory / 'results.json').read_text())
    if result.get('status') not in ('success', 'task_failure'):
        raise ValueError(f"Replay unavailable: {result.get('status')}: {result.get('reason', '')}")
    keys = result.get('input_sha256', {})
    source_key = keys.get('episode.bag', keys.get('preparation_episode.bag'))
    if source_key != source_hash or (
        expected_repair_hash and keys.get('episode_repaired.bag') != expected_repair_hash
    ):
        raise IntegrityError(f'Wrong replay input in {directory}')
    initial = result.get('initial_state', {})
    if (
        not initial.get('boundary_verified')
        or not initial.get('physics_sha256')
        or initial['physics_sha256'] != original_initial.get('physics_sha256')
    ):
        raise IntegrityError(f'Mismatched initial state in {directory}')
    with np.load(directory / 'measured_joints.npz', allow_pickle=False) as d:
        sensor = tuple(d[k] for k in ('state_ros_s', 'state_sim_s', 'sensor_header_ns', 'joint_q'))
    return sensor, float(result['action_start_sim_time']), result['status']


def plot_example(path, t, stages, trajectories):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(
        3, 1, figsize=(10, 8.2), gridspec_kw={'height_ratios': [1.05, 1.05, 1.0]}, constrained_layout=True
    )
    info = {
        'collection': ('Collection | measured', '#858585', '-'),
        'original': ('Original replay | measured', '#b76622', '-.'),
        'trajectory_trend': ('Previous repair | measured', '#6f54a1', ':'),
        'measured_path': ('New repair | measured', '#0079aa', '-'),
        'reference': ('Fitted reference', '#b21e39', '--'),
    }
    order = [v for v in info if v in trajectories]
    for a, vertical, title in zip(axs[:2], (1, 2), ('XY | top view', 'XZ | side view')):
        for key in order:
            label, color, style = info[key]
            xy = trajectories[key] * 100
            a.plot(xy[:, 0], xy[:, vertical], label=label, color=color, ls=style, lw=1.5)
        ends = trajectories['reference'][[0, -1]] * 100
        for label, point, offset in zip(('Lift start', 'Lower end'), ends, ((4, 5), (-46, 5))):
            a.plot(point[0], point[vertical], 'o', color=info['reference'][1], ms=3)
            a.annotate(
                label, (point[0], point[vertical]), xytext=offset, textcoords='offset points', fontsize=8
            )
        a.set(xlabel='Base X (cm)', ylabel='Base ' + ('Y' if vertical == 1 else 'Z') + ' (cm)', title=title)
        a.set_aspect('equal', adjustable='datalim')
        a.grid(alpha=0.2)
    axs[0].legend(fontsize=8, loc='best', ncol=2)
    clock = t - t[0]
    for key in order:
        if key != 'reference':
            label, color, style = info[key]
            axs[2].plot(
                clock,
                1000 * np.linalg.norm(trajectories[key] - trajectories['reference'], axis=1),
                color=color,
                ls=style,
                lw=1.35,
            )
    for st, color in zip(('lift', 'transfer', 'lower'), ('#e0eff5', '#f4ede0', '#e2f1e5')):
        block = clock[stages == st]
        if len(block):
            axs[2].axvspan(block[0], block[-1], color=color, alpha=0.55, zorder=-2)
            axs[2].text(
                (block[0] + block[-1]) * 0.5,
                1.01,
                st,
                transform=axs[2].get_xaxis_transform(),
                ha='center',
                fontsize=9,
            )
    axs[2].set(xlabel='Simulation time from lift (s)', ylabel='Tracking error (mm)')
    axs[2].grid(alpha=0.2)
    fig.suptitle(path.stem.split('_measured')[0] + ' | FK of measured bilateral TCP midpoint')
    fig.savefig(path, dpi=155)
    plt.close(fig)


def plot_batch_xy(path, paths):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ncols = min(3, len(paths))
    nrows = (len(paths) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.4 * ncols, 2.0 * nrows + 1.0), squeeze=False, sharex=True, sharey=True
    )
    for ax, (episode, variants) in zip(axes.flat, paths.items()):
        for key, label, color, style in (
            ('collection', 'Collection | measured', '#747474', '-'),
            ('measured_path', 'New repair | measured', '#0879ac', '-'),
            ('reference', 'Fitted reference', '#b21e39', '--'),
        ):
            cm = variants[key] * 100.0
            ax.plot(cm[:, 0], cm[:, 1], color=color, ls=style, lw=1.45, label=label)
        ax.set_title(episode, fontsize=10)
        ax.grid(alpha=0.22)
        ax.set_aspect('equal', adjustable='box')
    for ax in list(axes.flat)[len(paths) :]:
        ax.set_visible(False)
    fig.text(0.5, 0.08, 'Base X (cm)', ha='center')
    fig.text(0.02, 0.52, 'Base Y (cm)', ha='center', rotation='vertical')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc='lower center', frameon=False)
    fig.suptitle('Actual bilateral TCP midpoint | top view at the same physical scale')
    fig.tight_layout(rect=(0.05, 0.12, 1.0, 0.94))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def audit_round(dataset, replay, key, example, top_views=None, landing_alignment=False):
    case = dataset / key
    with np.load(case / 'train_actions.npz', allow_pickle=False) as d:
        required = (
            'path_valid',
            'path_time_s',
            'path_measured_xyz_m',
            'path_reference_xyz_m',
            'path_tracking_weight',
        )
        missing = [field for field in required if field not in d]
        if missing or not np.any(d['path_valid']):
            raise ValueError(
                f"No fitted reference exported for this round. Missing fields: {', '.join(missing)}"
            )
        repair = json.loads((case / 'report.json').read_text())
        accepted = next(
            (a for a in reversed(repair.get('native_fit_attempts', ())) if a['status'] == 'accepted'), None
        )
        boundary = json.loads((case / 'initial_state.json').read_text())
        collection = read_collection(case / 'episode.bag')
        ros, sim, sensor_ns, measured = collection
        tt = d['path_time_s']
        path = d['path_reference_xyz_m']
        labels = d['stage']
        weights = d['path_tracking_weight']
        if 'path_tracking_xy_weight' in d:
            weights = np.minimum(weights, d['path_tracking_xy_weight'])
        origin = int(d['bag_start_ns'])
        valid = d['path_valid'] & np.isin(labels, STAGES)
        if landing_alignment:
            alternate = replay / 'physical' / key / 'landing_alignment_input'
            with np.load(alternate / 'train_actions.npz', allow_pickle=False) as alternate_actions:
                for field in ('path_time_s', 'path_valid', 'path_reference_xyz_m'):
                    if not np.array_equal(d[field], alternate_actions[field], equal_nan=True):
                        raise IntegrityError(
                            f'The supplementary trial changed the fitted reference: {key}/{field}'
                        )
        if not np.array_equal(tt, d['tcp_time_s']) or not valid.any():
            raise ValueError('Expected a fitted path on the TCP clock')
        # Check the fitter used real measured joints; scores below still read the bag separately.
        q, ok = interpolate((sensor_ns - origin) * 1e-9, measured, tt[valid])
        if not np.all(ok) or np.max(np.abs(measured_midpoint(q) - d['path_measured_xyz_m'][valid])) > 1e-7:
            raise IntegrityError('Exported measured path differs from original sensor FK')
        shot = tt + origin * 1e-9
        rt = np.interp(shot, ros, sim, left=np.nan, right=np.nan)
        if not np.isfinite(rt[valid]).all() or np.any(np.diff(rt[valid]) <= 0):
            raise ValueError('TCP clock is not covered by original simulation timestamps')
        ts, targets, phase, blend = [], [], [], []
        for idx in runs(valid, tt):
            grid = np.arange(rt[idx[0]], rt[idx[-1]], 1.0 / HZ)
            if len(grid) < 2:
                continue
            ts.append(grid)
            targets.append(np.column_stack([np.interp(grid, rt[idx], x) for x in path[idx].T]))
            indices = idx[np.searchsorted(rt[idx], grid, side='right') - 1]
            phase.append(labels[indices])
            blend.append(np.interp(grid, rt[idx], weights[idx]))
    if not ts:
        raise ValueError('No continuously sampled fitted interval')
    t = np.concatenate(ts)
    target = np.concatenate(targets)
    stage = np.concatenate(phase)
    weight = np.concatenate(blend)
    if not np.isfinite(target).all():
        raise ValueError('Non-finite fitted path')
    paths = {'collection': on_action_clock(*collection, t, 0.0), 'reference': target}
    status = {}
    variants = {'measured_path': replay / key / 'repaired'}
    raw_hash = file_hash(case / 'episode.bag')
    if landing_alignment:
        variants['landing_alignment'] = replay / 'physical' / key / 'landing_alignment'
    for name in ('original', 'trajectory_trend'):
        extra = replay / 'physical' / key / name
        if (extra / 'measured_joints.npz').is_file():
            variants[name] = extra
    for name, directory in variants.items():
        expected = file_hash(case / 'episode_repaired.bag') if name == 'measured_path' else None
        if name == 'landing_alignment':
            expected = file_hash(alternate / 'episode_repaired.bag')
        sensors, start, status[name] = load_replay(directory, raw_hash, boundary, expected)
        paths[name] = on_action_clock(*sensors, t, boundary['boundary_sim_s'] - start)
    scopes = {'all': np.ones(len(t), bool), 'active_weight_over_half': weight > 0.5}
    scopes.update({name: stage == name for name in STAGES if (stage == name).any()})
    output = {}
    for key_scope, mask in scopes.items():
        if mask.any():
            output[key_scope] = {v: score(t[mask], p[mask], target[mask]) for v, p in paths.items()}
    if example:
        plot_example(replay / (case.name + '_measured_midpoint.png'), t, stage, paths)
    if top_views is not None:
        top_views[case.name] = {
            name: paths[name][:, :2] for name in ('collection', 'reference', 'measured_path')
        }
    return dict(
        source_bag_sha256=raw_hash,
        physics_sha256=boundary['physics_sha256'],
        accepted_shared_gain=accepted.get('shared_gain') if accepted else None,
        placement=status,
        source_boundary_sim_s=boundary['boundary_sim_s'],
        metrics=output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('replay', type=Path)
    parser.add_argument('--example', default='round_0028')
    parser.add_argument(
        '--landing-alignment',
        action='store_true',
        help='Audit the fixed supplementary variant on physically failed primary trials only',
    )
    args = parser.parse_args()
    manifest = json.loads((args.dataset / 'manifest.json').read_text())
    episodes, top_views, unavailable, rejected = {}, {}, {}, {}
    for row in manifest['episodes']:
        key = Path(row['directory'])
        try:
            result = json.loads((args.replay / key / 'repaired' / 'results.json').read_text())
            if result.get('status') not in ('success', 'task_failure'):
                raise ValueError(f"Replay unavailable: {result.get('status')}: {result.get('reason', '')}")
            if args.landing_alignment and result['status'] != 'task_failure':
                unavailable[str(key)] = 'Outside supplementary selection (primary succeeded)'
                continue
            episodes[str(key)] = audit_round(
                args.dataset,
                args.replay,
                key,
                not args.landing_alignment and key.name == args.example,
                None if args.landing_alignment else top_views,
                args.landing_alignment,
            )
        except IntegrityError as error:
            rejected[str(key)] = str(error)
        except (FileNotFoundError, KeyError, ValueError) as error:
            unavailable[str(key)] = str(error)
    figures = []
    if any(Path(key).name == args.example for key in episodes) and not args.landing_alignment:
        figures.append(args.example + '_measured_midpoint.png')
    names = list(top_views)
    for i in range(0, len(names), 12):
        suffix = f'_{i // 12 + 1:02d}' if len(names) > 12 else ''
        filename = f'measured_midpoints_xy{suffix}.png'
        plot_batch_xy(args.replay / filename, {key: top_views[key] for key in names[i : i + 12]})
        figures.append(filename)
    methods = ('collection', 'measured_path', 'reference')
    if args.landing_alignment:
        methods += ('landing_alignment',)
    summary = {}
    for scope in sorted(set().union(*(x['metrics'] for x in episodes.values()))):
        per = [x['metrics'][scope] for x in episodes.values() if scope in x['metrics']]
        summary[scope] = {
            method: {
                k: float(np.median([r[method][k] for r in per if r[method][k] is not None]))
                for k in per[0][method]
                if k != 'samples' and all(r[method][k] is not None for r in per)
            }
            for method in methods
        }
        summary[scope]['repaired_closer_count'] = sum(
            r['measured_path']['tracking_rms_mm'] < r['collection']['tracking_rms_mm'] for r in per
        )
        if args.landing_alignment:
            summary[scope]['alignment_closer_than_primary_count'] = sum(
                r['landing_alignment']['tracking_rms_mm'] < r['measured_path']['tracking_rms_mm'] for r in per
            )
    report = dict(
        selection=(
            'Supplementary sample consists only of primary physical placement failures. Do not combine '
            'the two sets of attempts into a policy success rate.'
            if args.landing_alignment
            else 'All pilot rounds; includes both physical successes and failures.'
        ),
        frame='base_link, midpoint of left/right controller TCP; FK of /sensors_data_raw measured 4 lower + 14 arm joints for collection and replay.',
        reference='Fitted solely from the measured original episode. The hidden clean planned trajectory is unavailable.',
        clock='Uniform 50 Hz source simulation time. Map through source /auto_collect/state ROS-sim clocks and replay action_start_sim_time to restored source checkpoint. No temporal warp.',
        metrics='Tracking distance RMS/P95 use time-matched XYZ; local_polyline_rms allows +/-0.30s. Below-0.7Hz error isolates slow residual including timing differences. Travel uses a zero-phase 3Hz low-pass. Acceleration uses a central second difference on the same 50Hz samples with the same 6-sample boundary trim, reported separately after 3Hz (primary) and 1Hz low-pass. All summaries take the median across episodes. Whole-carry and phase metrics always include terminal withdrawal of tracking. The optional active window requires both XY and Z tracking weights of the input dataset to exceed 0.5.',
        medians=summary,
        counts=dict(
            manifest=len(manifest['episodes']),
            evaluated=len(episodes),
            not_evaluated=len(unavailable),
            rejected_integrity=len(rejected),
        ),
        not_evaluated=unavailable,
        rejected_integrity=rejected,
        figures=figures,
        episodes=episodes,
    )
    dest = args.replay / (
        'landing_alignment_metrics.json' if args.landing_alignment else 'measured_path_metrics.json'
    )
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(dest)
    if rejected:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
