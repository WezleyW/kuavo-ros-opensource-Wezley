"""Read back the written TCP and native IK labels and evaluate the current contact repair across transport stages.

Run with python3 -m src.repair.audit_episode_prior RESULTS for a paired archive.
Pass ORIGINAL RESULTS to compare with an external collection or audit older repair results.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np
import rosbag
from scipy.spatial.transform import Rotation

from .topics import ACTION_SLICES, IK, TCP, JOINTS
from .paths import repair_source_digest
from .observed_commands import quest_alignment
from .observed_stages import TRANSPORT_STAGES, annotated_stages, collector_stages
from .joint_bag import by_time_topic


def verify_observations(source, result):
    """Byte-compare observations, excluding native commands and their training topics."""
    counts = Counter()
    with rosbag.Bag(str(source)) as original, rosbag.Bag(str(result)) as edited:
        topics = list(original.get_type_and_topic_info().topics.keys() - {TCP, IK} - ACTION_SLICES.keys())
        if not topics:
            return {}
        def packets(stream):
            return by_time_topic(stream.read_messages(topics, raw=True, return_connection_header=True))
        for old, new in zip_longest(packets(original), packets(edited)):
            if old is None or new is None:
                raise ValueError('Observation packet counts differ')
            old_topic, old_raw, old_stamp, old_hdr = old
            new_topic, new_raw, new_stamp, new_hdr = new
            if (old_topic, old_stamp, old_hdr, old_raw[:3]) != (new_topic, new_stamp, new_hdr, new_raw[:3]):
                raise ValueError(f'Original {old_topic} packet changed at {old_stamp}')
            counts[old_topic] += 1
    return dict(sorted(counts.items()))


def read_actions(path, include_feedback):
    topics = [TCP, IK, JOINTS] if include_feedback else [TCP, IK]
    stamps = {topic: [] for topic in topics}
    pos, quat, arm, measured, active = [], [], [], [], []
    with rosbag.Bag(str(path)) as bag:
        origin = min(index.time.to_nsec() for entries in bag._connection_indexes.values() for index in entries[:1])
        for topic, msg, _ in bag.read_messages(topics):
            stamps[topic].append(msg.header.stamp.to_nsec())
            if topic == JOINTS:
                measured.append(msg.joint_data.joint_q[:18])
            elif topic == IK:
                arm.append(msg.q[7:21])
                active.append(msg.valid and msg.takeover_active and not msg.safety_braking)
            else:
                hands = [msg.left_tcp_pose, msg.right_tcp_pose]
                pos.append([[p.position.x, p.position.y, p.position.z] for p in hands])
                quat.append([[p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in hands])
    return dict(origin=origin, stamps={topic: np.asarray(ns, dtype=np.int64) for topic, ns in stamps.items()},
                position=np.asarray(pos), quaternion=np.asarray(quat), joint=np.asarray(arm),
                measured=np.asarray(measured), active=np.asarray(active, dtype=bool))


def stats(pos, quat, target, mask):
    if not mask.any() or target is None:
        return None
    left, right = (Rotation.from_quat(quat[mask, i]) for i in range(2))
    local = left.inv().apply(pos[mask, 1] - pos[mask, 0])
    relative = left.inv() * right
    error_deg = np.degrees((Rotation.from_matrix(target[:3, :3]).inv() * relative).magnitude())
    spread_deg = np.degrees((relative.mean().inv() * relative).magnitude())
    return dict(position_error_mm=float(1000 * np.sqrt(np.mean(np.sum((local - target[:3, 3])**2, axis=1)))),
                orientation_error_deg=float(np.sqrt(np.mean(error_deg**2))),
                position_spread_mm=float(1000 * np.sqrt(np.mean(np.sum((local - local.mean(axis=0))**2, axis=1)))),
                orientation_spread_deg=float(np.sqrt(np.mean(spread_deg**2))))


def audit(job):
    source, destination, group, name = job
    report = json.loads((destination / 'report.json').read_text())
    repaired_bag = destination / report.get('repaired_bag', 'episode.bag')
    kinematics = report['kinematics']
    target = kinematics.get('command_reference_right_in_left')
    if target is not None:
        target = np.asarray(target)
    before = read_actions(source, include_feedback=True)
    after = read_actions(repaired_bag, include_feedback=False)
    origin = before['origin']
    if origin != report['bag_start_ns'] or origin != after['origin']:
        raise ValueError(f'Bag time origin mismatch in {name}')
    for topic in (TCP, IK):
        if not np.array_equal(before['stamps'][topic], after['stamps'][topic]):
            raise ValueError(f'Header clock mismatch on {topic} in {name}')
    t, joint_t = ((before['stamps'][topic] - origin) * 1e-9 for topic in (TCP, IK))
    if report['stage_source'] == 'collector_stage_string_only':
        labels, joint_labels = (collector_stages(source, axis, origin) for axis in (t, joint_t))
    else:
        annotation = json.loads((destination / report['stage_source']).read_text())
        labels, joint_labels = (annotated_stages(axis, annotation) for axis in (t, joint_t))
    carry = np.isin(labels, TRANSPORT_STAGES)
    joint_carry = np.isin(joint_labels, TRANSPORT_STAGES)
    for row in (before, after):
        row['position'] += quest_alignment(report['mapper_shoulder'])
    valid_quat = np.ones(t.shape, dtype=bool)
    rotated_hands = []
    for hand in range(2):
        original, revised = (row['quaternion'][:, hand] for row in (before, after))
        valid = np.isfinite(original).all(axis=1) & (np.linalg.norm(original, axis=1) > 1e-10)
        if not np.array_equal(original[~valid], revised[~valid], equal_nan=True):
            raise ValueError(f'Edited invalid original quaternion in {name}')
        difference = np.zeros(len(t), dtype=float)
        difference[valid] = (Rotation.from_quat(original[valid]).inv() * Rotation.from_quat(revised[valid])).magnitude()
        rotated_hands.append(difference > 1e-12)
        valid_quat &= valid
    edited_r = np.any(rotated_hands, axis=0)
    delta_pos = after['position'] - before['position']
    edited_p = np.max(np.linalg.norm(delta_pos, axis=2), axis=1) > 1e-12
    edited_j = np.max(np.abs(after['joint'] - before['joint']), axis=1) > 1e-12
    if np.any((edited_p | edited_r) & ~carry) or np.any(edited_j & ~joint_carry):
        raise ValueError(f'Found a change outside labelled transport in {name}')
    with np.load(destination / 'train_actions.npz') as saved:
        for source_key, export_key in [('position', 'tcp_position'), ('quaternion', 'tcp_quaternion_xyzw'), ('joint', 'action_q')]:
            for row, suffix in ((before, '_original'), (after, '')):
                np.testing.assert_allclose(row[source_key], saved[export_key + suffix], atol=2e-12, rtol=0)
        np.testing.assert_array_equal(before['measured'], saved['measured_q'])
        if 'action_valid' in saved:
            np.testing.assert_array_equal(before['active'], saved['action_valid'])
        np.testing.assert_array_equal(labels, saved['stage'])
    finite = valid_quat & np.isfinite(before['position']).all(axis=(1, 2)) & np.isfinite(after['position']).all(axis=(1, 2))

    def scope(mask, joint_mask):
        return dict(tcp_samples=int(mask.sum()), joint_samples=int(joint_mask.sum()),
                    positions_edited=int(edited_p[mask].sum()), orientations_edited=int(edited_r[mask].sum()),
                    joints_edited=int(edited_j[joint_mask].sum()),
                    before=stats(before['position'], before['quaternion'], target, mask & finite),
                    after=stats(after['position'], after['quaternion'], target, mask & finite))

    core = np.zeros(len(t), dtype=bool)
    joint_core = np.zeros(len(joint_t), dtype=bool)
    for span in kinematics['command_segments']:
        lo = span['start_s'] + span['ramp_s']
        hi = span['end_s'] - span['ramp_s']
        core |= (t >= lo) & (t <= hi)
        joint_core |= (joint_t >= lo) & (joint_t <= hi)
    phases = {'full': scope(carry, joint_carry), 'core': scope(carry & core, joint_carry & joint_core)}
    phases.update((s, scope(labels == s, joint_labels == s)) for s in TRANSPORT_STAGES if (labels == s).any())
    outside = dict(tcp_samples=int((~carry).sum()), joint_samples=int((~joint_carry).sum()),
                   positions_edited=int(edited_p[~carry].sum()), orientations_edited=int(edited_r[~carry].sum()),
                   joints_edited=int(edited_j[~joint_carry].sum()), before=None, after=None)
    phases['outside_transport'] = outside
    return dict(group=group, episode=name, prior_selection=kinematics['prior']['selection'], status=report['status'],
                max_midpoint_edit_mm=float(1000 * np.nanmax(np.linalg.norm(delta_pos.mean(axis=1), axis=1))),
                phases=phases, unchanged_packets=verify_observations(source, repaired_bag))


def aggregate(rows):
    counts = {k: sum(r[k] for r in rows) for k in ('tcp_samples', 'joint_samples', 'positions_edited', 'orientations_edited', 'joints_edited')}
    pairs = [r for r in rows if r['before'] is not None]
    if pairs:
        for metric in ('position_error_mm', 'orientation_error_deg', 'position_spread_mm', 'orientation_spread_deg'):
            values = np.asarray([[r['before'][metric], r['after'][metric]] for r in pairs])
            delta = values[:, 1] - values[:, 0]
            counts[metric] = dict(before_median=float(np.median(values[:, 0])), after_median=float(np.median(values[:, 1])),
                                  reduced=int((delta < -1e-10).sum()), equal=int((np.abs(delta) <= 1e-10).sum()),
                                  increased=int((delta > 1e-10).sum()))
    return counts


def summarize(rows):
    unchanged = Counter()
    for row in rows:
        unchanged.update(row['unchanged_packets'])
    return dict(episodes=len(rows), unchanged_packets=dict(unchanged), statuses=dict(Counter(r['status'] for r in rows)),
                selections=dict(Counter(r['prior_selection'] for r in rows)),
                max_midpoint_edit_mm=max(r['max_midpoint_edit_mm'] for r in rows),
                phases={s: aggregate([r['phases'][s] for r in rows if s in r['phases']])
                        for s in ('full', 'core', *TRANSPORT_STAGES, 'outside_transport') if any(s in r['phases'] for r in rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('results', type=Path, nargs='?', help='Optional for a self-contained paired archive')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    results = args.results or args.original
    manifest_file = results / 'manifest.json'
    manifest = json.loads(manifest_file.read_text()) if manifest_file.is_file() else {}
    layout = manifest.get('layout_version')
    bag_name = 'episode_repaired.bag' if layout in (2, 3) else 'episode.bag'
    jobs = []
    if args.original.resolve() == results.resolve() and layout != 2:
        parser.error('Pass the original collection directory followed by the repair result directory')
    if layout in (2, 3):
        for row in manifest['episodes']:
            relative = Path(row['directory'])
            if relative.is_absolute() or '..' in relative.parts:
                parser.error(f'Invalid round path in manifest: {relative}')
            directory = results / relative
            original = args.original / relative / 'episode.bag'
            if not original.is_file() or not (directory / bag_name).is_file():
                parser.error(f'Missing original or repaired rosbag for {relative}')
            if layout == 3 and repair_source_digest(original) != row['source_sha256']:
                parser.error(f'Original collection differs from repair source for {relative}')
            jobs.append((original, directory, row['source_group'], row['episode']))
    else:
        for group in ('success', 'failure'):
            names = sorted(p.parent.name for p in (args.original / group).glob('round_*/episode.bag'))
            outputs = sorted(p.parent.name for p in (results / group).glob('round_*/' + bag_name))
            if names != outputs:
                parser.error(f'{group} episode names or counts differ between source and output')
            for name in names:
                jobs.append((args.original / group / name / 'episode.bag', results / group / name, group, name))
    if not jobs or args.workers < 1:
        parser.error('Expected grouped source and output episodes and at least one worker')
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        rows = list(pool.map(audit, jobs))
    groups = {grp: summarize([r for r in rows if r['group'] == grp]) for grp in sorted({r['group'] for r in rows})}
    result = dict(metrics_description=(
        'Transport includes edge ramps. Edits count changes of either hand above 1e-12 m or rad. '
        'Position error is RMS right-in-left translation distance to the calibrated command prior. '
        'Orientation error is RMS geodesic distance to its rotation. Spread is RMS about the temporal mean. '
        'Group medians weight episodes equally within each phase.'),
        groups=groups, episodes=rows)
    output = results / 'audit.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'{len(rows)} input/output pairs verified. {output}')


if __name__ == '__main__':
    main()
