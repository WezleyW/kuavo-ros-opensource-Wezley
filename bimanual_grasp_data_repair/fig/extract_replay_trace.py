"""Extract measured arm angles from paired MuJoCo replay diagnostics for plotting.

Run in a ROS Noetic Python environment. Supply the repaired round directory,
then the original and repaired diagnostic bags and their replay results.json.
The replay node writes its diagnostic bag under ROS_HOME. Its ros.log contains
the filename on the "Recording to" line. Both replays must use the same verified
initial-state snapshot.

Example from the research directory (after sourcing /opt/ros/noetic/setup.bash):
    python3 fig/extract_replay_trace.py "$ROUND" --origin_data_path "$ORIGINAL_DATASET" \
        --original-bag "$BEFORE_DIAGNOSTICS" --original-result "$BEFORE_RESULT" \
        --repaired-bag "$AFTER_DIAGNOSTICS" --repaired-result "$AFTER_RESULT" \
        --out results/figures/data/round_0012_replay.npz
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rosbag


REFERENCE = '/whole_body_velocity_ik/reference'
SENSOR = '/sensors_data_raw'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_replay(path, targets, source_time, changed):
    # The replay publisher copies each source q verbatim. Use unique joint
    # vectors as time anchors; sequence counters themselves are regenerated.
    lookup = {}
    for i, row in enumerate(targets):
        key = row.tobytes()
        lookup[key] = i if key not in lookup else None
    ref_ns, indices, sensor_ns, q_arm = [], [], [], []
    with rosbag.Bag(str(path)) as bag:
        for topic, msg, _ in bag.read_messages([REFERENCE, SENSOR]):
            stamp = msg.header.stamp.to_nsec()
            if topic == SENSOR:
                sensor_ns.append(stamp)
                q_arm.append(msg.joint_data.joint_q[4:18])
            else:
                if not (msg.valid and msg.takeover_active and not msg.safety_braking):
                    continue
                i = lookup.get(np.asarray(msg.q[7:21], dtype=targets.dtype).tobytes())
                if i is not None:
                    ref_ns.append(stamp)
                    indices.append(i)

    indices = np.asarray(indices, dtype=int)
    run = np.flatnonzero(indices > 0)
    if not len(run):
        raise ValueError(f'No matching action trajectory in {path}')
    # Index 0 can be published for seconds in preparation. Its last instance
    # before index 1 is on the task clock; discard the earlier preparation.
    first = max(0, run[0] - 1)
    indices = indices[first:]
    ref_ns = np.asarray(ref_ns, dtype=np.int64)[first:]
    if (np.any(np.diff(indices) < 0) or np.any(np.diff(ref_ns) <= 0)
            or indices[0] > 1 or indices[-1] < len(targets) - 2):
        raise ValueError(f'Cannot align both ends of the task monotonically in {path}')
    distinct = np.r_[True, np.diff(indices) > 0]
    anchors = indices[distinct]
    time = source_time[anchors]
    if (len(anchors) < .98 * len(targets) or np.max(np.diff(time)) > .12
            or not np.any(changed[anchors])):
        raise ValueError(f'Insufficient matching source actions or no variant-specific actions in {path}')
    anchor_ns = ref_ns[distinct]
    sensor_ns = np.asarray(sensor_ns, dtype=np.int64)
    q_arm = np.asarray(q_arm, dtype=float)
    mask = (sensor_ns >= anchor_ns[0]) & (sensor_ns <= anchor_ns[-1])
    sensor_ns, q_arm = sensor_ns[mask], q_arm[mask]
    if (len(sensor_ns) < 2 or np.any(np.diff(sensor_ns) <= 0) or q_arm.shape[1] != 14
            or not np.isfinite(q_arm).all()):
        raise ValueError(f'Invalid measured arms in {path}')
    t = np.interp(sensor_ns - anchor_ns[0], anchor_ns - anchor_ns[0], time)
    quality = dict(source_frames=len(targets), matched_frames=len(anchors),
                   matched_edited_frames=int(changed[anchors].sum()),
                   largest_source_anchor_gap_s=float(np.max(np.diff(time))),
                   largest_measured_gap_s=float(np.max(np.diff(t))),
                   measured_frames=len(t), range_s=t[[0, -1]].tolist())
    if quality['largest_measured_gap_s'] > .12:
        raise ValueError(f'Gap in measured arm feedback in {path}: {quality}')
    return t, q_arm, quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('round_dir', type=Path)
    parser.add_argument('--origin_data_path', type=Path, help='Original collection batch containing success/failure')
    for variant in ('original', 'repaired'):
        parser.add_argument(f'--{variant}-bag', type=Path, required=True)
        parser.add_argument(f'--{variant}-result', type=Path, required=True)
    parser.add_argument('--initial-state', type=Path,
                        help='Embed the paired replay snapshot, if available')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    episode = args.round_dir.resolve()
    key = Path(episode.parent.name) / episode.name
    source_dir = args.origin_data_path/key if args.origin_data_path else episode
    manifest_file = episode.parents[1]/'manifest.json'
    manifest = json.loads(manifest_file.read_text()) if manifest_file.is_file() else {}
    if manifest.get('layout_version') == 3 and args.origin_data_path is None:
        parser.error('Supply --origin_data_path for this repair layout')
    original = source_dir/'episode.bag'
    original_sha = sha256(original)
    if manifest.get('layout_version') == 3:
        row = next((r for r in manifest['episodes'] if r['directory'] == str(key)), {})
        if row.get('source_sha256', {}).get('episode.bag') != original_sha:
            raise ValueError(f'Original bag differs from the repair source for {key}')
    elif args.origin_data_path and (episode/'episode.bag').is_file():
        archived = episode/'episode.bag'
        if not original.samefile(archived) and original_sha != sha256(archived):
            raise ValueError(f'Original bag differs from the archive for {key}')
    episode_id = '/'.join(episode.parts[-3:])
    arrays = dict(episode_id=episode_id)
    metadata = dict(episode_id=episode_id, joint_units='rad',
                    sensor_topic=SENSOR, sensor_joint_slice='joint_data.joint_q[4:18]',
                    reference_topic=REFERENCE,
                    alignment='Map measured ROS header times to original bag seconds by interpolating between first transmissions of matching recorded arm targets.')
    with np.load(episode/'train_actions.npz', allow_pickle=False) as data:
        source_time = data['action_time_s']
        changed = np.any(data['action_q'] != data['action_q_original'], axis=1)
        arrays['joint_names'] = data['action_joint_names']
        for variant, key, source in [('original', 'action_q_original', 'episode.bag'),
                                     ('repaired', 'action_q', 'episode_repaired.bag')]:
            diag = getattr(args, variant + '_bag')
            result = json.loads(getattr(args, variant + '_result').read_text())
            state = result['initial_state']
            status = result.get('placement_status', result['status'])
            if (not state.get('boundary_verified') or not state.get('physics_sha256')
                    or status not in ('success', 'task_failure')):
                raise ValueError(f'Incomplete physical replay or unverified starting state for {variant}')
            if 'initial_state_sha256' in metadata and state['physics_sha256'] != metadata['initial_state_sha256']:
                raise ValueError('The two replays did not start from the same physics state')
            source_sha = original_sha if variant == 'original' else sha256(episode/source)
            inputs = result.get('input_sha256', {})
            if inputs and (inputs.get(source) != source_sha or
                           inputs.get('preparation_episode.bag', original_sha) != original_sha):
                raise ValueError(f'{variant} replay used different input bags')
            metadata['initial_state_sha256'] = state['physics_sha256']
            t, q, quality = read_replay(diag, data[key], source_time, changed)
            arrays[variant + '_time_s'] = t
            arrays[variant + '_q_rad'] = q
            metadata[variant] = dict(source_bag=source, source_sha256=source_sha,
                                     diagnostic_bag=diag.name, diagnostic_sha256=sha256(diag),
                                     physical_result=status, **quality)
    snapshot_path = args.initial_state or (source_dir/'initial_state.json' if args.origin_data_path else None)
    if snapshot_path is not None and (args.initial_state or snapshot_path.is_file()):
        snapshot = json.loads(snapshot_path.read_text())
        if snapshot['physics_sha256'] != metadata['initial_state_sha256']:
            raise ValueError('Supplied initial-state snapshot differs from replay results')
        arrays['initial_state_json'] = json.dumps(snapshot)
    arrays['provenance_json'] = json.dumps(metadata, ensure_ascii=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
