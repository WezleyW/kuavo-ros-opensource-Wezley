"""Write and independently check repaired TCP and joint commands on the original ROS bag clocks."""
import hashlib
import io
import math
import os
import struct
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import groupby, zip_longest
from pathlib import Path

import numpy as np
import rosbag
from sensor_msgs.msg import JointState

from .topics import ACTION_SLICES, ARMS, IK, IK_NAMES, LOWER, TCP, editable_ik_reference, training_joint_states

KINEMATICS = ('q', 'dq', 'ddq')
# Runtime default from S400062 collect_sort_box.launch and the velocity IK node.
from .joint_ik import ARM_VMAX as ARM_SPEED_LIMIT, WAIST_VMAX


def _serialized(msg):
    buf = io.BytesIO()
    msg.serialize(buf)
    return buf.getvalue()


def _headers(bag):
    result = {}
    for conn in bag._get_connections():
        if conn.topic in result:
            raise ValueError(f'Multiple ROS connections on {conn.topic}; cannot preserve them with Bag.write')
        result[conn.topic] = conn.header
    return result


def _update_digest(digests, topic, payload, time):
    h = digests[topic]
    h.update(struct.pack('<QQ', time.to_nsec(), len(payload)))
    h.update(payload)


def _checked_arrays(arrays, count):
    if arrays is None:
        return None
    values = {field: np.asarray(arrays[field], dtype=np.float64) for field in KINEMATICS}
    for field, data in values.items():
        if data.shape != (count, len(IK_NAMES)) or not np.isfinite(data).all():
            raise ValueError(f'{field} needs {count} finite rows in the 21-DoF reference layout')
    stamps = np.asarray(arrays['record_ns'])
    if stamps.shape != (count,) or not np.issubdtype(stamps.dtype, np.integer):
        raise ValueError('record_ns must contain the original integer receipt timestamps')
    values['record_ns'] = stamps
    return values


def _overlay_payload(records, original, stamp):
    row = next(records, None)
    if row is None or row.timestamp != stamp:
        raise ValueError(f'Missing or misaligned TCP overlay at {stamp}')
    candidate = row.message
    if candidate[0] != original[0] or candidate[2] != original[2]:
        raise ValueError('TCP overlay type or MD5 differs from original')
    if candidate[1] != original[1]:
        old, new = original[4](), original[4]()
        old.deserialize(original[1])
        new.deserialize(candidate[1])
        new.left_tcp_pose, new.right_tcp_pose = old.left_tcp_pose, old.right_tcp_pose
        if _serialized(new) != original[1]:
            raise ValueError(f'Overlay changed fields outside the two TCP poses at {stamp}')
    return candidate[1]


def write_episode(original_bag, destination, joint_arrays=None, *, tcp_overlay=None):
    """Create and verify a full bag; keep original observations and execution telemetry.

    joint_arrays contains record_ns and q/dq/ddq, in original IK packet order.
    An optional TCP overlay must match every original target; it may change only
    the two hand poses. With no arrays, the original IK commands supply the two
    training topics. All timestamps and original connection metadata are retained.
    """
    source = Path(original_bag)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    expected = defaultdict(hashlib.sha256)
    counts = Counter()
    tcp_changed = ik_changed = q_changed = ik_index = 0
    with tempfile.TemporaryDirectory(prefix='.joint-bag-', dir=destination.parent) as tmp:
        path = Path(tmp) / 'episode.bag'
        with ExitStack() as stack:
            src = stack.enter_context(rosbag.Bag(str(source), 'r'))
            headers = _headers(src)
            if IK not in headers or TCP not in headers:
                raise ValueError('Expected recording with TCP and native IK references')
            original_aliases = ACTION_SLICES.keys() & headers.keys()
            if original_aliases:
                check_aliases(src, original_aliases)
            original_counts = {k: v.message_count for k, v in src.get_type_and_topic_info().topics.items()}
            arrays = _checked_arrays(joint_arrays, original_counts[IK])
            overlay = None
            if tcp_overlay is not None:
                candidate = stack.enter_context(rosbag.Bag(str(tcp_overlay), 'r'))
                overlay = candidate.read_messages([TCP], raw=True)
            out = stack.enter_context(rosbag.Bag(str(path), 'w', compression=src.compression))
            legacy_headers = {topic: {'callerid': '/offline_ik_reference_compat_export', 'latching': '0',
                                      'topic': topic, 'type': JointState._type, 'md5sum': JointState._md5sum,
                                      'message_definition': JointState._full_text} for topic in ACTION_SLICES}

            for topic, raw, stamp in src.read_messages(raw=True):
                if topic in original_aliases:
                    continue  # Regenerate from this output's IK packet, including any approved repair.
                payload = raw[1]
                if topic == TCP and overlay is not None:
                    payload = _overlay_payload(overlay, raw, stamp)
                    tcp_changed += payload != raw[1]
                elif topic == IK:
                    ref = raw[4]()
                    ref.deserialize(payload)
                    if (ref.dof_layout_version != 1 or list(ref.dof_names) != IK_NAMES
                            or not ref.valid or not ref.takeover_active):
                        raise ValueError(f'Inactive or unrecognized whole-body IK reference at {stamp}')
                    if arrays is not None:
                        if arrays['record_ns'][ik_index] != stamp.to_nsec():
                            raise ValueError(f'IK array timestamp mismatch at index {ik_index}')
                        old_q = tuple(ref.q)
                        for field in KINEMATICS:
                            setattr(ref, field, arrays[field][ik_index].tolist())
                        q_changed += old_q != tuple(ref.q)
                        payload = _serialized(ref)
                        ik_changed += payload != raw[1]
                    if len(ref.q) != len(IK_NAMES) or not all(map(math.isfinite, ref.q)):
                        raise ValueError(f'Invalid IK action at {stamp}')
                    ik_index += 1
                out.write(topic, (raw[0], payload, raw[2], raw[4]), stamp, raw=True,
                          connection_header=headers[topic])
                _update_digest(expected, topic, payload, stamp)
                counts[topic] += 1
                if topic == IK:
                    for name, msg in training_joint_states(ref):
                        data = _serialized(msg)
                        out.write(name, (msg._type, data, msg._md5sum, JointState), stamp, raw=True,
                                  connection_header=headers.get(name, legacy_headers[name]))
                        _update_digest(expected, name, data, stamp)
                        counts[name] += 1
            if overlay is not None and next(overlay, None) is not None:
                raise ValueError('Extra TCP messages in overlay')
            if ({k: counts[k] for k in headers} != original_counts or
                    any(counts[name] != ik_index for name in ACTION_SLICES)):
                raise ValueError('Written message counts do not match source')

        actual = defaultdict(hashlib.sha256)
        with rosbag.Bag(str(path), 'r') as check:
            out_headers = _headers(check)
            if any(out_headers.get(k) != v for k, v in headers.items()):
                raise ValueError('Output ROS connection headers differ from source')
            indexed = {k: v.message_count for k, v in check.get_type_and_topic_info().topics.items()}
            if indexed != dict(counts):
                raise ValueError('Output index disagrees with written message counts')
            for topic, raw, stamp in check.read_messages(raw=True):
                _update_digest(actual, topic, raw[1], stamp)
        if {k: h.digest() for k, h in expected.items()} != {k: h.digest() for k, h in actual.items()}:
            raise ValueError('Output payload or timestamp verification failed')
        os.link(path, destination)
    return {'topic_counts': dict(counts), 'messages_verified': sum(counts.values()),
            'ik_packets': ik_index, 'ik_packets_changed': ik_changed, 'ik_q_packets_changed': q_changed,
            'tcp_packets': counts[TCP], 'tcp_packets_changed': tcp_changed}


def require(condition, description):
    if not condition:
        raise ValueError(description)


def deserialize(raw):
    return raw[4]().deserialize(raw[1])


def connection_headers(bag):
    return Counter((c.topic, c.datatype, c.md5sum, tuple(sorted(c.header.items()))) for c in bag._get_connections())


def by_time_topic(records):
    # ROS allows equal receipt times on multiple topics. Adding connections may
    # reorder that tie; preserve the order of duplicates within the same topic.
    for _, group in groupby(records, key=lambda r: r.timestamp.to_nsec()):
        yield from sorted(group, key=lambda r: r.topic)


def check_aliases(bag, topics=ACTION_SLICES):
    count = Counter()
    for stamp, frames in groupby(bag.read_messages([IK, *topics]), key=lambda r: r.timestamp.to_nsec()):
        grouped = {topic: [] for topic in (IK, ARMS, LOWER)}
        for topic, message, _ in frames:
            grouped[topic].append(message)
        refs = grouped[IK]
        for topic in topics:
            part = ACTION_SLICES[topic]
            aliases = grouped[topic]
            require(len(aliases) == len(refs), f'{topic} reference count differs at receipt {stamp}')
            for ref, alias in zip(refs, aliases):
                require(alias._type == 'sensor_msgs/JointState' and _serialized(alias.header) == _serialized(ref.header),
                        f'{topic} type or header mismatch at {stamp}')
                require(list(alias.name) == IK_NAMES[part] and not alias.velocity and not alias.effort,
                        f'{topic} field/ordering mismatch at {stamp}')
                expected = ref.q[part]
                require(len(alias.position) == len(expected) and
                        all(abs(math.radians(a) - b) < 1e-12 for a, b in zip(alias.position, expected)),
                        f'{topic} does not reproduce IK radians from degree positions at {stamp}')
            count[topic] += len(aliases)
    return count


def verify_episode(source, output, tcp_expected=None, *, allow_waist=False):
    """Check every source packet against output; tcp_expected is TCP-only or a full bag.

    Omit tcp_expected for a rejected/pass-through episode. Return counts and
    changed header intervals in nanoseconds. Raise ValueError on a discrepancy.
    """
    overlay = None
    if tcp_expected is not None:
        with rosbag.Bag(str(tcp_expected)) as bag:
            overlay = [(t.to_nsec(), raw[1]) for _, raw, t in bag.read_messages(TCP, raw=True)]
    counts, tcp_changed, ik_changed = Counter(), [], []
    tcp_runs, last_changed_index = [], -2
    peak_angle, peak_waist_angle, ik_q_changed = 0.0, 0.0, 0
    with rosbag.Bag(str(source)) as original, rosbag.Bag(str(output)) as edited:
        src_headers, dst_headers = connection_headers(original), connection_headers(edited)
        original_topics = {h[0] for h in src_headers}
        original_aliases = original_topics.intersection(ACTION_SLICES)
        verified_original_aliases = check_aliases(original, original_aliases) if original_aliases else Counter()
        topics = original_topics - original_aliases
        require({TCP, IK} <= topics, 'Expected native capture with TCP and IK')
        require({h[0] for h in dst_headers} == topics | {ARMS, LOWER}, 'Unexpected topic set')
        require(Counter({h: n for h, n in dst_headers.items() if h[0] in original_topics}) == src_headers,
                'An original connection header changed')
        old_iter = by_time_topic(original.read_messages(topics=list(topics), raw=True, return_connection_header=True))
        new_iter = by_time_topic(edited.read_messages(topics=list(topics), raw=True, return_connection_header=True))
        for old, new in zip_longest(old_iter, new_iter):
            require(old is not None and new is not None, 'Different original topic message counts')
            topic, src, t, src_header = old
            require((topic, t, src_header) == (new.topic, new.timestamp, new.connection_header),
                    f'Topic, receipt or connection mismatch at {topic} / {t}')
            dst = new.message
            same = src[1] == dst[1]
            if topic == TCP:
                index = counts[TCP]
                if overlay is not None:
                    require(index < len(overlay) and overlay[index] == (t.to_nsec(), dst[1]),
                            f'TCP differs from approved candidate at packet {index}')
                if not same:
                    require(overlay is not None, 'Unapproved TCP edit')
                    a, b = deserialize(src), deserialize(dst)
                    a.left_tcp_pose, a.right_tcp_pose = b.left_tcp_pose, b.right_tcp_pose
                    require(_serialized(a) == dst[1], f'Non-hand TCP field changed at {t}')
                    stamp = b.header.stamp.to_nsec()
                    tcp_changed.append(stamp)
                    if index == last_changed_index+1:
                        tcp_runs[-1][1] = stamp
                    else:
                        tcp_runs.append([stamp, stamp])
                    last_changed_index = index
            elif topic == IK:
                b = deserialize(dst)
                require(list(b.dof_names) == IK_NAMES and b.dof_layout_version == 1 and
                        list(b.dof_groups) == [0]*3 + [1]*4 + [2]*7 + [3]*7, f'Unknown IK layout at {t}')
                for field in (b.q, b.dq, b.ddq):
                    require(len(field) == 21 and all(map(math.isfinite, field)), f'Invalid q/dq/ddq at {t}')
                if not same:
                    require(overlay is not None and editable_ik_reference(b),
                            f'Inactive or unapproved IK edit at {t}')
                    a = deserialize(src)
                    start = 3 if allow_waist else 7
                    vmax = np.r_[WAIST_VMAX, ARM_SPEED_LIMIT] if allow_waist else ARM_SPEED_LIMIT
                    for attr in ('q', 'dq', 'ddq'):
                        require(getattr(a, attr)[:start] == getattr(b, attr)[:start], f'Base/lower-body IK edit at {t}')
                    q = np.asarray(b.q[start:])
                    require(np.all(q >= np.asarray(b.position_lower[start:]) - 1e-8) and
                            np.all(q <= np.asarray(b.position_upper[start:]) + 1e-8), f'Joint position limit exceeded at {t}')
                    for field, bound in [('dq', vmax), ('ddq', b.stopping_acceleration[start:])]:
                        old_values = np.abs(getattr(a, field)[start:])
                        new_values = np.abs(getattr(b, field)[start:])
                        require(np.all(new_values <= np.maximum(old_values, bound) + 1e-8),
                                f'Joint {field} exceeds recorded or controller limit at {t}')
                    peak_angle = max(peak_angle, float(np.max(np.abs(np.asarray(b.q[7:]) - a.q[7:]))))
                    if allow_waist:
                        peak_waist_angle = max(peak_waist_angle, float(np.max(np.abs(np.asarray(b.q[3:7]) - a.q[3:7]))))
                    ik_q_changed += a.q != b.q
                    a.q, a.dq, a.ddq = b.q, b.dq, b.ddq
                    require(_serialized(a) == dst[1], f'IK metadata changed at {t}')
                    ik_changed.append(b.header.stamp.to_nsec())
            else:
                require(same, f'Original payload changed at {topic} / {t}')
            counts[topic] += 1
        if overlay is not None:
            require(len(overlay) == counts[TCP], 'Different total TCP count in expected candidate')
        require(bool(tcp_changed) == bool(ik_changed), 'TCP repair and post-IK edit coverage disagree')
        if ik_changed:
            require(max(peak_angle, peak_waist_angle) > 0, 'Only joint derivatives changed')
            starts, ends = np.array(tcp_runs, dtype=np.int64).T
            changed = np.asarray(ik_changed, dtype=np.int64)
            require(np.all(np.diff(tcp_changed) > 0), 'Non-monotone edited TCP timestamps')
            intervals = np.searchsorted(starts, changed, side='right') - 1
            require(np.all(intervals >= 0) and np.all(changed <= ends[intervals]),
                    'Changed IK reference outside a contiguous TCP edit run')
            require(len(np.unique(intervals)) == len(starts), 'TCP edit run without corresponding IK edit')
        aliases = check_aliases(edited)
        require(aliases[ARMS] == aliases[LOWER] == counts[IK] > 0, 'Alias total count mismatch')
        original_counts = {k: v.message_count for k, v in original.get_type_and_topic_info().topics.items()}
        output_counts = {k: v.message_count for k, v in edited.get_type_and_topic_info().topics.items()}
        require(dict(counts + verified_original_aliases) == original_counts and dict(counts + aliases) == output_counts,
                'ROS bag index counts differ from verified packet counts')
    return dict(messages_verified=sum(original_counts.values()), tcp_packets=counts[TCP], tcp_changed=len(tcp_changed),
                ik_packets=counts[IK], ik_changed=len(ik_changed), ik_q_changed=ik_q_changed, arm_alias_packets=aliases[ARMS],
                leg_alias_packets=aliases[LOWER], total_output_messages=sum(output_counts.values()),
                tcp_changed_header_ns=[min(tcp_changed), max(tcp_changed)] if tcp_changed else None,
                tcp_edit_windows_header_ns=tcp_runs,
                ik_changed_header_ns=[min(ik_changed), max(ik_changed)] if ik_changed else None,
                max_arm_angle_change_rad=peak_angle)
