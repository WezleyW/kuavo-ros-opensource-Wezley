"""Map external stage annotations or the collection's stage strings onto a bag-relative clock."""
import json

import numpy as np


TRANSPORT_STAGES = ('lift', 'transfer', 'lower', 'carry')


def _query_times(times):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError('Stage lookup expects a finite 1-D bag-relative time axis in seconds')
    return times


def annotated_stages(times, annotation_dict):
    """Align stage names from external VLM/human intervals; gaps are unlabelled.

    Expected JSON: {"stages":[{"stage":"carry","start_s":3.1,"end_s":6.4}]}.
    Both interval endpoints use seconds relative to the first bag receipt. The
    start is included and the end excluded.
    Overlaps are rejected even if one interval is a non-carry stage.
    """
    if not isinstance(annotation_dict, dict) or not isinstance(annotation_dict.get('stages'), list):
        raise ValueError('Expected a stages list in the annotation document')
    t = _query_times(times)
    intervals = []
    for row in annotation_dict['stages']:
        if not isinstance(row, dict) or not {'start_s', 'end_s', 'stage'} <= row.keys():
            raise ValueError('Each stage interval needs start_s, end_s and stage')
        start, end, label = float(row['start_s']), float(row['end_s']), row['stage']
        if not (np.isfinite(start) and np.isfinite(end) and end > start):
            raise ValueError('Stage endpoints must be finite with end_s > start_s')
        if not isinstance(label, str) or not label.strip():
            raise ValueError('A stage label must be a nonempty string')
        intervals.append((start, end, label.strip().lower()))
    intervals.sort(key=lambda x: x[0])
    width = max((len(label) for _, _, label in intervals), default=1)
    out = np.full(t.shape, '', dtype=f'<U{width}')
    previous_end = -np.inf
    for start, end, label in intervals:
        if start < previous_end:
            raise ValueError('Overlapping stage intervals; provide one label per instant')
        out[(t >= start) & (t < end)] = label
        previous_end = end
    return out


def collector_stages(source_bag, times, origin_ns):
    """Read only /auto_collect/command's stage field, using its bag receipt timestamp.

    Stage messages proxy external semantic labels for archived simulator trials.
    Each query uses the latest *preceding* label for at most 150 ms. Thus clocks
    before the first stage, after stale messages or in an outage are unlabelled.
    Pose, force, command fields, simulation clocks and JSON sidecars play no role.
    """
    import rosbag

    t = _query_times(times)
    receipts, labels = [], []
    with rosbag.Bag(str(source_bag)) as bag:
        for _, message, stamp in bag.read_messages(['/auto_collect/command']):
            stage = json.loads(message.data).get('stage')
            receipts.append(stamp.to_nsec())
            labels.append(stage if isinstance(stage, str) else '')
    if not receipts:
        raise ValueError('No /auto_collect/command stages found; provide external stage intervals')
    stamps = np.asarray(receipts, dtype=np.int64)
    if np.any(np.diff(stamps) < 0):
        raise ValueError('Nonmonotone stage receipt clock')
    ns = int(origin_ns) + np.rint(t*1e9).astype(np.int64)
    index = np.searchsorted(stamps, ns, side='right')-1
    prev = np.maximum(index, 0)
    fresh = (index >= 0) & (ns - stamps[prev] <= 150_000_000)
    return np.where(fresh, np.asarray(labels)[prev], '')
