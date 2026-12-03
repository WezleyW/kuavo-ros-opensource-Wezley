"""Time-align three RGB views and optional visible-contact annotations for offline repair.

Clock: source ROS header seconds minus the bag's first receipt time. A human or VLM
may annotate visible events in the timestamped montage. An unannotated interval has
unknown visual contact; capture timestamps alone are evidence of image availability.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np


CAMERA_TOPICS = {view: '/cam_' + short + '/color/image_raw/compressed' for view, short in
                 [('head', 'h'), ('left_wrist', 'l'), ('right_wrist', 'r')]}
VISUAL_VETO = frozenset(('slip', 'regrasp', 'external_support', 'occluded'))
VISUAL_LABELS = VISUAL_VETO | {'bilateral_stable', 'unknown'}


def load_visual_intervals(source, *, origin_ns=None):
    """Accept a JSON path, a stage document containing visual_intervals, or its list.

    Each entry has start_s, end_s and label. views is optional provenance. Times
    refer to [start_s, end_s) relative to the bag's first receipt. An optional
    bag_start_ns in the document ties the annotations to that specific bag clock.
    """
    if source is None:
        return []
    if isinstance(source, (Path, str)):
        source = json.loads(Path(source).read_text())
    if isinstance(source, dict):
        if origin_ns is not None and 'bag_start_ns' in source:
            if abs(int(source['bag_start_ns']) - int(origin_ns)) > 1000:
                raise ValueError('Visual annotations are tied to a different bag clock')
        rows = source.get('visual_intervals', [])
    else:
        rows = source
    if not isinstance(rows, list):
        raise ValueError('visual_intervals must be a list')
    intervals = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Expected visual interval with start_s, end_s and label')
        start, end, label = float(row['start_s']), float(row['end_s']), row['label']
        if not np.isfinite([start, end]).all() or end <= start or label not in VISUAL_LABELS:
            raise ValueError(f'Invalid visual interval: {row}')
        views = row.get('views', [])
        if not isinstance(views, list) or any(v not in CAMERA_TOPICS for v in views):
            raise ValueError(f'Invalid visual camera names: {views}')
        intervals.append(dict(start_s=start, end_s=end, label=label, views=views))
    intervals.sort(key=lambda row: row['start_s'])
    for prev, cur in zip(intervals, intervals[1:]):
        if cur['start_s'] < prev['end_s']:
            raise ValueError('Overlapping visual intervals. Resolve conflicting evidence before fitting')
    return intervals


def visual_labels(times, intervals=None):
    """Return visual annotation at each time; explicit uncertainty stays distinct from confirmation."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all():
        raise ValueError('Expected a finite 1-D visual query clock')
    labels = np.full(times.shape, 'unknown', dtype='<U16')
    for row in load_visual_intervals(intervals):
        labels[(times >= row['start_s']) & (times < row['end_s'])] = row['label']
    return labels


def _capture_stamps(bag_path):
    """Read only RGB topics; raw ROS messages begin with Header(seq, secs, nsecs)."""
    import rosbag
    by_topic = {topic: [] for topic in CAMERA_TOPICS.values()}
    with rosbag.Bag(str(bag_path)) as bag:
        for topic, raw, _ in bag.read_messages(list(by_topic), raw=True):
            if raw[0] != 'sensor_msgs/CompressedImage' or len(raw[1]) < 12:
                raise ValueError(f'Expected a stamped compressed RGB stream on {topic}')
            sec, nsec = struct.unpack_from('<II', raw[1], 4)
            if nsec >= 1000000000 or (sec == 0 and nsec == 0):
                raise ValueError(f'Invalid image capture stamp on {topic}')
            by_topic[topic].append(sec*1000000000 + nsec)
    streams = {view: np.asarray(by_topic[topic], dtype=np.int64) for view, topic in CAMERA_TOPICS.items()}
    for view, ns in streams.items():
        if np.any(np.diff(ns) < 0):
            raise ValueError(f'Camera header clock goes backwards: {view}')
    return streams


def camera_coverage(bag_path, times, origin_ns, max_age_s=.15):
    """Require a same-view capture bracket with gap <= max_age_s for all three views.

    Outside the recorded capture period, or inside a longer camera outage, False.
    Exact observed capture stamps remain visible; reading this mask never labels a grasp.
    """
    t = np.asarray(times, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or max_age_s <= 0 or not np.isfinite(max_age_s):
        raise ValueError('Invalid camera time grid or gap limit')
    q = int(origin_ns) + np.rint(t * 1e9).astype(np.int64)
    cameras = {}
    valid = np.ones(len(q), dtype=bool)
    for view, stamps in _capture_stamps(bag_path).items():
        if not len(stamps):
            valid[:] = False
            cameras[view] = dict(images=0, covered_samples=0)
            continue
        right = np.searchsorted(stamps, q)
        nxt = np.minimum(right, len(stamps)-1)
        prev = np.maximum(right-1, 0)
        bracket = ((right > 0) & (right < len(stamps)) &
                   (stamps[nxt] - stamps[prev] <= round(max_age_s*1e9)))
        ok = (q == stamps[nxt]) | bracket
        valid &= ok
        cameras[view] = dict(images=len(stamps), covered_samples=int(ok.sum()),
                             max_gap_s=float(np.diff(stamps).max()*1e-9) if len(stamps)>1 else None)
    return valid, dict(cameras=cameras, max_allowed_gap_s=max_age_s, covered_samples=int(valid.sum()),
                       queried_samples=len(q))


def export_camera_review(bag_path, output, start_s=0., end_s=None, fps=10., max_skew_s=.04):
    """Create a local, timestamped, three-view video for stage and contact annotation."""
    import cv2
    import rosbag
    if not (np.isfinite(fps) and 0 < fps <= 60 and np.isfinite(max_skew_s) and max_skew_s > 0):
        raise ValueError('Use a positive review rate <=60 Hz and positive capture tolerance')
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    if path.suffix.lower() != '.mp4':
        raise ValueError('Review output must be an .mp4 path')
    stamps = _capture_stamps(bag_path)
    with rosbag.Bag(str(bag_path)) as bag:
        start_ns = round(bag.get_start_time()*1e9)
        duration = bag.get_end_time()-bag.get_start_time()
        end_s = duration if end_s is None else float(end_s)
        if not 0 <= start_s < end_s <= duration+1e-6:
            raise ValueError(f'Review window must lie within [0, {duration:.6f}]')
        t = start_s + np.arange(int(np.ceil((end_s-start_s)*fps))) / fps
        query_ns = start_ns + np.rint(t * 1e9).astype(np.int64)
        # Find a triplet on the source-camera clocks for each video timestamp.
        # Display a missing panel wherever no image satisfies the tolerance.
        rows = {topic: {} for topic in CAMERA_TOPICS.values()}
        for view, ns in stamps.items():
            if not len(ns):
                continue
            right = np.searchsorted(ns, query_ns)
            prev = np.maximum(right-1, 0)
            nxt = np.minimum(right, len(ns)-1)
            nearest = np.where(np.abs(ns[nxt]-query_ns) < np.abs(ns[prev]-query_ns), nxt, prev)
            for i, index in enumerate(nearest):
                if abs(ns[index]-query_ns[i]) <= round(max_skew_s*1e9):
                    rows[CAMERA_TOPICS[view]].setdefault(int(index), []).append(i)
        # Buffer only the compressed samples requested by the chosen review rate.
        uses = {view: [None]*len(t) for view in CAMERA_TOPICS}
        counts = {topic: 0 for topic in CAMERA_TOPICS.values()}
        views = {topic: view for view, topic in CAMERA_TOPICS.items()}
        for topic, m, _ in bag.read_messages(list(views)):
            index = counts[topic]
            counts[topic] += 1
            for i in rows[topic].get(index, ()):
                uses[views[topic]][i] = (m.header.stamp.to_nsec(), bytes(m.data))
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp)/'review.mp4'
        panel_w, panel_h = 400, 300
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                 (3*panel_w, panel_h+32))
        if not writer.isOpened():
            raise OSError('Could not open mp4v review video writer')
        try:
            for i, seconds in enumerate(t):
                panels = []
                for view, series in uses.items():
                    panel = np.zeros((panel_h+32, panel_w, 3), np.uint8)
                    caption = f'{view}  t={seconds:.3f}s  MISSING'
                    if series[i] is not None:
                        ns, payload = series[i]
                        frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                        if frame is None:
                            raise ValueError(f'Unreadable image on {view} at {ns}')
                        scale = min(panel_w/frame.shape[1], panel_h/frame.shape[0])
                        w, h = round(frame.shape[1]*scale), round(frame.shape[0]*scale)
                        x, y = (panel_w-w)//2, (panel_h-h)//2
                        panel[y:y+h, x:x+w] = cv2.resize(frame, (w,h))
                        caption = f'{view}  t={seconds:.3f}s  RGB {(ns-start_ns)*1e-9:.3f}s'
                    cv2.putText(panel, caption, (6,panel_h+21), cv2.FONT_HERSHEY_SIMPLEX,
                                .48, (255,255,255), 1, cv2.LINE_AA)
                    panels.append(panel)
                writer.write(np.hstack(panels))
        finally:
            writer.release()
        if not temp.exists() or not temp.stat().st_size:
            raise OSError('Empty review video')
        os.link(str(temp), str(path))
    return dict(bag_start_ns=start_ns, frames=len(t), frames_present={
        view: sum(cell is not None for cell in series) for view, series in uses.items()},
        start_s=start_s, end_s=end_s, fps=fps, max_camera_to_tick_skew_s=max_skew_s)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=export_camera_review.__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--start-s', type=float, default=0.)
    parser.add_argument('--end-s', type=float)
    parser.add_argument('--fps', type=float, default=10.)
    args = parser.parse_args()
    print(json.dumps(export_camera_review(args.bag, args.output, args.start_s, args.end_s, args.fps)))
