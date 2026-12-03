"""Record synchronized MuJoCo camera views and compare paired replay overviews."""
from contextlib import ExitStack
import json
import math
import multiprocessing
import os
from pathlib import Path
from queue import Empty, Full, Queue
import tempfile

CAMERAS = ('cam_h', 'cam_l', 'cam_r', 'third_person')
TRACKS = CAMERAS + ('overview',)
DEFAULT_TOPICS = {camera: f'/{camera}/color/image_raw/compressed' for camera in CAMERAS}
MAX_GAP_S = .5


def write_overview_comparison(round_dir):
    """Place both overview strips under their labels, aligned on their action clocks."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError('Overview comparison requires OpenCV (cv2); use /usr/bin/python3.') from exc

    round_dir = Path(round_dir)
    destination = round_dir / 'overview_comparison.mp4'
    paths = [round_dir / variant / 'overview.mp4' for variant in ('original', 'repaired')]
    try:
        with tempfile.TemporaryDirectory(dir=round_dir, prefix='.overview-') as temp, ExitStack() as stack:
            staged = Path(temp) / destination.name
            captures, counts, action_offsets = [], [], []
            formats = []
            for path in paths:
                capture = cv2.VideoCapture(str(path))
                stack.callback(capture.release)
                if not capture.isOpened():
                    raise ValueError(f'Cannot open overview: {path}')
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = capture.get(cv2.CAP_PROP_FPS)
                width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if min(count, width, height) < 1 or not math.isfinite(fps) or fps <= 0:
                    raise ValueError(f'Invalid overview dimensions, FPS or frame count: {path}')
                report_file = path.with_name('results.json')
                report = json.loads(report_file.read_text()) if report_file.is_file() else {}
                video = report.get('videos', {})
                if (video.get('frames', count) != count or not math.isclose(video.get('fps', fps), fps)):
                    raise ValueError(f'Overview differs from the recorded frame count or FPS: {path}')
                start = report.get('action_start_sim_time')
                first = video.get('first_sim_time')
                action_offsets.append(start - first if start is not None and first is not None else None)
                formats.append((width, height, fps))
                counts.append(count)
                captures.append(capture)

            if formats[0] != formats[1]:
                raise ValueError(f'Overview dimensions or FPS differ: {formats}')
            width, height, fps = formats[0]
            title_height = 48
            row_height = height + title_height
            canvas = np.full((2 * row_height, width, 3), 24, dtype=np.uint8)
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = min(1.0, width / 224)
            for side, title in enumerate(('Before repair', 'After repair')):
                (text_width, text_height), baseline = cv2.getTextSize(title, font, scale, 2)
                x = (width - text_width) // 2
                y = side * row_height + (title_height + text_height - baseline) // 2
                cv2.putText(canvas, title, (x, y), font, scale, (245, 245, 245), 2, cv2.LINE_AA)
            # Each simulation has its own clock. Only the amount of footage before
            # the first action is comparable across runs. Older reports lack this clock.
            delays = [0, 0]
            if None not in action_offsets:
                delays = [round((max(action_offsets) - offset) * fps) for offset in action_offsets]
            total = max(delay + count for delay, count in zip(delays, counts))
            writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, 2 * row_height))
            if not writer.isOpened():
                raise OSError(f'Cannot open comparison MP4 writer: {staged}')
            try:
                for index in range(total):
                    for side, capture in enumerate(captures):
                        source_index = index - delays[side]
                        if index == 0 or 0 < source_index < counts[side]:
                            ok, frame = capture.read()
                            if not ok:
                                raise ValueError(f'Cannot decode frame {max(0, source_index)} of {paths[side]}')
                            y = side * row_height + title_height
                            canvas[y:y + height] = frame
                    writer.write(canvas)
            finally:
                writer.release()

            # Some MP4 backends report write errors only when closing the file.
            check = cv2.VideoCapture(str(staged))
            stack.callback(check.release)
            if (not check.isOpened() or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != total
                    or not check.set(cv2.CAP_PROP_POS_FRAMES, total - 1) or not check.read()[0]):
                raise OSError(f'Incomplete overview comparison (expected {total} frames): {staged}')
            source_stat = paths[0].stat()
            if os.geteuid() == 0:
                os.chown(staged, source_stat.st_uid, source_stat.st_gid)
            staged.chmod(source_stat.st_mode & 0o777)
            staged.replace(destination)
    except cv2.error as exc:
        raise RuntimeError(f'OpenCV could not stack the replay overviews in {round_dir}: {exc}') from exc
    return destination


def ensure_overview_strip(variant_dir):
    """Rearrange a legacy four-camera grid on disk. Return True if it was replaced."""
    import cv2

    directory = Path(variant_dir)
    overview = directory / 'overview.mp4'

    def dimensions(capture):
        return (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    try:
        head = cv2.VideoCapture(str(directory / 'cam_h.mp4'))
        try:
            width, height = dimensions(head)
            count = int(head.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = head.get(cv2.CAP_PROP_FPS)
            if not head.isOpened() or min(width, height, count) <= 0 or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f'Cannot read the camera format from {directory / "cam_h.mp4"}')
        finally:
            head.release()

        strip = (4 * width, height)
        grid = cv2.VideoCapture(str(overview))
        try:
            if (not grid.isOpened() or grid.get(cv2.CAP_PROP_FRAME_COUNT) != count
                    or not math.isclose(grid.get(cv2.CAP_PROP_FPS), fps)):
                raise ValueError(f'Overview timing differs from cam_h.mp4: {overview}')
            if dimensions(grid) == strip:
                return False
            if dimensions(grid) != (2 * width, 2 * height):
                raise ValueError(f'Unrecognized overview dimensions {dimensions(grid)}: {overview}')
            with tempfile.TemporaryDirectory(dir=directory, prefix='.overview-strip-') as tmp:
                staged = Path(tmp) / overview.name
                writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*'mp4v'), fps, strip)
                try:
                    if not writer.isOpened():
                        raise OSError(f'Cannot open MP4 writer for {staged}')
                    # Legacy top row: head, third person. Bottom row: left, right wrist.
                    for i in range(count):
                        ok, frame = grid.read()
                        if not ok:
                            raise ValueError(f'Cannot decode frame {i} from {overview}')
                        writer.write(cv2.hconcat([frame[:height, :width], frame[height:, :width],
                                                  frame[height:, width:], frame[:height, width:]]))
                finally:
                    writer.release()
                check = cv2.VideoCapture(str(staged))
                try:
                    if (not check.isOpened() or dimensions(check) != strip
                            or check.get(cv2.CAP_PROP_FRAME_COUNT) != count
                            or not check.set(cv2.CAP_PROP_POS_FRAMES, count - 1) or not check.read()[0]):
                        raise OSError(f'Incomplete horizontal overview: {staged}')
                finally:
                    check.release()
                previous = overview.stat()
                if os.geteuid() == 0:
                    os.chown(staged, previous.st_uid, previous.st_gid)
                staged.chmod(previous.st_mode & 0o777)
                staged.replace(overview)
        finally:
            grid.release()
    except cv2.error as exc:
        raise RuntimeError(f'Cannot convert overview to a camera strip in {directory}: {exc}') from exc
    return True


class _VideoTracks:
    """Write the four camera streams and their synchronized left-to-right overview."""
    def __init__(self, directory, fps):
        self.directory = directory
        self.fps = fps
        self.writers = {}
        self.previous = None
        self.size = None
        self.frames = 0
        self.samples = 0
        self.first = None
        self.last = None
        self.max_gap = 0.
        self.held = 0

    def append(self, stamp, packets):
        import cv2
        import numpy as np

        if self.last is not None:
            if stamp == self.last:
                return
            if stamp < self.last:
                raise ValueError('Camera simulation clock moved backwards')
            self.max_gap = max(self.max_gap, stamp - self.last)
        if self.first is None:
            self.first = stamp
        self.last = stamp
        self.samples += 1
        index = round((stamp - self.first) * self.fps)
        if index < self.frames:
            return
        # Bound the work for a discontinuous clock; finish and keep the partial video.
        if self.max_gap > MAX_GAP_S:
            raise ValueError(f'Camera stream gap {self.max_gap:.3f} simulation seconds')
        images = []
        for name, payload in zip(CAMERAS, packets):
            image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Invalid compressed image from {name}')
            size = (image.shape[1], image.shape[0])
            if self.size is None:
                self.size = size
            if size != self.size:
                raise ValueError(f'Inconsistent camera resolution from {name}: {size}')
            images.append(image)
        images.append(cv2.hconcat(images))  # CAMERAS order: head, left wrist, right wrist, third person.
        if not self.writers:
            for name, image in zip(TRACKS, images):
                writer = cv2.VideoWriter(str(self.directory / (name + '.mp4')),
                                         cv2.VideoWriter_fourcc(*'mp4v'), self.fps,
                                         (image.shape[1], image.shape[0]))
                if not writer.isOpened():
                    raise OSError(f'Cannot open MP4 writer for {name}')
                self.writers[name] = writer
        while self.frames < index:
            self.write(self.previous)
            self.held += 1
        self.write(images)
        self.previous = images

    def write(self, images):
        for name, image in zip(TRACKS, images):
            self.writers[name].write(image)
        self.frames += 1

    def finish(self, error, dropped, start, end):
        import cv2

        for writer in self.writers.values():
            writer.release()
        files = {}
        for name in self.writers:
            path = self.directory / (name + '.mp4')
            if self.frames and path.is_file():
                capture = cv2.VideoCapture(str(path))
                try:
                    if (capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == self.frames
                            and capture.read()[0]):
                        files[name] = path.name
                finally:
                    capture.release()
        if not error:
            if len(files) != len(TRACKS) or self.frames < 2:
                error = 'Missing or incomplete replay videos (four cameras and overview)'
            elif start >= 0 and self.first - start > MAX_GAP_S:
                error = f'Camera recording started {self.first - start:.3f} simulation seconds late'
            elif end >= 0 and end - self.last > MAX_GAP_S:
                error = f'Camera recording ended {end - self.last:.3f} simulation seconds early'
        return dict(complete=not error, error=error, files=files, frames=self.frames, fps=self.fps,
                    snapshots=self.samples, dropped_queue_sets=dropped, held_frames=self.held,
                    first_sim_time=self.first, last_sim_time=self.last, max_gap_s=self.max_gap)


def _record(directory, topics, fps, clock_topic, ready, recording, stopping, start, end, result):
    import signal

    # The replay worker handles Ctrl+C and requests finalization before stopping ROS.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    frames = Queue(maxsize=12)
    tracks = _VideoTracks(directory, fps)
    subscribers = []
    last_received = {}
    dropped = 0
    error = None
    try:
        import cv2
        import message_filters
        import rospy
        from sensor_msgs.msg import CompressedImage, TimeReference

        cv2.setNumThreads(1)
        rospy.init_node('saved_joint_replay_video', anonymous=True, disable_signals=True)
        def note_camera(message, name):
            last_received[name] = message.header.stamp.to_sec()

        for name in CAMERAS:
            subscriber = message_filters.Subscriber(topics[name], CompressedImage,
                                                    queue_size=3, buff_size=2**20)
            subscribers.append(subscriber)
            subscriber.registerCallback(note_camera, name)
        if clock_topic:
            subscribers.append(message_filters.Subscriber(clock_topic, TimeReference, queue_size=8))
        sync = message_filters.TimeSynchronizer(subscribers, queue_size=8)

        def received(*messages):
            nonlocal dropped
            ready.set()
            stamp = (messages[-1].time_ref if clock_topic else messages[0].header.stamp).to_sec()
            if recording.is_set() and stamp >= start.value and not stopping.is_set():
                try:
                    frames.put_nowait((stamp, tuple(m.data for m in messages[:len(CAMERAS)])))
                except Full:
                    dropped += 1
        sync.registerCallback(received)

        while not stopping.is_set() or not frames.empty():
            if rospy.is_shutdown() and not stopping.is_set():
                raise RuntimeError('ROS stopped during video recording')
            try:
                stamp, packets = frames.get(timeout=.05)
            except Empty:
                continue
            tracks.append(stamp, packets)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        for subscriber in subscribers:
            subscriber.unregister()
        if not ready.is_set() and not error:
            missing = [topics[name] for name in CAMERAS if name not in last_received]
            error = ('No messages on ' + ', '.join(missing) if missing else
                     'Camera messages arrived without a matching four-view simulation timestamp')
        summary = tracks.finish(error, dropped, start.value, end.value)
        summary['last_received_ros_s' if clock_topic else 'last_received_sim_time'] = dict(last_received)
        result.send(summary)
        result.close()


class ReplayVideoRecorder:
    """Isolate high-bandwidth ROS subscriptions, JPEG decode and MP4 encoding from control."""
    def __init__(self, output_dir, topics=None, fps=30, clock_topic=None):
        directory = Path(output_dir)
        topics = DEFAULT_TOPICS if topics is None else topics
        if set(topics) != set(CAMERAS) or not math.isfinite(fps) or fps <= 0:
            raise ValueError('Expected four named camera topics and a positive video frame rate')
        directory.mkdir(parents=True, exist_ok=True)
        if any((directory / (name + '.mp4')).exists() for name in TRACKS):
            raise FileExistsError(f'Replay videos already exist in {directory}')
        ctx = multiprocessing.get_context('spawn')
        self._ready, self._recording, self._stop = (ctx.Event() for _ in range(3))
        self._start, self._end = ctx.Value('d', -1.), ctx.Value('d', -1.)
        self._receiver, sender = ctx.Pipe(duplex=False)
        self._result = None
        self._worker = ctx.Process(target=_record, args=(directory, topics, fps, clock_topic, self._ready,
                                   self._recording, self._stop, self._start, self._end, sender))
        self._worker.start()
        sender.close()

    @property
    def ready(self):
        if not self._worker.is_alive():
            raise RuntimeError(self.close()['error'] or 'Video recorder exited during startup')
        return self._ready.is_set()

    def start(self, start_sim_time=None):
        if start_sim_time is not None:
            self._start.value = float(start_sim_time)
        self._recording.set()

    def request_stop(self, end_sim_time=None):
        if end_sim_time is not None:
            self._end.value = float(end_sim_time)
        self._stop.set()

    def close(self, end_sim_time=None):
        if self._result is None:
            self.request_stop(end_sim_time)
            self._worker.join(15)
            if self._worker.is_alive():
                self._worker.kill()
                self._worker.join(2)
            try:
                self._result = self._receiver.recv() if self._receiver.poll() else None
            except EOFError:
                pass
            finally:
                self._receiver.close()
            if self._result is None:
                self._result = dict(complete=False, error=f'Video recorder exited without finalizing '
                                    f'(exit code {self._worker.exitcode}; see worker traceback in round log)', files={}, frames=0)
        return self._result
