"""Cover migration from the stored 2×2 overview to four synchronized horizontal views."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from ..replay_video import ensure_overview_strip


class OverviewLayoutTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.head = self.directory / 'cam_h.mp4'
        self.overview = self.directory / 'overview.mp4'

    def write_video(self, path, frames):
        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (width, height))
        try:
            self.assertTrue(writer.isOpened())
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()

    def test_grid_reordered_and_strip_reused(self):
        levels = [35, 80, 130, 190]
        sets = [[np.full((32, 48, 3), value + offset, np.uint8) for value in levels] for offset in (0, 15)]
        self.write_video(self.head, [views[0] for views in sets])
        self.write_video(self.overview, [np.vstack([np.hstack([v[0], v[3]]), np.hstack(v[1:3])]) for v in sets])
        self.overview.chmod(0o664)
        head_mtime = self.head.stat().st_mtime_ns
        self.assertTrue(ensure_overview_strip(self.directory))
        converted = self.overview.stat()
        self.assertEqual(converted.st_mode & 0o777, 0o664)
        cap = cv2.VideoCapture(str(self.overview))
        try:
            self.assertEqual(cap.get(cv2.CAP_PROP_FPS), 10)
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), len(sets))
            for offset in (0, 15):
                ok, frame = cap.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (32, 192, 3))
                for tile, level in zip(np.hsplit(frame, 4), levels):
                    self.assertAlmostEqual(tile.mean(), level + offset, delta=9)
        finally:
            cap.release()
        self.assertFalse(ensure_overview_strip(self.directory))
        self.assertEqual(self.overview.stat().st_mtime_ns, converted.st_mtime_ns)
        self.assertEqual(self.head.stat().st_mtime_ns, head_mtime)

    def test_invalid_source_is_preserved(self):
        frame = np.zeros((32, 48, 3), dtype=np.uint8)
        self.write_video(self.head, [frame])
        self.write_video(self.overview, [np.hstack([frame, frame])])
        previous = self.overview.read_bytes()
        with self.assertRaisesRegex(ValueError, 'dimensions'):
            ensure_overview_strip(self.directory)
        self.assertEqual(self.overview.read_bytes(), previous)
