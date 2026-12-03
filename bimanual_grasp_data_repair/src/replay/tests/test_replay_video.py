"""Verify timestamp resampling, stream identity and failure handling with real MP4 files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from ..replay_video import CAMERAS, TRACKS, _VideoTracks, write_overview_comparison


def jpeg_bundle(offset):
    frames = []
    for i in range(len(CAMERAS)):
        image = np.full((64, 80, 3), 30 + 30 * i + offset, dtype=np.uint8)
        ok, jpeg = cv2.imencode('.jpg', image)
        assert ok
        frames.append(jpeg.tobytes())
    return frames


class ReplayVideoTests(unittest.TestCase):
    def test_all_views_decode_on_identical_clock_and_hold_previous_image(self):
        with TemporaryDirectory() as tmp:
            writer = _VideoTracks(Path(tmp), fps=10)
            writer.append(3., jpeg_bundle(0))
            writer.append(3.2, jpeg_bundle(30))
            writer.append(3.2, jpeg_bundle(50))
            result = writer.finish(None, dropped=0, start=3., end=3.23)
            self.assertTrue(result['complete'], result)
            self.assertEqual((result['frames'], result['held_frames']), (3, 1))
            for i, name in enumerate(CAMERAS):
                capture = cv2.VideoCapture(str(Path(tmp) / result['files'][name]))
                try:
                    self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 10)
                    for expected in (30, 30, 60):
                        ok, image = capture.read()
                        self.assertTrue(ok)
                        self.assertAlmostEqual(image.mean(), expected + 30*i, delta=5)
                    self.assertFalse(capture.read()[0])
                finally:
                    capture.release()
            overview = cv2.VideoCapture(str(Path(tmp) / result['files']['overview']))
            try:
                self.assertEqual(overview.get(cv2.CAP_PROP_FRAME_COUNT), 3)
                ok, frame = overview.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (64, 320, 3))
                for i, tile in enumerate(np.hsplit(frame, 4)):
                    self.assertAlmostEqual(tile.mean(), 30 + 30*i, delta=5)
            finally:
                overview.release()

    def test_missing_final_frames_are_reported_with_available_videos(self):
        with TemporaryDirectory() as tmp:
            writer = _VideoTracks(Path(tmp), fps=10)
            writer.append(0., jpeg_bundle(0))
            writer.append(.1, jpeg_bundle(10))
            result = writer.finish(None, dropped=0, start=0., end=1.)
            self.assertFalse(result['complete'])
            self.assertIn('early', result['error'])
            self.assertEqual(set(result['files']), set(TRACKS))

    def test_a_clock_jump_preserves_partial_videos(self):
        with TemporaryDirectory() as tmp:
            writer = _VideoTracks(Path(tmp), fps=10)
            writer.append(3., jpeg_bundle(0))
            with self.assertRaisesRegex(ValueError, 'stream gap') as error:
                writer.append(30., jpeg_bundle(30))
            result = writer.finish(str(error.exception), dropped=0, start=3., end=30.)
            self.assertFalse(result['complete'])
            self.assertEqual(result['frames'], 1)
            self.assertEqual(set(result['files']), set(TRACKS))


class OverviewComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.round_dir = Path(temp.name)

    def overview(self, variant, levels, first, action_start=None):
        directory = self.round_dir / variant
        directory.mkdir()
        path = directory / 'overview.mp4'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (256, 32))
        self.assertTrue(writer.isOpened())
        try:
            for value in levels:
                panels = [np.full((32, 64, 3), value + 6 * i, dtype=np.uint8) for i in range(4)]
                writer.write(cv2.hconcat(panels))
        finally:
            writer.release()
        path.chmod(0o664)
        report = dict(videos=dict(first_sim_time=first, fps=10, frames=len(levels)))
        if action_start is not None:
            report['action_start_sim_time'] = action_start
        (directory / 'results.json').write_text(json.dumps(report))

    def check_comparison(self, expected):
        path = write_overview_comparison(self.round_dir)
        self.assertEqual(path, self.round_dir / 'overview_comparison.mp4')
        self.assertEqual(path.stat().st_mode & 0o777, 0o664)
        labels = []
        for title in ('Before repair', 'After repair'):
            (w, h), baseline = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            template = np.full((h + baseline + 4, w + 4), 24, dtype=np.uint8)
            cv2.putText(template, title, (2, h + 2), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, 245, 2, cv2.LINE_AA)
            labels.append(template)
        capture = cv2.VideoCapture(str(path))
        try:
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), len(expected))
            self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 10)
            for top, bottom in expected:
                ok, frame = capture.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape, (160, 256, 3))
                for row, level, label in zip(np.vsplit(frame, 2), (top, bottom), labels):
                    title = cv2.cvtColor(row[:48], cv2.COLOR_BGR2GRAY)
                    match = cv2.matchTemplate(title, label, cv2.TM_CCOEFF_NORMED)
                    self.assertGreater(match.max(), .98)
                    for i, panel in enumerate(np.hsplit(row[48:], 4)):
                        self.assertAlmostEqual(panel.mean(), level + 6 * i, delta=9)
        finally:
            capture.release()

    def test_action_clock_alignment_pads_first_and_last_frames(self):
        self.overview('original', [35, 60, 85], first=2., action_start=2.2)
        self.overview('repaired', [130, 155, 180], first=51., action_start=51.)
        self.check_comparison([(35, 130), (60, 130), (85, 130), (85, 155), (85, 180)])

    def test_legacy_clocks_align_at_first_frame_and_preserve_original_tail(self):
        self.overview('original', [35, 60, 85], first=20.)
        self.overview('repaired', [130, 155], first=1., action_start=1.5)
        self.check_comparison([(35, 130), (60, 155), (85, 155)])

    def test_failed_regeneration_preserves_last_comparison(self):
        self.overview('original', [35, 60], first=0.)
        self.overview('repaired', [130, 155], first=2.)
        out = write_overview_comparison(self.round_dir)
        previous = out.read_bytes()
        report = self.round_dir / 'repaired/results.json'
        report.write_text(json.dumps({'videos': {'frames': 50}}))
        with self.assertRaisesRegex(ValueError, 'frame count'):
            write_overview_comparison(self.round_dir)
        self.assertEqual(out.read_bytes(), previous)
        self.assertEqual(list(self.round_dir.glob('.overview-*')), [])
