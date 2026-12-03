import errno
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from .. import container_workflow as launcher
from ..paths import host_path


class WorkflowInputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Path(tmp.name)/'checkout'
        self.workspace.mkdir()
        self.scratch = self.workspace/'scratch'
        self.scratch.mkdir()
        ctx = patch.object(launcher, 'WORKSPACE', self.workspace)
        ctx.start()
        self.addCleanup(ctx.stop)
        self.mounts = [(self.workspace, launcher.GUEST)]

    def test_mounted_input_and_cli_with_spaces(self):
        source = self.workspace/'research data'
        source.mkdir()
        mappings = self.mounts.copy()
        guest = launcher.visible_input(source, self.mounts, self.scratch, mappings)
        args = launcher.workflow_parser().parse_args(['repair_and_replay', '--origin_data_path', str(source),
                                                     '--gui', 'true', '--repair_success', 'false'])
        forwarded = launcher.workflow_parser().parse_args(launcher.arguments(args, {'origin_data_path': guest}))
        self.assertEqual(guest, launcher.GUEST/'research data')
        self.assertEqual(forwarded.origin_data_path, guest)
        self.assertEqual((forwarded.gui, forwarded.repair_success), ('true', 'false'))
        self.assertFalse(any(self.scratch.iterdir()))

    def test_unmounted_bag_stages_siblings_and_preserves_provenance(self):
        source = self.workspace.parent/'auto_sort_box_20261126_192857/success/round_0001'
        source.mkdir(parents=True)
        bag = source/'episode.bag'
        bag.write_bytes(b'original')
        (source/'plan.json').write_text('{}')
        for selection in (bag, source):
            mappings = self.mounts.copy()
            guest = launcher.visible_input(selection, self.mounts, self.scratch, mappings)
            staged = self.workspace / guest.relative_to(launcher.GUEST)
            directory = staged.parent if selection == bag else staged
            self.assertEqual((directory/'episode.bag').read_bytes(), b'original')
            self.assertTrue((directory/'plan.json').is_file())
            encoded = json.dumps([(str(h), str(g)) for h, g in mappings])
            with patch.dict(os.environ, {'KUAVO_WORKFLOW_PATHS': encoded}):
                self.assertEqual(host_path(guest), selection)

    def test_replay_passes_distinct_external_roots_without_touching_media(self):
        base = self.workspace.parent
        source = base/'source data'/'batch'
        repaired = base/'repaired data'/'batch'
        source.mkdir(parents=True)
        repaired.mkdir(parents=True)
        for root in (source, repaired):
            (root/'same.bag').write_text(root.parent.name)
            (root/'cam_h.mp4').write_bytes(b'video')
        args = launcher.workflow_parser().parse_args(['replay', '--origin_data_path', str(source),
                                                     '--repaired_data_path', str(repaired)])
        def check_command(cmd, **kwargs):
            pos = cmd.index('replay')
            forwarded = launcher.workflow_parser().parse_args(cmd[pos:])
            env = next(arg.split('=', 1)[1] for arg in cmd if arg.startswith('KUAVO_WORKFLOW_PATHS='))
            with patch.dict(os.environ, KUAVO_WORKFLOW_PATHS=env):
                self.assertEqual(host_path(forwarded.origin_data_path), source)
                self.assertEqual(host_path(forwarded.repaired_data_path), repaired)
            inputs = (forwarded.origin_data_path, forwarded.repaired_data_path)
            original_view, repaired_view = (self.workspace/path.relative_to(launcher.GUEST) for path in inputs)
            self.assertTrue((original_view/'same.bag').samefile(source/'same.bag'))
            self.assertTrue((repaired_view/'same.bag').samefile(repaired/'same.bag'))
            self.assertTrue((original_view/'cam_h.mp4').is_file())
            self.assertFalse((repaired_view/'cam_h.mp4').exists())
            return Mock(wait=Mock(return_value=0))
        info = [{'Mounts': [{'Type': 'bind', 'Source': str(self.workspace), 'Destination': str(launcher.GUEST)}]}]
        with patch.object(launcher, 'check_runtime', return_value=launcher.CONTAINER), \
                patch.object(launcher.subprocess, 'check_output', return_value=json.dumps(info)), \
                patch.object(launcher.subprocess, 'Popen', side_effect=check_command):
            self.assertEqual(launcher.run_in_container(args), 0)
        self.assertFalse(any((self.workspace/'rosbag').iterdir()))
        self.assertEqual((source/'same.bag').read_text(), 'source data')
        self.assertEqual((repaired/'same.bag').read_text(), 'repaired data')

    def test_repair_staging_without_hardlinks_omits_video_but_keeps_inputs(self):
        root = self.workspace.parent/'original'
        root.mkdir()
        (root/'episode.bag').write_bytes(b'bag')
        (root/'cam_r.mp4').write_bytes(b'video')
        (root/'plan.json').write_bytes(b'{}')
        with patch.object(os, 'link', side_effect=OSError(errno.EXDEV, 'different filesystem')):
            guest = launcher.visible_input(root, self.mounts, self.scratch, [], include_videos=False)
        staged = self.workspace/guest.relative_to(launcher.GUEST)
        self.assertEqual({p.name for p in staged.iterdir()}, {'plan.json', 'episode.bag'})
        self.assertEqual((staged/'episode.bag').read_bytes(), b'bag')
        self.assertFalse((staged/'episode.bag').samefile(root/'episode.bag'))
        self.assertTrue((root/'cam_r.mp4').is_file())

    def test_host_absolute_symlink_inside_mount_is_dereferenced(self):
        source = self.workspace/'batch'
        source.mkdir()
        file = self.workspace/'raw.bag'
        file.write_bytes(b'original')
        (source/'episode.bag').symlink_to(file)
        guest = launcher.visible_input(source, self.mounts, self.scratch, [])
        staged = self.workspace / guest.relative_to(launcher.GUEST)
        self.assertEqual((staged/'episode.bag').read_bytes(), b'original')
        self.assertFalse((staged/'episode.bag').is_symlink())
