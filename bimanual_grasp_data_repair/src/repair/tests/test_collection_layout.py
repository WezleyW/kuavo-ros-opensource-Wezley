import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .. import observed_bags, episode_bag
from ..episode_bag import original_execution_outcome
from ..paths import collection_timestamp, input_digest, repair_source_digest


class CollectionLayoutTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.batch = self.root / 'auto_sort_box_20261117_155536'
        self.bag = self.batch / 'success/round_0001/episode.bag'
        self.bag.parent.mkdir(parents=True)
        self.bag.write_bytes(b'original bag')
        (self.bag.parent / 'plan.json').write_text('{}')
        (self.batch / 'summary.json').write_text('{}')
        failed = self.batch / 'failure/round_0002'
        failed.mkdir(parents=True)
        (failed / 'result.json').write_text('{}')
        self.parser = argparse.ArgumentParser()
        observed_bags.add_batch_arguments(self.parser)
        default = patch.object(observed_bags, 'REPAIRED_RESULTS', self.root / 'repaired_results')
        default.start()
        self.addCleanup(default.stop)

    def inputs(self, *args):
        options = self.parser.parse_args([*map(str, args), '--collector-stages'])
        return observed_bags.batch_inputs(options, self.parser)

    def test_repair_outputs_only_repairs_and_keeps_collection_in_place(self):
        for name in ('cam_h.mp4', 'cam_l.mp4', 'cam_r.mp4', 'third_person.mp4', 'overview.mp4'):
            (self.bag.parent / name).write_bytes(b'video')
        before = {p: p.read_bytes() for p in self.batch.rglob('*') if p.is_file()}
        output, _ = self.repair_groups('all')
        self.assertEqual(output.name, 'auto_sort_box_20261117_155536_repaired_relative_pose_correction')
        files = {p.relative_to(output).as_posix() for p in output.rglob('*') if p.is_file()}
        self.assertEqual(files, {'manifest.json', *('success/round_0001/' + n for n in observed_bags.REPAIR_FILES)})
        self.assertFalse(any(p.is_symlink() for p in output.rglob('*')))
        self.assertEqual(before, {p: p.read_bytes() for p in self.batch.rglob('*') if p.is_file()})
        manifest = json.loads((output / 'manifest.json').read_text())
        self.assertEqual(manifest['layout_version'], 3)
        self.assertEqual(manifest['episodes'][0]['source_sha256'], repair_source_digest(self.bag))

    def test_split_and_single_bag_keep_group_and_use_original_bag(self):
        for idx, source in enumerate((self.bag.parent.parent, self.bag)):
            target = self.root / f'case_{idx}'
            _, timestamp, jobs = self.inputs(source, target)
            self.assertEqual(timestamp, '20261117_155536')
            self.assertEqual(jobs, [(self.bag, Path('success/round_0001'), None)])

    def test_existing_and_recursive_destinations_are_refused(self):
        with redirect_stderr(io.StringIO()):
            for existing in (self.batch / 'success', self.batch / 'new_output'):
                with self.assertRaises(SystemExit):
                    self.inputs(self.batch, existing)

    def test_grasp_profiles_use_only_originals_in_paired_archive(self):
        manifest = self.batch/'manifest.json'
        manifest.write_text(json.dumps({'layout_version': 2}))
        previous = self.bag.with_name('episode_repaired.bag')
        previous.write_bytes(b'previous repaired actions')
        (self.bag.parent/'report.json').write_text('{}')
        landing_out, _, landing_jobs = self.inputs(self.batch, '--command_profile', 'endpoint_fixed_grasp')
        self.assertEqual([job[0] for job in landing_jobs], [self.bag])
        target, _, jobs = self.inputs(self.batch, '--command_profile', 'fitted_path_grasp')
        self.assertNotEqual(landing_out, target)
        self.assertEqual([job[0] for job in jobs], [self.bag])
        self.assertEqual(previous.read_bytes(), b'previous repaired actions')
        manifest.write_text(json.dumps({'layout_version': 1}))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.inputs(self.batch, '--command_profile', 'fitted_path_grasp')

    def test_parallel_repair_keeps_manifest_order_and_only_prints_one_progress_line(self):
        second = self.batch / 'failure/round_0002/episode.bag'
        second.touch()
        (self.bag.parent / 'episode_scene.xml').touch()
        output = self.root / 'verified_output'
        argv = ['repair', str(self.batch), str(output), '--collector-stages', '--workers', '2']
        progress = io.StringIO()

        def process(job):
            source = job[0]
            return {'episode': source.parent.name, 'source_group': source.parent.parent.name,
                    'status': 'repaired', 'tcp_edits': 1, 'ik_edits': 1}

        with patch.object(observed_bags.sys, 'argv', argv), redirect_stderr(progress), \
             patch.object(observed_bags, 'ProcessPoolExecutor', ThreadPoolExecutor), \
             patch.object(observed_bags, 'as_completed', lambda futures: reversed(tuple(futures))), \
             patch.object(observed_bags, 'process_episode', process), patch('subprocess.run') as run:
            observed_bags.main()
        run.assert_not_called()
        rows = json.loads((output / 'manifest.json').read_text())['episodes']
        self.assertEqual([r['directory'] for r in rows], ['success/round_0001', 'failure/round_0002'])
        line = progress.getvalue()
        self.assertEqual(line.count('\n'), 1)
        self.assertIn('0/2', line)
        self.assertRegex(line, r'1/2  剩余 \d+:\d+:\d+')
        self.assertTrue(line.endswith('2/2  剩余 00:00:00\n'))

    def repair_groups(self, group, *, fail=False, options=()):
        calls = []

        def worker(job):
            bag, directory, annotation, _ = job
            calls.append(str(directory.relative_to(directory.parents[1])))
            self.assertFalse((directory / 'episode.bag').exists())
            self.assertTrue(bag.is_file())
            if fail:
                raise ValueError('worker stopped')
            for name in ('episode_repaired.bag', 'train_actions.npz', 'report.json'):
                (directory / name).write_bytes(bag.read_bytes() + name.encode())
            if annotation:
                (directory / 'repair_annotations.json').write_bytes(annotation.read_bytes())
            return dict(episode=bag.parent.name, source_group=bag.parent.parent.name, tcp_edits=1, status='repaired')

        with patch.object(observed_bags, 'ProcessPoolExecutor', ThreadPoolExecutor), \
             patch.object(observed_bags, 'process_episode', worker), redirect_stderr(io.StringIO()):
            output = observed_bags.main([str(self.batch), '--group', group, '--collector-stages', *options])
        return output, calls

    def test_separate_repairs_share_the_archive_and_preserve_completed_groups(self):
        failed = self.batch / 'failure/round_0002/episode.bag'
        failed.write_bytes(b'failed original bag')
        output, calls = self.repair_groups('failure')
        self.assertEqual(calls, ['failure/round_0002'])
        self.assertFalse((output / 'success/round_0001').exists())
        previous = output / 'failure/round_0002/episode_repaired.bag'
        original_stat = previous.stat()
        manifest = output / 'manifest.json'
        self.assertEqual(json.loads(manifest.read_text())['total'], 1)
        # Simulate interruption after publishing a new bag but before publishing the manifest.
        pending = output / 'success/round_0001'
        pending.mkdir(parents=True)
        (pending / '.repair-publishing').touch()
        (pending / 'episode_repaired.bag').write_bytes(b'interrupted publication')
        self.assertEqual(self.repair_groups('all')[1], ['success/round_0001'])
        self.assertFalse((pending / '.repair-publishing').exists())
        self.assertNotEqual((pending / 'episode_repaired.bag').read_bytes(), b'interrupted publication')
        after = previous.stat()
        self.assertEqual((after.st_ino, after.st_mtime_ns), (original_stat.st_ino, original_stat.st_mtime_ns))
        rows = json.loads(manifest.read_text())['episodes']
        self.assertEqual([r['directory'] for r in rows], ['success/round_0001', 'failure/round_0002'])
        previous_manifest = manifest.stat()
        self.assertEqual(self.repair_groups('all')[1], [])
        self.assertEqual(manifest.stat().st_mtime_ns, previous_manifest.st_mtime_ns)

    def test_addition_failure_and_mismatched_inputs_cannot_replace_previous_result(self):
        failed = self.batch / 'failure/round_0002/episode.bag'
        failed.write_bytes(b'failed original')
        output, _ = self.repair_groups('success')
        manifest = output / 'manifest.json'
        published = manifest.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'worker stopped'):
            self.repair_groups('failure', fail=True)
        self.assertFalse((output / 'failure/round_0002/episode_repaired.bag').exists())
        with self.assertRaisesRegex(ValueError, '参数不匹配'):
            self.repair_groups('all', options=['--require-visual'])
        failed.write_bytes(b'edited original')
        with self.assertRaisesRegex(ValueError, '指纹不一致'):
            self.repair_groups('failure')
        self.assertEqual(manifest.read_bytes(), published)
        self.assertFalse((output / 'failure/round_0002').exists())
        self.assertEqual(failed.read_bytes(), b'edited original')

    def test_changed_completed_source_and_metadata_are_rejected(self):
        output, _ = self.repair_groups('success')
        first = (output / 'manifest.json').read_bytes()
        self.bag.with_name('initial_state.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, '指纹不一致'):
            self.repair_groups('success')
        self.assertEqual((output / 'manifest.json').read_bytes(), first)
        self.bag.with_name('initial_state.json').unlink()
        self.bag.write_bytes(b'different original bag')
        with self.assertRaisesRegex(ValueError, '指纹不一致'):
            self.repair_groups('success')

    def test_legacy_paired_output_can_be_extended_with_matching_originals(self):
        failed = self.batch / 'failure/round_0002/episode.bag'
        failed.write_bytes(b'failed')
        output, _ = self.repair_groups('success')
        manifest = json.loads((output / 'manifest.json').read_text())
        manifest['layout_version'] = 2
        del manifest['episodes'][0]['source_sha256'], manifest['unrepaired_source_sha256']
        (output / 'manifest.json').write_text(json.dumps(manifest))
        for src in [self.bag, self.bag.parent/'plan.json', failed, failed.parent/'result.json']:
            dst = output / src.relative_to(self.batch)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
        self.assertEqual(self.repair_groups('all')[1], ['failure/round_0002'])
        self.assertEqual(json.loads((output/'manifest.json').read_text())['layout_version'], 2)
        self.assertEqual((output/'failure/round_0002/episode.bag').read_bytes(), b'failed')
        self.assertEqual(self.repair_groups('all')[1], [])

    def test_empty_selected_split_does_not_repair_the_other_split(self):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.inputs(self.batch, '--group', 'failure')
        self.assertFalse((self.root/'repaired_results').exists())

    def test_original_replay_verdict_takes_priority_only_for_matching_inputs(self):
        directory = self.bag.parent
        (directory/'episode_scene.xml').write_text('<mujoco/>')
        (directory/'result.json').write_text(json.dumps(dict(success=True, physical_success=True)))
        key = 'success/round_0001'
        result = self.root/'results/replay_results/replay_after_repair__20261117_155536'/key/'original/results.json'
        result.parent.mkdir(parents=True)
        replay = dict(episode=key, variant='original', status='task_failure', success=False,
                      input_sha256=input_digest(self.bag, directory))
        with patch.object(episode_bag, 'RESEARCH', self.root):
            result.write_text(json.dumps(replay))
            self.assertEqual(original_execution_outcome(self.bag, directory)['outcome'], 'failure')
            aligned = self.root/'results/replay_results/replay_after_repair__20261117_155536__aligned_v1'/key/'original/results.json'
            aligned.parent.mkdir(parents=True)
            aligned.write_text(json.dumps(dict(replay, status='success', success=True)))
            self.assertEqual(original_execution_outcome(self.bag, directory)['file'], str(aligned))
            aligned.unlink()
            result.write_text(json.dumps(dict(replay, source='collection')))
            self.assertEqual(original_execution_outcome(self.bag, directory)['source'], 'collection')
            named = self.root/'results/replay_results/replay_after_repair__20261117_155536_endpoint_fixed_grasp'/key/'original/results.json'
            named.parent.mkdir(parents=True)
            named.write_text(json.dumps(replay))
            self.assertEqual(original_execution_outcome(self.bag, directory)['file'], str(named))
            result.write_text(json.dumps(replay))
            (directory/'episode_scene.xml').write_text('<mujoco model="different"/>')
            self.assertEqual(original_execution_outcome(self.bag, directory)['outcome'], 'success')
            (directory/'result.json').write_text(json.dumps(dict(success=False, recorder_error='timeout')))
            self.assertEqual(original_execution_outcome(self.bag, directory)['outcome'], 'unknown')

    def test_custom_collection_recovers_timestamp_from_config(self):
        custom = self.root / 'custom'
        self.batch.rename(custom)
        (custom / 'config.json').write_text(json.dumps({'collection_timestamp': '20261117_155537'}))
        self.assertEqual(collection_timestamp(custom / 'success/round_0001/episode.bag'), '20261117_155537')
        self.assertEqual(collection_timestamp('/archive/20261117_155536/success'), '20261117_155536')
