"""Relabel S400062 ROS1 recordings with one measured 6D contact prior per episode."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from .episode_bag import process_episode
from .paths import (COMMAND_PROFILES, DEFAULT_PROFILE, GRASP_PROFILES, LEGACY_METHODS,
                    REPAIRED_RESULTS, REPAIR_METHODS, collection_timestamp, own_output, repair_output,
                    repair_source_digest, repair_source_files)


REPAIR_FILES = ('episode_repaired.bag', 'report.json', 'train_actions.npz')
ALL_REPAIR_FILES = (*REPAIR_FILES, 'repair_annotations.json')


def add_batch_arguments(parser):
    parser.add_argument('source', type=Path, help='Original bag, success/failure split, or collection root')
    parser.add_argument('output', type=Path, nargs='?', help='Optional exact output directory. Default: '
                        'results/repaired_results/auto_sort_box_<collection timestamp>_repaired_<command_profile>')
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument('--annotations', type=Path, help='Annotation JSON or directory of round_XXXX.json files')
    stage.add_argument('--collector-stages', action='store_true', help='Use recorded collector stage names')
    parser.add_argument('--require-visual', action='store_true', help='Require annotated bilateral visual stability')
    parser.add_argument('--mapper-shoulder', type=float, nargs=3, metavar=('X', 'Y', 'Z'), default=(0., .15, .42))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--group', choices=('all', 'success', 'failure'), default='all',
                        help='Original collection group to repair (default: both)')
    parser.add_argument('--command_profile', choices=COMMAND_PROFILES, default=DEFAULT_PROFILE,
                        help='Select the command repair algorithm (default: relative_pose_correction)')
    parser.add_argument('--skip-replay', action='store_true', help=argparse.SUPPRESS)
    # Existing 6D commands may spell out the now-unique mode.
    parser.add_argument('--prior-mode', choices=('episode',), help=argparse.SUPPRESS)


def original_bags(source):
    splits = [source / group for group in ('success', 'failure') if (source / group).is_dir()]
    if splits:
        bags = [bag for split in splits for bag in sorted(split.glob('round_*/episode.bag'))]
    elif source.is_file():
        bags = [source]
    else:
        bags = sorted(source.glob('round_*/episode.bag'))
    return bags


def round_key(bag):
    group = bag.parent.parent.name
    return Path(group, bag.parent.name) if group in ('success', 'failure') else Path(bag.parent.name)


def batch_inputs(args, parser):
    source = args.source.resolve()
    try:
        timestamp = collection_timestamp(source)
    except ValueError as exc:
        if args.output is None:
            parser.error(str(exc))
        timestamp = None  # Standalone, unnamed inputs can still use an explicit destination.
    output = (args.output or repair_output(REPAIRED_RESULTS, timestamp, args.command_profile)).absolute()
    if output.is_symlink() or (output.exists() and (args.output is not None or not output.is_dir())):
        parser.error(f'Output already exists: {output}. Select a new output directory to preserve both archives.')
    output = output.resolve()
    input_root = source.parent if source.is_file() else source
    if output == input_root or input_root in output.parents or output in input_root.parents:
        parser.error(f'Input and output trees must be separate: {input_root}, {output}')
    paired_input = source.is_dir() and (source / 'manifest.json').is_file()
    if paired_input:
        manifest = json.loads((source / 'manifest.json').read_text())
        # Layout 2 explicitly stores the untouched episode.bag beside the
        # previous episode_repaired.bag. Older layouts may use episode.bag
        # for the repaired recording, so they cannot supply original actions.
        if args.command_profile not in GRASP_PROFILES or manifest.get('layout_version') != 2:
            parser.error('Use the original collection as input. A layout-2 paired archive can also be used with '
                         + ', '.join(GRASP_PROFILES) + '.')
    bags = original_bags(source)
    if args.group != 'all':
        bags = [bag for bag in bags if bag.parent.parent.name == args.group]
    if not bags or args.workers < 1:
        parser.error(f'Expected original input bag(s) for group {args.group} and a positive worker count')
    labels = args.annotations.resolve() if args.annotations else None
    if labels and (not labels.exists() or (len(bags) > 1 and not labels.is_dir())):
        parser.error('Batch mode needs a directory with one stage document per episode')
    episodes = []
    for bag in bags:
        annotation = labels / (bag.parent.name + '.json') if labels and labels.is_dir() else labels
        if annotation and not annotation.is_file():
            parser.error(f'Missing episode annotation: {annotation}')
        if not paired_input and any(
                (bag.parent / name).exists() for name in ALL_REPAIR_FILES):
            parser.error(f'Original round already contains a repair artifact: {bag.parent}')
        episodes.append((bag, round_key(bag), annotation))
    return output, timestamp, episodes


def source_revision(bag):
    """Detect source rewrites or replacements while workers read the original in place."""
    revisions = {}
    for name, path in repair_source_files(bag).items():
        st = path.stat()
        revisions[name] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return revisions


@contextmanager
def archive_lock(output):
    """Existing batches may receive another group; serialize those publications."""
    if not output.exists():
        # rename() will refuse to overwrite a completed batch from a concurrent first run.
        yield False
        return
    fd = os.open(output, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield True
    finally:
        os.close(fd)


def existing_rows(output, settings, episodes, source, group, current):
    """Reuse only matching sources. Version 2 archives keep their existing paired layout."""
    manifest = json.loads((output / 'manifest.json').read_text())
    manifest['method'] = LEGACY_METHODS.get(manifest.get('method'), manifest.get('method'))
    version = manifest.get('layout_version')
    if version not in (2, 3) or any(manifest.get(key) != value for key, value in settings.items()):
        raise ValueError(f'已有修复目录的批次或修复参数不匹配：{output}')
    rows = {r['directory']: r for r in manifest['episodes']}
    pending = manifest.get('unrepaired_source_sha256', {})
    known = dict(pending)
    if version == 3:
        known.update((key, row['source_sha256']) for key, row in rows.items())
    if source.is_dir():
        roots = ('success', 'failure') if group == 'all' else (group,)
        if source.name in ('success', 'failure'):
            roots = (source.name,)
        for split in roots:
            archived = ({p.parent.relative_to(output).as_posix() for p in (output / split).glob('round_*/episode.bag')}
                        if version == 2 else {key for key in known if key.startswith(split + '/')})
            requested = {key for key in current if key.startswith(split + '/')}
            if archived and archived != requested:
                raise ValueError(f'所选分组与已有归档中的原始轮次不一致：{source}')
    for _, directory, annotation in episodes:
        key = directory.as_posix()
        archive = output / directory
        expected = repair_source_digest(archive / 'episode.bag') if version == 2 else known.get(key)
        if expected is not None and expected != current[key]:
            raise ValueError(f'原始数据与已有修复记录的输入指纹不一致：{directory}')
        if key in rows:
            if not all((archive / name).is_file() for name in REPAIR_FILES):
                raise ValueError(f'已有修复结果缺少文件：{archive}')
            if annotation and annotation.read_bytes() != (archive / 'repair_annotations.json').read_bytes():
                raise ValueError(f'已有修复的阶段标注不一致：{archive}')
            (archive / '.repair-publishing').unlink(missing_ok=True)
    return version, rows, pending


def publish_additions(staging, output, jobs):
    """Publish only new repairs; readers discover them through the last atomic rename."""
    for _, directory, annotation in jobs:
        archive = output / directory
        files = ALL_REPAIR_FILES if annotation else REPAIR_FILES
        if not all((staging / directory / name).is_file() for name in files):
            raise ValueError(f'新修复产物不完整：{directory}')
        if not (archive / '.repair-publishing').exists() and any((archive / name).exists() for name in ALL_REPAIR_FILES):
            raise FileExistsError(f'归档存在未登记的修复产物：{archive}')
    for _, directory, annotation in jobs:
        archive = output / directory
        # If interrupted here, the next writer may finish this unpublished
        # round. Never replace a file belonging to a row in the manifest.
        archive.mkdir(parents=True, exist_ok=True)
        own_output(archive.parent)
        own_output(archive)
        (archive / '.repair-publishing').touch()
        for name in (ALL_REPAIR_FILES if annotation else REPAIR_FILES):
            (staging / directory / name).replace(archive / name)
    (staging / 'manifest.json').replace(output / 'manifest.json')
    for _, directory, _ in jobs:
        (output / directory / '.repair-publishing').unlink(missing_ok=True)


def show_progress(done, total, started=None, *, phase='修复'):
    filled = 20 * done // total
    bar = '#' * filled + '-' * (20 - filled)
    eta = '--:--:--'
    if done:
        seconds = round((time.monotonic() - started) * (total - done) / done)
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        eta = f'{hours:02d}:{minutes:02d}:{seconds:02d}'
    print(f'\r{phase} [{bar}] {done}/{total}  剩余 {eta}', file=sys.stderr, end='', flush=True)


def repair_batch(args, output, timestamp, episodes, extending):
    total = len(episodes)
    settings = dict(collection_timestamp=timestamp, method=REPAIR_METHODS[args.command_profile],
                    stage_source='collector_stage_string_only' if args.collector_stages else 'external_annotation',
                    position_only=False, require_visual=args.require_visual, mapper_shoulder=list(args.mapper_shoulder))
    show_progress(0, total, phase='校验')
    try:
        source = args.source.resolve()
        before = {bag: source_revision(bag) for bag, _, _ in episodes}
        current = {directory.as_posix(): repair_source_digest(bag) for bag, directory, _ in episodes}
        if extending:
            version, rows, pending = existing_rows(output, settings, episodes, source, args.group, current)
        else:
            version, rows = 3, {}
            # Remember the unselected group by hash so adding it later cannot silently
            # mix two different recordings with the same timestamp and round number.
            pending = {round_key(bag).as_posix(): repair_source_digest(bag) for bag in original_bags(source)
                       if round_key(bag).as_posix() not in current}
        jobs = [job for job in episodes if str(job[1]) not in rows]
        if not jobs:
            show_progress(total, total, time.monotonic())
            return
        with tempfile.TemporaryDirectory(dir=output.parent, prefix='.' + output.name + '-') as tmp:
            staging = Path(tmp) / 'batch'
            for _, directory, _ in jobs:
                (staging / directory).mkdir(parents=True)
            started = time.monotonic()
            show_progress(0, len(jobs))
            with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
                futures = {pool.submit(process_episode, (bag, staging / directory, annotation, args)): directory
                           for bag, directory, annotation in jobs}
                for done, future in enumerate(as_completed(futures), 1):
                    directory = futures[future]
                    try:
                        row = future.result()
                    except Exception as exc:
                        for other in futures:
                            other.cancel()
                        raise RuntimeError(f'修复 {directory} 失败: {exc}') from exc
                    key = directory.as_posix()
                    row['directory'] = key
                    row['source_sha256'] = current[key]
                    pending.pop(key, None)
                    rows[key] = row
                    if done < len(jobs):
                        show_progress(done, len(jobs), started)
            ordered = sorted(rows.values(), key=lambda r: (r['source_group'] != 'success', r['directory']))
            selected = {round_key(bag).as_posix() for bag in original_bags(source)
                        if args.group == 'all' or bag.parent.parent.name == args.group}
            if selected != current.keys() or any(source_revision(bag) != rev for bag, rev in before.items()):
                raise ValueError('修复期间原始录制或场景信息已改变，请在采集结束后重试')
            manifest = dict(settings, layout_version=version, total=len(rows),
                            repaired=sum(r['tcp_edits'] > 0 for r in ordered), episodes=ordered)
            if version == 3:
                manifest['unrepaired_source_sha256'] = pending
            (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
            own_output(staging, tree=True)
            if extending:
                publish_additions(staging, output, jobs)
            else:
                staging.rename(output)
        show_progress(len(jobs), len(jobs), started)
    finally:
        print(file=sys.stderr, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_batch_arguments(parser)
    parser.add_argument('--use-recorded-orientation', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    output, timestamp, episodes = batch_inputs(args, parser)
    if not output.parent.is_dir():
        output.parent.mkdir(parents=True, exist_ok=True)
        own_output(output.parent)
    with archive_lock(output) as extending:
        if extending and args.output is not None:
            parser.error(f'Output already exists: {output}')
        repair_batch(args, output, timestamp, episodes, extending)
    return output


if __name__ == '__main__':
    main()
