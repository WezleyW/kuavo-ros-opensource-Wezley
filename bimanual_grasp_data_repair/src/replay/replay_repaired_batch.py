#!/usr/bin/env python3
"""Batch-test repaired sort-box joint actions in MuJoCo simulations."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'src.replay'

from ..repair.paths import (COMMAND_PROFILES, DEFAULT_PROFILE, GRASP_PROFILES, LEGACY_METHODS, RESEARCH, WORKSPACE,
                            collection_timestamp, file_sha256, host_path, input_digest, own_output, repair_output,
                            repair_source_digest, repair_source_files)
from . import ReferencePublishTimeout
from .worker_runtime import DOCKER_WS, check_runtime, interrupt_worker, worker_path
from .replay_placement import PLACEMENT_PROTOCOL, REPLAY_PLACEMENT_PROTOCOL
from .replay_video import TRACKS, ensure_overview_strip, write_overview_comparison

sys.path.insert(0, str(WORKSPACE/'src/kuavo_sim_scenarios/scripts'))
from episode_initial_state import PROTOCOL as INITIAL_STATE_PROTOCOL, read_initial_state

VARIANTS = ('original', 'repaired')
MAX_PUBLISH_ATTEMPTS = 3
COMPARISON_LAYOUT_VERSION = 3  # Two rows of four cameras with English captions.
# Positional shell arguments carry paths. The PID remains valid across exec so
# Ctrl+C can ask the owning Python worker to shut down its ROS process groups.
RUN_WORKER = '''
set -e
printf '%s\n' "$$" > "$2"
cd "$1"
source installed/setup.bash
source devel/setup.bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ROBOT_VERSION=400062 KUAVO_RUNTIME_PARTITION=0
shift 2
exec /usr/bin/python3 -u -m bimanual_grasp_data_repair.src.replay.replay_repaired_round "$@"
'''


def default_dataset():
    results = RESEARCH / 'results'
    candidates = []
    for parent in (results / 'repaired_results', results):
        for path in parent.glob('auto_sort_box_*/manifest.json'):
            directory = path.parent
            try:
                stamp = collection_timestamp(directory)
            except ValueError:
                continue
            candidates.append((stamp, directory == repair_output(parent, stamp, DEFAULT_PROFILE),
                               '_repaired' in directory.name,
                               parent == results / 'repaired_results', directory))
    if not candidates:
        raise FileNotFoundError('尚未找到修复清单；请先运行修复，或用 --dataset 指定修复目录')
    return max(candidates)[-1]


def select_episodes(dataset, manifest, group, rounds):
    selected, skipped, known = [], {}, set()
    for row in manifest['episodes']:
        split, name = row['source_group'], row['episode']
        if split not in ('success', 'failure') or not re.fullmatch(r'round_[0-9]+', name):
            raise ValueError(f'Invalid episode identity: {split}/{name}')
        key = f'{split}/{name}'
        if key in known:
            raise ValueError(f'Duplicate manifest entry: {key}')
        known.add(key)
        if (group != 'all' and split != group) or (rounds and name not in rounds and key not in rounds):
            continue
        if row['status'] == 'repaired' or (manifest.get('layout_version', 1) >= 2 and row['status'] == 'no_edit'):
            episode = (dataset / row['directory']).resolve()
            episode.relative_to(dataset)
            if (episode.name != name or
                    (manifest.get('layout_version', 1) >= 2 and Path(row['directory']) != Path(key))):
                raise ValueError(f'Round directory mismatch for {key}: {episode}')
            selected.append((key, episode))
        else:
            skipped[key] = row['status']
    unknown = [name for name in rounds if name not in known and not any(k.split('/')[1] == name for k in known)]
    if unknown:
        raise ValueError('找不到指定轮次：' + ', '.join(unknown))
    return selected, skipped


def resolve_recorded_path(value):
    """Resolve the same recording after moving the checkout or using its bind mount."""
    recorded = Path(value)
    for host, guest in json.loads(os.environ.get('KUAVO_WORKFLOW_PATHS', '[]')):
        try:
            mapped = Path(guest) / recorded.relative_to(host)
        except ValueError:
            continue
        if mapped.exists():
            return mapped.resolve()
    if recorded.exists():
        return recorded.resolve()
    parts = recorded.parts
    if RESEARCH.name in parts:
        return RESEARCH.joinpath(*parts[parts.index(RESEARCH.name) + 1:])
    for checkout in (WORKSPACE.name, 'kuavo_ws', 'kuavo-ros-opensource'):
        if checkout in parts:
            local = WORKSPACE.joinpath(*parts[parts.index(checkout) + 1:])
            if local.exists():
                return local
    return recorded


def origin_dataset(path, stamp):
    origin = path.expanduser().resolve(strict=True)
    if origin.is_file():
        origin = origin.parent
    if origin.name.startswith('round_') and origin.parent.name in ('success', 'failure'):
        origin = origin.parent
    if origin.name in ('success', 'failure'):
        origin = origin.parent
    if (origin/'manifest.json').is_file() and json.loads((origin/'manifest.json').read_text()).get('layout_version') != 2:
        raise ValueError(f'原始数据路径应指向含原始 episode.bag 的采集批次：{origin}')
    try:
        original_stamp = collection_timestamp(origin)
    except ValueError:
        original_stamp = None  # Renamed datasets are matched by per-round evidence below.
    if original_stamp and stamp and original_stamp != stamp:
        raise ValueError(f'原始批次时间戳 {original_stamp} 与修复批次 {stamp} 不匹配')
    return origin


def input_paths(key, episode, variant, layout, origin=None):
    if origin is not None:
        round_dir = origin/key
        repaired_name = 'episode_repaired.bag' if layout >= 2 else 'episode.bag'
        bag = round_dir/'episode.bag' if variant == 'original' else episode/repaired_name
    elif layout == 3:
        raise ValueError('此修复目录只保存修复产物，必须指定 --origin_data_path 原始采集批次')
    elif layout == 2:
        bag = episode / ('episode.bag' if variant == 'original' else 'episode_repaired.bag')
        round_dir = episode
    else:
        report = json.loads((episode / 'report.json').read_text())
        source = resolve_recorded_path(report['source'])
        round_dir = source.parent
        if (round_dir.parent.name, round_dir.name) != tuple(key.split('/')):
            raise ValueError(f'原始场景与本轮不匹配：{round_dir}')
        bag = source if variant == 'original' else episode / 'episode.bag'
    for path in (bag, round_dir/'plan.json', round_dir/'episode_scene.xml'):
        if not path.is_file():
            raise FileNotFoundError(path)
    return bag, round_dir


def verify_origin(key, episode, layout, origin, row):
    """Verify the original recording before publishing or reusing any comparison."""
    bag, _ = input_paths(key, episode, 'original', layout, origin)
    source = repair_source_digest(bag)
    if layout == 3:
        expected = row.get('source_sha256')
        if not expected or source != expected:
            raise ValueError(f'{key} 的原始 bag 或采集文件与修复时的 SHA-256 不匹配')
    else:
        if layout == 2:
            recorded = episode/'episode.bag'
        else:
            report = json.loads((episode/'report.json').read_text())
            recorded = resolve_recorded_path(report['source'])
        if recorded.is_file():
            historical = repair_source_files(recorded)
            actual = repair_source_files(bag)
            if historical.keys() != actual.keys() or any(
                    not path.samefile(actual[name]) and file_sha256(path) != source[name]
                    for name, path in historical.items()):
                raise ValueError(f'{key} 的原始输入与旧版修复使用的采集文件不匹配')
        else:
            # Old reports lack checksums. For an archive that has moved, verify
            # the exact first ROS receipt time used by the repair on its native clock.
            import rosbag
            report = json.loads((episode/'report.json').read_text())
            with rosbag.Bag(str(bag)) as stream:
                first = min(index.time.to_nsec() for entries in stream._connection_indexes.values()
                            for index in entries[:1])
            if first != report.get('bag_start_ns'):
                raise ValueError(f'{key} 的原始 bag 首帧时间与旧版修复报告不匹配')
    return {k: v for k, v in source.items() if k != 'result.json'}


def replay_inputs(key, episode, variant, layout, origin, verified):
    bag, source_round = input_paths(key, episode, variant, layout, origin)
    if verified is None:
        hashes = input_digest(bag, source_round)
    else:
        # Match the existing replay-cache schema without rereading a large raw
        # bag for each variant. The result.json hash was used for pairing only.
        hashes = dict(verified)
        if variant == 'repaired':
            hashes['preparation_episode.bag'] = hashes.pop('episode.bag')
            hashes[bag.name] = file_sha256(bag)
    return bag, source_round, hashes


def stage_docker_inputs(bag, round_dir, temporary):
    """Expose just the active round to the existing workspace bind mount."""
    bag = bag.resolve(strict=True)
    round_dir = round_dir.resolve(strict=True)
    original = (round_dir/'episode.bag').resolve(strict=True)
    inputs = [round_dir/name for name in ('episode.bag', 'episode_scene.xml', 'plan.json')]
    inputs.extend(path for path in (round_dir/'initial_state.json', round_dir/'result.json') if path.is_file())
    if WORKSPACE not in round_dir.parents or any(path.is_symlink() for path in inputs):
        # The collector expands scene includes and stores absolute container mesh
        # paths. Preserve the exact XML (and its checkpoint digest) when staging.
        staged = temporary/'source_round'
        staged.mkdir()
        for path in inputs:
            shutil.copy2(path, staged/path.name)
        round_dir = staged
    if bag == original:
        bag = round_dir/'episode.bag'
    elif WORKSPACE not in bag.parents:
        # In legacy archives both bags can be named episode.bag. The source bag
        # conditions startup; the independent action bag drives the replay.
        staged_bag = temporary/'action.bag'
        shutil.copy2(bag, staged_bag)
        bag = staged_bag
    return bag, round_dir


def replay_one(bag, round_dir, destination, temporary, container, port, paired, gui=False, *, trace_joints=None):
    """Launch one fresh worker. Include worker startup diagnostics in its ros.log."""
    pidfile = temporary / 'worker.pid'
    workspace = DOCKER_WS if container else WORKSPACE
    if trace_joints is None:
        report = bag.parent/'report.json'
        method = json.loads(report.read_text()).get('method', '') if report.is_file() else ''
        method = LEGACY_METHODS.get(method, method)
        trace_joints = method.rsplit('_v', 1)[0] in GRASP_PROFILES or method.startswith('measured_path_')
    if container:
        bag, round_dir = stage_docker_inputs(bag, round_dir, temporary)
    args = ['bash', '-c', RUN_WORKER, 'replay', str(workspace), worker_path(pidfile, container),
            '--bag', worker_path(bag, container), '--round-dir', worker_path(round_dir, container),
            '--out', worker_path(destination, container), '--port', str(port),
            '--paired-initial-state', worker_path(paired, container), '--gui', 'true' if gui else 'false']
    if trace_joints:
        args.append('--trace-joints')
    if container:
        docker_args = ['docker', 'exec']
        if gui and os.environ.get('DISPLAY'):
            docker_args += ['-e', 'DISPLAY=' + os.environ['DISPLAY']]
        args = docker_args + [container] + args
    log = temporary / 'worker.log'
    try:
        with log.open('w') as stream:
            proc = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = proc.wait()
            except KeyboardInterrupt:
                interrupt_worker(proc, container, pidfile)
                raise
    finally:
        destination.mkdir(exist_ok=True)
        with (destination/'ros.log').open('ab') as output, log.open('rb') as diagnostics:
            shutil.copyfileobj(diagnostics, output)
    path = destination/'results.json'
    if not path.is_file():
        tail = log.read_text(errors='replace').strip().splitlines()[-1:]
        raise RuntimeError(' '.join(tail) or f'worker exit={code}')
    result = json.loads(path.read_text())
    if code != {'success': 0, 'task_failure': 2, 'error': 1}.get(result['status']):
        raise RuntimeError(f"worker exit={code}, reported {result['status']}")
    return result


def read_verdict(directory):
    path = directory/'results.json'
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text())
        status = {'success': 'passed', 'task_failure': 'failed', 'error': 'error'}[result['status']]
        if directory.name == 'repaired' and result.get('placement_protocol') != REPLAY_PLACEMENT_PROTOCOL:
            # Passing the previous, stricter release test also proves flat placement.
            if status != 'passed' or result.get('placement_protocol') != PLACEMENT_PROTOCOL:
                return None
        complete = (result.get('videos', {}).get('complete') and (directory / 'ros.log').is_file()
                    and all((directory / f'{name}.mp4').is_file() and (directory / f'{name}.mp4').stat().st_size
                            for name in TRACKS))
        if result.get('measured_joints'):
            trace = directory/'measured_joints.npz'
            if not trace.is_file() or not trace.stat().st_size:
                return dict(status='error', reason='缺少实测关节轨迹')
        if status != 'error' and not complete:
            return dict(status='error', reason='回放视频或 ros.log 不完整')
        verdict = dict(status=status, reason=result.get('reason', ''))
        if status == 'error' and complete and result.get('source') == 'collection':
            # A recording/telemetry failure can leave usable footage without a
            # physical verdict. Keep it available for the comparison.
            verdict['footage_available'] = True
        return verdict
    except (KeyError, ValueError, TypeError) as exc:
        return dict(status='error', reason=f'无法读取 {path.name}: {exc}')


def has_footage(verdict):
    return verdict.get('status') in ('passed', 'failed') or verdict.get('footage_available', False)


def write_json(path, record):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    own_output(temp)
    temp.replace(path)


def collection_video_inputs(directory):
    names = ['result.json', 'simulation.log', *(n + '.mp4' for n in TRACKS)]
    return {name: [stat.st_size, stat.st_mtime_ns]
            for name in names for stat in [(directory/name).stat()]}


def import_collection_video(round_dir, destination, key):
    """Install the observed collection outcome and footage as the original side."""
    if not (round_dir/'result.json').is_file():
        raise ValueError('原采集没有四视角视频，并且没有可复用的历史原始回放')
    record = json.loads((round_dir/'result.json').read_text())
    if not record.get('videos', {}).get('complete'):
        raise ValueError('原采集没有完整四视角视频；修复版仍可回放，此轮无法生成原片对比')
    evidence = collection_video_inputs(round_dir)
    if any(size == 0 for name, (size, _) in evidence.items() if name.endswith('.mp4')):
        raise ValueError('原采集的视频为空')
    success = record['success']
    if not isinstance(success, bool) or (key.split('/')[0] == 'success') != success:
        raise ValueError('原采集 result.json 与本轮所属分组不一致')
    native = read_initial_state(round_dir/'initial_state.json', round_dir/'episode_scene.xml')
    destination.mkdir()
    for name in TRACKS:
        shutil.copy2(round_dir/(name+'.mp4'), destination/(name+'.mp4'))
    shutil.copy2(round_dir/'simulation.log', destination/'ros.log')
    outcome = record.get('physical_success', True if success else None)
    if outcome is not None and not isinstance(outcome, bool):
        raise ValueError('原采集物理判定字段异常')
    return dict(status=('success' if outcome else 'task_failure') if outcome is not None else 'error',
                success=outcome is True, source='collection',
                reason=('采集时判定箱子入盒成功' if outcome else record.get('error', '原始采集任务失败'))
                       if outcome is not None else '原始采集未得到物理判定',
                initial_state={k: native[k] for k in ('protocol', 'physics_sha256', 'boundary_sim_s')},
                placement_protocol=record.get('placement_protocol'), collection_files=evidence,
                action_start_sim_time=record.get('first_task_motion_sim_time', native['boundary_sim_s']),
                videos=record['videos'])


def record_variant(key, episode, variant, layout, output, container, port, gui=False, *, origin=None, verified=None):
    destination = output/key/variant
    for directory in (destination.parent.parent, destination.parent):
        if not directory.is_dir():
            directory.mkdir(exist_ok=True)
            own_output(directory)
    if destination.exists():
        known = {'ros.log', 'results.json', 'measured_joints.npz', *(name + '.mp4' for name in TRACKS)}
        if any(path.name not in known or not path.is_file() for path in destination.iterdir()):
            raise ValueError(f'回放目录中存在额外文件，重试前请先另存：{destination}')
    # Publish only after the worker has closed the MP4s. On interrupt a previous
    # result is preserved; an interrupted worker's partial files remain available
    # when there is no previous run.
    with tempfile.TemporaryDirectory(dir=output, prefix='.replay-') as scratch:
        temporary = Path(scratch)
        staged = temporary/'recording'
        interrupted = False
        inputs = None
        attempt = 0
        timeouts = []
        try:
            bag, round_dir, inputs = replay_inputs(key, episode, variant, layout, origin, verified)
            native = round_dir/'initial_state.json'
            paired = destination.parent/'paired_initial_state.json'
            if variant == 'original':
                result = import_collection_video(round_dir, staged, key)
            else:
                for attempt in range(1, MAX_PUBLISH_ATTEMPTS + 1):
                    work = temporary / f'attempt_{attempt}'
                    work.mkdir()
                    staged = work / 'recording'
                    result = replay_one(bag, round_dir, staged, work, container, port, paired, gui=gui)
                    if result['status'] != 'error' or result.get('error_kind') != ReferencePublishTimeout.kind:
                        break
                    diagnostic = {k: result[k] for k in ('reason', 'max_publish_interval_s', 'reference_timeout_s',
                                                          'last_ack_source_index') if k in result}
                    timeouts.append(dict(attempt=attempt, **diagnostic))
                    if attempt == MAX_PUBLISH_ATTEMPTS:
                        result['reason'] = f'连续 {attempt} 次指令发布超时。最后一次：{result["reason"]}'
                    else:
                        shutil.rmtree(work)
            if result.get('status') in ('success','task_failure'):
                proof = result.get('initial_state', {})
                canonical = read_initial_state(native if native.exists() else paired, round_dir/'episode_scene.xml')
                if (proof.get('protocol') != INITIAL_STATE_PROTOCOL or
                        not canonical.get('physics_sha256') or proof.get('physics_sha256') != canonical['physics_sha256']):
                    raise ValueError('初态校验失败，本轮不能用于配对比较')
        except KeyboardInterrupt:
            if destination.exists():
                raise
            interrupted = True
            result = dict(status='error', success=False, reason='回放已中断')
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            result = dict(status='error', success=False, reason=str(exc))
        if variant == 'repaired':
            result.update(placement_protocol=REPLAY_PLACEMENT_PROTOCOL, attempt_count=attempt, publication_timeouts=timeouts)
        staged.mkdir(parents=True, exist_ok=True)
        if not (staged/'ros.log').exists():
            (staged/'ros.log').write_text(result.get('reason', '') + '\n')
        result.update(episode=key, variant=variant, input_sha256=inputs)
        write_json(staged/'results.json', result)
        previous = temporary/'previous'
        if destination.exists():
            destination.rename(previous)
        try:
            own_output(staged, tree=True)
            staged.rename(destination)
        except BaseException:
            if previous.exists():
                previous.rename(destination)
            raise
        paired_state = destination.parent/'paired_initial_state.json'
        if paired_state.is_file():
            own_output(paired_state)
        if interrupted:
            raise KeyboardInterrupt
    return read_verdict(destination)


@contextmanager
def lock_output(output):
    for directory in (output.parent, output):
        if not directory.is_dir():
            directory.mkdir(exist_ok=True, parents=True)
            own_output(directory)
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'已有进程正在回放这一批数据：{output}') from exc
        yield
    finally:
        os.close(fd)


def summarize(entries, verdicts, skipped):
    totals = {}
    for variant in VARIANTS:
        counts = Counter(verdicts[(key, variant)]['status'] for key in entries if (key, variant) in verdicts)
        totals[variant] = dict(passed=counts['passed'], failed=counts['failed'], errors=counts['error'],
                               pending=len(entries)-sum(counts.values()))
    rows = [dict(episode=key, **{v: verdicts.get((key, v), {'status': 'pending'}) for v in VARIANTS})
            for key in entries]
    # The original outcome is the collection split, even when the original video
    # has never been imported or an older replay had a different verdict.
    groups = {split: dict(rounds=[], passed=[], failed=[], error=[], pending=[], skipped=[], repair_failed=[])
              for split in ('success', 'failure')}
    for key in sorted([*entries, *skipped]):
        split, name = key.split('/')
        status = 'skipped' if key in skipped else verdicts.get((key, 'repaired'), {'status': 'pending'})['status']
        groups[split]['rounds'].append(name)
        groups[split][status].append(name)
        if skipped.get(key) == 'ik_rejected':
            groups[split]['repair_failed'].append(name)
    return dict(rounds=len(entries), variants=totals, episodes=rows, by_collection_group=groups,
                all_passed=bool(entries) and all(v['passed'] == len(entries) for v in totals.values()))


def print_round_outcome(key, verdict):
    original = '成功' if key.startswith('success/') else '失败'
    outcome = '成功'
    if verdict['status'] != 'passed':
        reason = ' '.join(verdict['reason'].splitlines()).strip() or '未提供具体原因'
        outcome = '失败，失败原因：' + reason
    print(f'  原始任务{original}，修复后数据回放{outcome}', flush=True)


def print_repair_outcomes(groups):
    blocks = []
    for split, original in [('success', '成功'), ('failure', '失败')]:
        group = groups[split]
        repair_failed = group['repair_failed']
        passed = group['passed']
        failed = sorted(group['failed'] + group['error'])
        label, names = ('失败', failed) if split == 'success' else ('成功', passed)
        counts = f'修复失败{len(repair_failed)}条，修复后数据回放成功{len(passed)}条，失败{len(failed)}条'
        other_skips = len(group['skipped']) - len(repair_failed)
        if other_skips:
            counts += f'，其他跳过回放{other_skips}条'
        blocks.append('\n'.join((
            f'原始任务{original}{len(group["rounds"])}条',
            counts,
            f'修复失败数据为{"、".join(repair_failed) or "无"}',
            f'修复后{label}的数据为{"、".join(names) or "无"}',
        )))
    print('\n\n'.join(blocks), flush=True)


@contextmanager
def comparison_diagnostics(log_path):
    """OpenCV and its codecs can write directly to stderr even for caught errors."""
    try:
        stream = log_path.open('ab')
    except PermissionError:
        # A previous run under a different uid can leave a read-only worker log.
        stream = open(os.devnull, 'wb')
    with stream as log:
        saved = os.dup(2)
        try:
            os.dup2(log.fileno(), 2)
            yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def comparison_files(round_dir):
    """Identify the two input videos, their timing metadata, and the finished comparison."""
    names = [f'{v}/{name}' for v in VARIANTS for name in ('overview.mp4', 'results.json')]
    files = {}
    for name in [*names, 'overview_comparison.mp4']:
        stat = (round_dir / name).stat()
        files[name] = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    return files


def replay_profile(dataset, manifest):
    method = manifest.get('method') or ''
    profile = re.sub(r'_v\d+$', '', LEGACY_METHODS.get(method, method))
    if re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', profile):
        return profile
    return next((name for name in COMMAND_PROFILES if dataset.name.endswith('_repaired_' + name)), 'legacy')


def replay_output(stamp, signature, profile):
    legacy = RESEARCH/'results/replay_results'/('replay_after_repair__' + stamp)
    output = legacy.with_name(f'{legacy.name}_{profile}')
    summary = output/'summary.json'
    previous = json.loads(summary.read_text()) if summary.is_file() else None
    if previous is not None and previous.get('initial_state_protocol') != INITIAL_STATE_PROTOCOL:
        output = output.with_name(output.name + '__aligned_v1')
        summary = output/'summary.json'
        previous = json.loads(summary.read_text()) if summary.is_file() else None
    versioned = output.with_name(output.name + '__' + signature[:12])
    if ((previous is not None and previous.get('manifest_sha256') != signature)
            or (previous is None and (versioned/'summary.json').is_file())):
        output = versioned
    if output.exists():
        return output
    # Resume pre-profile archives in place only when both identities match.
    for stem in (legacy.with_name(legacy.name + '__aligned_v1'), legacy):
        for candidate in (stem, stem.with_name(stem.name + '__' + signature[:12])):
            summary = candidate/'summary.json'
            if summary.is_file():
                try:
                    cached = json.loads(summary.read_text())
                except json.JSONDecodeError:
                    continue
                if (cached.get('manifest_sha256') == signature
                        and cached.get('initial_state_protocol') == INITIAL_STATE_PROTOCOL):
                    return candidate
    return output


def run_batch(dataset, manifest, selected, all_episodes, skipped, selected_skipped, stamp, args, repaired_only=False):
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    profile = replay_profile(dataset, manifest)
    output = replay_output(stamp, signature, profile)
    layout = manifest.get('layout_version', 1)
    origin = args.origin_data_path
    selected = dict(selected)
    entries = dict(all_episodes)
    repair_rows = {f"{r['source_group']}/{r['episode']}": r for r in manifest['episodes']}
    with lock_output(output):
        summary_path = output/'summary.json'
        previous = {}
        if summary_path.exists():
            previous = json.loads(summary_path.read_text())
            if previous.get('manifest_sha256') != signature or previous.get('initial_state_protocol') != INITIAL_STATE_PROTOCOL:
                raise ValueError(f'回放目录与当前修复清单或初态协议不匹配：{output}')
        elif any(output.iterdir()):
            raise ValueError(f'输出目录已有文件且没有批次清单，请检查：{output}')
        verdicts = {}
        comparisons = {}
        saved = {row['episode']: row['comparison'] for row in previous.get('episodes', []) if 'comparison' in row}
        for key in entries:
            for variant in VARIANTS:
                verdict = read_verdict(output/key/variant)
                if verdict is not None:
                    verdicts[(key, variant)] = verdict
            if not all(has_footage(verdicts.get((key, v), {})) for v in VARIANTS):
                continue
            cached = saved.get(key, {})
            if cached.get('status') == 'error':
                comparisons[key] = cached
            elif cached.get('status') == 'ready' and cached.get('layout_version') == COMPARISON_LAYOUT_VERSION:
                try:
                    if cached['files'] == comparison_files(output/key):
                        comparisons[key] = cached
                except FileNotFoundError:
                    pass

        def save():
            summary = summarize(entries, verdicts, skipped)
            for row in summary['episodes']:
                row['repair_status'] = repair_rows[row['episode']]['status']
                row['comparison'] = comparisons.get(row['episode'], {'status': 'pending'})
            summary['all_passed'] = summary['all_passed'] and all(
                row['comparison']['status'] == 'ready' for row in summary['episodes'])
            summary.update(initial_state_protocol=INITIAL_STATE_PROTOCOL, replay_placement_protocol=REPLAY_PLACEMENT_PROTOCOL,
                           collection_timestamp=stamp, manifest_sha256=signature,
                           command_profile=profile, dataset=str(host_path(dataset)), skipped=[f'{k} ({v})' for k, v in skipped.items()])
            write_json(summary_path, summary)

        save()
        container = None
        started = False
        for index, (key, episode) in enumerate(selected.items(), 1):
            print(f'[{index}/{len(selected)}] {key}', flush=True)
            round_dir = output/key
            verified = verify_origin(key, episode, layout, origin, repair_rows[key]) if origin else None
            for variant in (('repaired',) if repaired_only else VARIANTS):
                cached = verdicts.get((key, variant), {})
                if has_footage(cached):
                    stored = json.loads((output/key/variant/'results.json').read_text())
                    if variant == 'original' and stored.get('source') != 'collection':
                        _, source = input_paths(key, episode, variant, layout, origin)
                        if (source/'result.json').exists() and json.loads((source/'result.json').read_text()).get('videos', {}).get('complete'):
                            cached = {}  # Prefer footage captured on the real collection pass.
                    if not cached:
                        comparisons.pop(key, None)
                if has_footage(cached):
                    try:
                        _, source_round, hashes = replay_inputs(key, episode, variant, layout, origin, verified)
                        native = source_round/'initial_state.json'
                        canonical = native if native.exists() else round_dir/'paired_initial_state.json'
                        proof = stored.get('initial_state', {})
                        if (proof.get('protocol') != INITIAL_STATE_PROTOCOL or
                                proof.get('physics_sha256') != read_initial_state(canonical, source_round/'episode_scene.xml')['physics_sha256']):
                            raise ValueError(f'{key}/{variant} 初态文件已更换，无法复用')
                        if stored.get('source') == 'collection' and stored['collection_files'] != collection_video_inputs(source_round):
                            raise ValueError(f'{key} 的采集视频或采集结果已更换')
                        if stored.get('input_sha256') != hashes:
                            raise ValueError(f'{key}/{variant} 的 bag 或场景已更换，请先另存已有回放目录：{output}')
                    except (OSError, ValueError, KeyError) as exc:
                        comparisons[key] = dict(status='error', reason=str(exc))
                        save()
                        raise
                    continue
                if variant == 'repaired' and not started:
                    try:
                        container = check_runtime(args.container)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        reason = getattr(exc, 'stderr', None) or str(exc)
                        verdict = dict(status='error', reason=reason)
                        verdicts[(key, 'repaired')] = verdict
                        save()
                        print_round_outcome(key, verdict)
                        finished = list(selected)[:index]
                        print_repair_outcomes(summarize(finished, verdicts, selected_skipped)['by_collection_group'])
                        return 1
                    started = True
                try:
                    verdict = record_variant(key, episode, variant, layout, output, container, args.port, gui=args.gui == 'true',
                                             origin=origin, verified=verified)
                except KeyboardInterrupt:
                    verdict = read_verdict(output/key/variant)
                    if verdict is not None:
                        verdicts[(key, variant)] = verdict
                    save()
                    return 130
                verdicts[(key, variant)] = verdict
                save()
            print_round_outcome(key, verdicts[(key, 'repaired')])
            if repaired_only:
                continue
            if comparisons.get(key, {}).get('status') != 'ready':
                (round_dir/'overview_comparison.mp4').unlink(missing_ok=True)
                try:
                    complete = [v for v in VARIANTS if has_footage(verdicts[(key, v)])]
                    with comparison_diagnostics(round_dir/'repaired/ros.log'):
                        for variant in complete:
                            ensure_overview_strip(round_dir / variant)
                            own_output(round_dir / variant / 'overview.mp4')
                        if len(complete) == len(VARIANTS):
                            write_overview_comparison(round_dir)
                            own_output(round_dir / 'overview_comparison.mp4')
                            comparisons[key] = dict(status='ready', layout_version=COMPARISON_LAYOUT_VERSION,
                                                    files=comparison_files(round_dir))
                except KeyboardInterrupt:
                    save()
                    return 130
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    comparisons[key] = dict(status='error', reason=str(exc))
                save()
        current = summarize(selected, verdicts, selected_skipped)
        print_repair_outcomes(current['by_collection_group'])
        if repaired_only:
            counts = current['variants']['repaired']
            return 1 if counts['errors'] else (2 if counts['failed'] else 0)
        if (any(totals['errors'] for totals in current['variants'].values())
                or any(comparisons.get(key, {}).get('status') != 'ready' for key in selected)):
            return 1
        return 0 if current['all_passed'] else 2


def main():
    parser = argparse.ArgumentParser(description='复用原始采集视频，回放并检验修复版，按动作时刻对齐后上下拼接两份总览。')
    parser.add_argument('--repaired-only', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--dataset', type=Path, help='带 manifest.json 的修复目录，默认使用最新采集批次')
    parser.add_argument('--origin_data_path', type=Path, help='与修复结果配对的原始采集批次目录')
    parser.add_argument('--group', choices=['all', 'success', 'failure'], default='all', help='原采集分组')
    parser.add_argument('--gui', choices=('true', 'false'), default='false', help='执行回放时显示 MuJoCo 窗口，默认 false')
    parser.add_argument('--round', dest='rounds', action='append', default=[], metavar='ROUND',
                        help='只回放指定轮次，例如 round_0019；可重复使用')
    parser.add_argument('--list', action='store_true', help='仅列出会比较的轮次')
    parser.add_argument('--port', type=int, default=11479, help='临时本机 ROS master 端口')
    parser.add_argument('--container', default=os.getenv('KUAVO_COLLECT_CONTAINER', 'kuavo_container_GPU_4be8c937'))
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error('端口应在 1 到 65535 之间')
    dataset = (args.dataset or default_dataset()).resolve()
    manifest = json.loads((dataset/'manifest.json').read_text())
    if manifest.get('layout_version', 1) not in (1, 2, 3):
        raise ValueError(f'无法识别的修复清单布局：{dataset}')
    if manifest.get('layout_version') == 3 and args.origin_data_path is None:
        parser.error('此修复目录必须指定 --origin_data_path 原始采集批次')
    all_episodes, skipped = select_episodes(dataset, manifest, 'all', [])
    selected, selected_skipped = select_episodes(dataset, manifest, args.group, args.rounds)
    if 'collection_timestamp' in manifest:
        stamp = str(manifest['collection_timestamp'])
        if collection_timestamp(stamp) != stamp:
            raise ValueError(f'无效采集时间戳：{stamp}')
    elif all_episodes:
        # Older manifests lack a timestamp. Use the recorded original dataset
        # provenance even if the operator renamed the repair output directory.
        first = json.loads((all_episodes[0][1]/'report.json').read_text())
        stamp = collection_timestamp(first['source'])
    else:
        stamp = None
    if args.origin_data_path is not None:
        args.origin_data_path = origin_dataset(args.origin_data_path, stamp)
    if args.list:
        for key, _ in selected:
            print(key)
        return 0
    if not selected:
        print_repair_outcomes(summarize([], {}, selected_skipped)['by_collection_group'])
        return 1
    return run_batch(dataset, manifest, selected, all_episodes, skipped, selected_skipped, stamp, args,
                     repaired_only=args.repaired_only)


if __name__ == '__main__':
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'无法开始回放：{error}', file=sys.stderr)
        sys.exit(1)
