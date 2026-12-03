"""Durable attempt history for the sort-box collector (no ROS dependencies)."""
import json
import shutil


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def write_summary(output, summaries):
    write_json(output/'summary.json', summaries)


def _archived_summary(path, index, seed, category):
    name = 'round_%04d' % index
    relative = category + '/' + name
    result = json.loads((path/'result.json').read_text())
    success = category == 'success'
    bag = path/'episode.bag'
    if (result.get('seed') != seed or result.get('success') is not success
            or result.get('directory') != relative or path.name != name
            or (path/'task_result.txt').read_text().strip() != category
            or 'episode.bag' not in result['bag_files'] or not bag.is_file() or not bag.stat().st_size):
        raise ValueError('归档结果、seed 或 bag 与汇总不符：%s' % path)
    error = result.get('error') or next((result[k] for k in (
        'recorder_error', 'task_close_error', 'service_shutdown_error', 'shutdown_error') if k in result), None)
    row = dict(round=index, seed=seed, success=success, error=error,
               directory=relative, bag_files=result['bag_files'])
    if not success:
        row['failure_bag_retention'] = result['failure_bag_retention']
    return row


def resume_history(output, base_seed, check_idle):
    """Reconcile atomic directory/summary renames after an ungraceful shutdown.

    Only the single next attempt can be uncommitted. Refuse gaps, duplicates
    or missing archives before changing anything in the batch.
    """
    summary_path = output/'summary.json'
    history = json.loads(summary_path.read_text())
    if not isinstance(history, list):
        raise ValueError('无效的批次汇总：%s' % summary_path)
    archives = set()
    for category in ('success', 'failure'):
        folder = output/category
        if not folder.is_dir():
            raise ValueError('缺少归档目录：%s' % folder)
        archives.update(folder.glob('round_*'))
    index = 0
    for attempt, row in enumerate(history):
        seed = base_seed + attempt
        if row['seed'] != seed or row['round'] != index or type(row['success']) is not bool:
            raise ValueError('summary.json 第 %d 条的 seed、轮号或状态异常' % (attempt + 1))
        if row['directory'] is None and not row['success']:
            continue
        category = 'success' if row['success'] else 'failure'
        path = output/category/('round_%04d' % index)
        if path not in archives or row['directory'] != path.relative_to(output).as_posix():
            raise ValueError('summary.json 与归档目录不一致：%s' % path)
        _archived_summary(path, index, seed, category)
        archives.remove(path)
        index += 1

    seed = base_seed + len(history)
    stage = output/('round_%04d' % index)
    stages = set(output.glob('round_*'))
    marker = output/'.pending_attempt.json'
    expected = dict(round=index, seed=seed)
    if stages - {stage} or len(archives) > 1 or (archives and stages):
        raise ValueError('批次包含无法对应到下一次尝试的目录：%s' % output)
    if marker.exists():
        pending = json.loads(marker.read_text())
        if pending != expected:
            if not stages and not archives and history and pending == {k: history[-1][k] for k in expected}:
                marker.unlink()  # The previous summary was committed before shutdown.
                return history
            raise ValueError('未完成尝试与汇总记录冲突：%s' % marker)
    elif not archives and not stages:
        return history

    if archives:
        path, = archives
        row = _archived_summary(path, index, seed, path.parent.name)
    elif stages and (stage/'result.json').is_file():
        check_idle()
        # The validated result was written just before the directory rename.
        result = json.loads((stage/'result.json').read_text())
        category = 'success' if result['success'] else 'failure'
        row = _archived_summary(stage, index, seed, category)
        stage.rename(output/row['directory'])
    else:
        check_idle()
        if stages:
            randomized = stage/'randomization.json'
            if not marker.exists() and not (randomized.is_file() or (stage/'simulation.log').is_file() or not any(stage.iterdir())):
                raise ValueError('未能识别未完成的采集目录：%s' % stage)
            if randomized.exists() and json.loads(randomized.read_text()).get('seed') != seed:
                raise ValueError('未完成轮次的 seed 与批次不一致：%s' % stage)
            # Also journal pre-feature batches before discarding an interrupted attempt.
            write_json(marker, expected)
            shutil.rmtree(stage)
        row = dict(**expected, success=False, directory=None, bag_files=[], error='Collection interrupted',
                   failure_bag_retention=dict(retained=False, reason='interrupted_before_archive'))
    history.append(row)
    write_summary(output, history)
    marker.unlink(missing_ok=True)
    return history
