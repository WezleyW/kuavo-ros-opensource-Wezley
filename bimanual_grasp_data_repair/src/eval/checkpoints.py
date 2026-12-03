"""Resolve LeTools checkpoints, training labels and evaluation directories on the host."""
import json
from pathlib import Path
import re
import shutil
import sys

COLLECTION_DATASET = re.compile(r'lerobot_([0-9]{8}_[0-9]{6})_(original|repaired(?:_[a-zA-Z0-9]+)*)')
TRAINING_STAMP = re.compile(r'_[0-9]{8}_[0-9]{6}$')
TRAINING_RUN = re.compile(r'([A-Za-z][A-Za-z0-9_]*?)_([0-9]{8}_[0-9]{6})_(original|repaired(?:_[a-zA-Z0-9]+)*)')


def model_directory(path):
    """Follow the local checkpoint selection order used by LeTools menu 4."""
    def has_weights(folder):
        return (folder/'config.json').is_file() and (
            (folder/'model.safetensors').is_file() or
            ((folder/'adapter_config.json').is_file() and
             any((folder/f).is_file() for f in ('adapter_model.safetensors', 'adapter_model.bin'))))

    for folder in (path, path/'pretrained_model'):
        if has_weights(folder):
            return folder.resolve()
    checkpoints = path/'checkpoints'
    if checkpoints.is_dir():
        last = checkpoints/'last'/'pretrained_model'
        if has_weights(last):
            return last.resolve()
        steps = sorted((p for p in checkpoints.iterdir() if p.name.isdigit()),
                       key=lambda p: int(p.name), reverse=True)
        for step in steps:
            if has_weights(step/'pretrained_model'):
                return (step/'pretrained_model').resolve()
    return None


def checkpoint_metadata(deploy, pretrained_path=None):
    """Read the selected checkpoint's training metadata on the LeTools host."""
    import yaml
    settings = yaml.safe_load(deploy.read_text()) or {}
    inference = settings.get('inference', settings)
    path = pretrained_path if pretrained_path is not None else inference.get('pretrained_path')
    info = dict(name=None, root=None, repo_id=None, configured_checkpoint=path,
                model_directory=None, train_config=None, policy_type=inference.get('policy_type'))
    if info['policy_type'] == 'client':
        return info
    if not path and all(inference.get(k) is not None for k in ('task', 'method', 'timestamp', 'epoch')):
        path = 'outputs/train/{task}/{method}/{timestamp}/epoch{epoch}'.format(**inference)
    if not path:
        return info
    # Relative paths in deploy.yaml are relative to the LeTools-Learning repo.
    model = model_directory(deploy.parents[2]/Path(path).expanduser())
    if model is None:
        return info
    info['model_directory'] = str(model)
    config = model/'train_config.json'
    if not config.is_file() and model.name == 'pretrained_model' and model.parent.parent.name == 'checkpoints':
        config = model.parent.parent.parent/'resolved_train_config.json'
    if config.is_file():
        try:
            data = json.loads(config.read_text())['dataset']
            root, repo_id = data.get('root'), data.get('repo_id')
            # The converter writes <dataset batch>/lerobot. Generic training
            # roots such as .../data/lerobot give only the registered dataset ID.
            folder = Path(root) if isinstance(root, str) else Path()
            if folder.name == 'lerobot':
                folder = folder.parent
            name = folder.name
            repo_name = Path(repo_id).name if isinstance(repo_id, str) else ''
            if (name.lower() in ('', 'data', 'datasets', 'dataset', 'lerobot') or
                    (not COLLECTION_DATASET.fullmatch(name) and COLLECTION_DATASET.fullmatch(repo_name))):
                name = repo_name
            info.update(name=name or None, root=root, repo_id=repo_id, train_config=str(config))
        except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
            print(f'读取训练数据集名称失败：{config}（{exc}）', file=sys.stderr)
    return info


def require_dataset_name(name):
    match = COLLECTION_DATASET.fullmatch(name or '')
    if not match:
        raise ValueError(f'无法确认训练数据集名称（{name!r}）。请用 --dataset-name 指定 '
                         'lerobot_<YYYYMMDD_HHMMSS>_original 或 lerobot_<YYYYMMDD_HHMMSS>_repaired。')
    return match


def apply_declared_name(info, declared_name):
    if declared_name is not None:
        require_dataset_name(declared_name)
        if COLLECTION_DATASET.fullmatch(info.get('name') or '') and info['name'] != declared_name:
            raise ValueError(f'指定的数据集 {declared_name} 与 checkpoint 的数据集 {info["name"]} 不一致')
        if declared_name != info.get('name'):
            info.update(name=declared_name, name_source='--dataset-name')
    require_dataset_name(info.get('name'))
    return info


def training_dataset(deploy, declared_name=None, pretrained_path=None):
    info = checkpoint_metadata(deploy, pretrained_path)
    if not COLLECTION_DATASET.fullmatch(info.get('name') or '') and info['model_directory']:
        model = Path(info['model_directory'])
        locations = [model]
        if model.name == 'pretrained_model' and model.parent.parent.name == 'checkpoints':
            locations.append(model.parents[2])
        for location in locations:
            declaration = location/'training_dataset_name.txt'
            if declaration.is_file():
                name = declaration.read_text().strip()
                require_dataset_name(name)
                info.update(name=name, name_source=str(declaration))
                break
    return apply_declared_name(info, declared_name)


def result_batch(parent, dataset):
    if 'evaluation_name' in dataset:
        batch = parent/dataset['evaluation_name']
    else:
        stamp, variant = require_dataset_name(dataset.get('name')).groups()
        batch = parent/f'eval_{stamp}_{variant}'
    if batch.parent != parent or batch.name in ('.', '..') or batch.is_symlink():
        raise ValueError(f'无效的测评目录：{batch}')
    return batch


def evaluation_directory(parent, dataset):
    batch = result_batch(parent, dataset)
    directory = batch
    run = 1
    while True:
        try:
            directory.mkdir(parents=True)
            return directory
        except FileExistsError:
            if directory.is_symlink() or not directory.is_dir():
                raise
            run += 1
            directory = batch/f'run_{run:03d}'


def reset_evaluation_outputs(directory):
    """Clear one verified run. A flat first run can contain independent numbered runs."""
    entries = sorted(directory.iterdir(), key=lambda p: p.name == 'summary.json')
    for path in entries:
        if (path.name not in ('letools.log', 'roscore.log', 'log', 'outputs', 'summary.tmp', 'summary.json')
                and not re.fullmatch(r'(round_\d{4,}|client_session_\d{3,})', path.name)):
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def matches_checkpoint(summary, model):
    """Prefer resolved identity; older summaries sometimes retain only the selected step."""
    def step(path):
        return path.parent if path.name == 'pretrained_model' else path

    expected = step(Path(model['model_directory']).resolve())
    metadata = summary.get('training_dataset')
    metadata = metadata if isinstance(metadata, dict) else {}
    for field in ('model_directory', 'checkpoint_directory', 'pretrained_path', 'configured_checkpoint'):
        value = metadata.get(field) or summary.get(field)
        if not isinstance(value, str) or not value:
            continue
        path = step(Path(value).expanduser())
        # A historical "last" alias or a training root can point at different weights today.
        if not path.name.isdigit():
            return False
        if not path.is_absolute():
            if path.parts[:2] != ('outputs', 'train'):
                return False
            outputs = next((p for p in expected.parents if p.name == 'outputs' and
                            expected.relative_to(p).parts[0] == 'train'), None)
            if outputs is None:
                return False
            path = outputs.parent / path
        return path.resolve() == expected
    return False


def prepare_evaluation_directory(parent, model, *, resume, rounds, seed, before_work=None):
    """Select this checkpoint's run while the caller holds the common simulator lock."""
    from .trials import SCORED, read_rounds

    batch = result_batch(parent, model)
    if not resume or not batch.exists():
        if before_work:
            before_work()
        return evaluation_directory(parent, model), 'new'

    def run_number(path):
        return int(path.name[4:]) if path != batch else 1

    runs = [p for p in batch.iterdir() if re.fullmatch(r'run_\d{3,}', p.name)]
    same_seed = []
    different_seed = []
    for directory in sorted([batch, *runs], key=run_number):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f'无效的测评目录：{directory}')
        summary = directory / 'summary.json'
        if summary.is_symlink():
            raise ValueError(f'无法通过符号链接确认测评归属：{summary}')
        if not summary.is_file():
            continue
        record = json.loads(summary.read_text())
        # A label omits the training timestamp. Use the resolved weights directory as identity.
        if not matches_checkpoint(record, model):
            continue
        if type(record.get('seed')) is not int:
            continue
        if record['seed'] != seed:
            different_seed.append(directory)
            continue
        rows = read_rounds(directory, rounds, seed)
        scored = [r for r in rows.values() if r.get('status') in SCORED]
        same_seed.append((len(scored), run_number(directory), directory))
    if same_seed:
        scored_count, _, directory = max(same_seed)
        # The worker opens these paths for writing when it resumes.
        for name in ('letools.log', 'roscore.log', 'summary.tmp'):
            if (directory / name).is_symlink():
                raise ValueError(f'测评文件为符号链接：{directory / name}')
        if before_work and scored_count < rounds:
            before_work()
        return directory, 'resume'
    # An environment still being installed must not cause an old run to be cleared.
    if before_work:
        before_work()
    if different_seed:
        directory = different_seed[-1]
        reset_evaluation_outputs(directory)
        return directory, 'reset'
    return evaluation_directory(parent, model), 'new'


def describe_checkpoint(deploy, configured_path, policy_type, declared_name=None):
    info = checkpoint_metadata(deploy, configured_path)
    if not info['model_directory']:
        raise ValueError(f'找不到 checkpoint 权重和 config.json：{configured_path}')
    model = Path(info['model_directory'])
    metadata = json.loads((model/'config.json').read_text())
    actual = metadata.get('type')
    # LeRobot calls Diffusion Policy "diffusion"; some training folders use "dp".
    def family(name):
        key = name.lower() if isinstance(name, str) else ''
        return 'diffusion' if key == 'dp' else key

    if not family(actual) or family(actual) != family(policy_type):
        raise ValueError(f'checkpoint 策略 {actual!r} 与 deploy.yaml 的 policy_type={policy_type!r} 不一致：{model}')
    step = model.parent if model.name == 'pretrained_model' else model
    if not step.name.isascii() or not step.name.isdigit():
        raise ValueError(f'无法确定 checkpoint 编号，请传入 checkpoints/<数字> 的路径：{model}')

    run = step.parent.parent if step.parent.name == 'checkpoints' else step.parent
    named = TRAINING_RUN.fullmatch(TRAINING_STAMP.sub('', run.name))
    if named:
        policy, stamp, variant = named.groups()
        if family(policy) != family(actual):
            raise ValueError(f'训练目录的策略 {policy!r} 与 checkpoint 的实际策略 {actual!r} 不一致：{run.name}')
        label = f'lerobot_{stamp}_{variant}'
        if declared_name and declared_name != label:
            raise ValueError(f'--dataset-name {declared_name} 与路径中的数据集 {label} 不一致')
        recorded = info.get('name')
        if COLLECTION_DATASET.fullmatch(recorded or '') and recorded != label:
            info['dataset_warning'] = f'训练目录标记为 {label}，训练配置记录为 {recorded}。结果按目录命名。'
        info['name'] = recorded or label
    else:
        info = training_dataset(deploy, declared_name, configured_path)
        stamp, variant = require_dataset_name(info['name']).groups()
        policy, label = actual, info['name']

    info.update(policy_type=actual, result_dataset=label, checkpoint_number=step.name,
                checkpoint_directory=str(step), evaluation_name=f'{policy}_{stamp}_{variant}_{step.name}')
    return info
