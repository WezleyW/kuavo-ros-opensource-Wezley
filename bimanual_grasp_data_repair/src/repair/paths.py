"""Locate the research project and the robot workspace on the host or in Docker."""
import hashlib
import json
import os
import re
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[2]
WORKSPACE = RESEARCH.parent
REPAIRED_RESULTS = RESEARCH / 'results' / 'repaired_results'
DEFAULT_PROFILE = 'relative_pose_correction'
GRASP_PROFILES = ('fitted_path_grasp', 'endpoint_fixed_grasp', 'endpoint_preserve_pinch')
COMMAND_PROFILES = (DEFAULT_PROFILE, *GRASP_PROFILES)
REPAIR_METHODS = {
    DEFAULT_PROFILE: 'relative_pose_correction_v4',
    'fitted_path_grasp': 'fitted_path_grasp_v1',
    'endpoint_fixed_grasp': 'endpoint_fixed_grasp_v2',
    'endpoint_preserve_pinch': 'endpoint_preserve_pinch_v2',
}
# Historical identifiers are read from reports and manifests, never used as CLI choices.
LEGACY_METHODS = {
    'outcome_conditioned_contact_6d_v4': 'relative_pose_correction_v4',
    'smooth_grasp_v1': 'fitted_path_grasp_v1',
    'endpoint_grasp_v1': 'endpoint_fixed_grasp_v1',
    'endpoint_grasp_v2': 'endpoint_fixed_grasp_v2',
    'endpoint_grasp_new_v2': 'endpoint_preserve_pinch_v2',
}


def repair_output(root, stamp, profile):
    if profile not in COMMAND_PROFILES:
        raise ValueError(f'Unknown repair profile: {profile}')
    return root / f'auto_sort_box_{stamp}_repaired_{profile}'


def collection_timestamp(path):
    """Recover the collection clock from a batch name, including pre-prefix archives."""
    path = Path(path)
    for folder in (path, *path.parents):
        name = folder.name
        for profile in COMMAND_PROFILES:
            suffix = '_repaired_' + profile
            if name.endswith(suffix):
                name = name[:-len(suffix)]
                break
        match = re.fullmatch(r'(?:auto_sort_box_)?(\d{8}_\d{6})(?:_repaired|_episode_prior)?', name)
        if match:
            return match.group(1)
    for folder in (path, *path.parents):
        config = folder / 'config.json'
        if config.is_file() and any((folder / group).is_dir() for group in ('success', 'failure')):
            value = json.loads(config.read_text()).get('collection_timestamp')
            if isinstance(value, str) and re.fullmatch(r'\d{8}_\d{6}', value):
                return value
    raise ValueError(f'No collection timestamp (YYYYMMDD_HHMMSS) in {path}')


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def repair_source_files(bag):
    files = {'episode.bag': bag}
    for name in ('plan.json', 'episode_scene.xml', 'initial_state.json', 'result.json'):
        path = bag.parent / name
        if path.is_file():
            files[name] = path
    return files


def repair_source_digest(bag):
    """Bind a repair to an original recording and its corresponding collection metadata."""
    return {name: file_sha256(path) for name, path in repair_source_files(bag).items()}


def input_digest(bag, round_dir):
    """Identify the exact commands, initial state and scene behind a cached verdict."""
    hashes = {}
    paths = [bag, round_dir/'plan.json', round_dir/'episode_scene.xml']
    original = round_dir/'episode.bag'
    if original != bag:
        paths.append(original)
    if (round_dir/'initial_state.json').exists():
        paths.append(round_dir/'initial_state.json')
    for path in paths:
        key = ('preparation_episode.bag' if path == original and original != bag else path.name)
        hashes[key] = file_sha256(path)
    return hashes


def host_path(path):
    """Keep report provenance meaningful after a container or temporary input copy is gone."""
    path = Path(path)
    for host, guest in json.loads(os.environ.get('KUAVO_WORKFLOW_PATHS', '[]')):
        try:
            return Path(host) / path.relative_to(guest)
        except ValueError:
            continue
    return path


def own_output(path, *, tree=False):
    """Hand a new published file or tree to the calling user on the bind mount."""
    if os.geteuid() or 'KUAVO_WORKFLOW_UID' not in os.environ:
        return
    uid, gid = int(os.environ['KUAVO_WORKFLOW_UID']), int(os.environ['KUAVO_WORKFLOW_GID'])
    def own(entry):
        if not entry.is_symlink() and entry.stat().st_uid == 0:
            os.chown(entry, uid, gid, follow_symlinks=False)
    if tree:
        for entry in path.rglob('*'):
            own(entry)
    own(path)
