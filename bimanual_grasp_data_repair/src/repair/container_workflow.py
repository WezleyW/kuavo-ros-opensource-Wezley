"""Host launch boundary for the three repair and replay commands (stdlib and Docker only)."""
import errno
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

from .collection_workflow import workflow_parser
from .paths import WORKSPACE
from ..replay.worker_runtime import DOCKER_WS as GUEST, check_runtime


CONTAINER = 'kuavo_container_GPU_4be8c937'
RUN = r'''
set -e
umask 002
if [[ -n "$1" ]]; then
    printf '%s\n' "$$" > "$1/pid"
    [[ ! -e "$1/cancel" ]] || exit 130
fi
shift
cd /root/kuavo_ws
load_ros() { source installed/setup.bash && source devel/setup.bash; }
load_ros
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec /usr/bin/python3 -B -m bimanual_grasp_data_repair.src.repair.collection_workflow "$@"
'''


def input_paths(args):
    fields = {'origin_data_path': args.origin_data_path.expanduser()}
    if args.mode == 'replay':
        fields['repaired_data_path'] = args.repaired_data_path.expanduser()
    return fields


def arguments(args, paths):
    result = [args.mode]
    for key, value in vars(args).items():
        if key != 'mode':
            result.extend(['--' + key, str(paths.get(key, value))])
    return result


def stage_file(source, destination):
    # Inputs are read-only. An external bag on the same filesystem can be
    # exposed on the existing workspace mount without duplicating its contents.
    if Path(source).suffix.lower() in ('.bag', '.mp4'):
        try:
            os.link(os.path.realpath(source), destination)
            return
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EOPNOTSUPP, errno.EMLINK):
                raise
    shutil.copy2(source, destination)


def visible_input(path, mounts, scratch, mappings, *, include_videos=True):
    """Use a bind directly if possible. Each unmounted dataset gets its own temporary root."""
    path = path.resolve(strict=True)
    root = path.parent if path.is_file() else path
    for host, guest in mounts:
        if path == host or host in path.parents:
            # Host absolute symlinks and links escaping the mount do not retain their
            # meaning in Docker. Dereference them when staging the dataset.
            if not any(link.is_symlink() and (os.path.isabs(os.readlink(link)) or
                       host not in link.resolve().parents) for link in root.rglob('*')):
                return guest / path.relative_to(host)
            break
    if root == scratch or root in scratch.parents:
        raise ValueError(f'数据目录不能包含临时工作区：{root}')
    dest = scratch / root.relative_to(root.anchor)
    if path.is_file() and not root.name.startswith('round_'):
        dest.mkdir(parents=True, exist_ok=True)
        if not (dest/path.name).exists():
            stage_file(path, dest/path.name)
    elif not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        ignore = None if include_videos else shutil.ignore_patterns('*.mp4')
        shutil.copytree(root, dest, copy_function=stage_file, ignore=ignore)
    guest = GUEST / dest.relative_to(WORKSPACE)
    if (root, guest) not in mappings:
        mappings.insert(0, (root, guest))
    return guest / path.relative_to(root)


def run_in_container(args):
    container = check_runtime(os.environ.get('KUAVO_COLLECT_CONTAINER', CONTAINER))
    info = json.loads(subprocess.check_output(['docker', 'inspect', container], text=True))[0]
    mounts = [(Path(m['Source']).resolve(), Path(m['Destination'])) for m in info['Mounts'] if m['Type'] == 'bind']
    mounts.sort(key=lambda pair: -len(pair[0].parts))
    mappings = list(mounts)
    workspace_scratch = WORKSPACE / 'rosbag'
    workspace_scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.dataset-workflow-', dir=workspace_scratch) as tmp:
        scratch = Path(tmp)
        control = GUEST / scratch.relative_to(WORKSPACE)
        paths = {}
        replay_enabled = args.mode != 'repair' and 'true' in (args.replay_success, args.replay_failure)
        for field, source in input_paths(args).items():
            if source == GUEST or GUEST in source.parents:
                source = WORKSPACE / source.relative_to(GUEST)
            paths[field] = visible_input(source, mounts, scratch/field, mappings,
                                         include_videos=replay_enabled and field == 'origin_data_path')
        cmd = ['docker', 'exec', '-e', f'KUAVO_WORKFLOW_UID={os.getuid()}',
               '-e', f'KUAVO_WORKFLOW_GID={os.getgid()}', '-e',
               'KUAVO_WORKFLOW_PATHS=' + json.dumps([(str(h), str(g)) for h, g in mappings])]
        if args.mode != 'repair' and args.gui == 'true' and os.environ.get('DISPLAY'):
            cmd.extend(['-e', 'DISPLAY=' + os.environ['DISPLAY']])
        cmd.extend([container, 'setsid', '--wait', 'bash', '-c', RUN, 'dataset-workflow',
                    str(control), *arguments(args, paths)])
        proc = subprocess.Popen(cmd, start_new_session=True)
        try:
            return proc.wait()
        except KeyboardInterrupt:
            (scratch / 'cancel').touch()
            if proc.poll() is None:
                # Only interrupt this invocation. Process-pool children share the
                # group, while the replay supervisor handles its own ROS workers.
                subprocess.run(['docker', 'exec', container, 'bash', '-c',
                                'if [[ -s "$1/pid" ]]; then read -r p < "$1/pid"; kill -INT -- "-$p"; fi',
                                'cancel-workflow', str(control)], check=False)
            proc.wait()
            return 130


def main():
    args = workflow_parser().parse_args()
    if not Path('/.dockerenv').exists():
        return run_in_container(args)
    if WORKSPACE != GUEST:
        raise RuntimeError('请在宿主机或挂载 /root/kuavo_ws 的 Kuavo 仿真容器运行此命令')
    paths = {field: path.resolve(strict=True) for field, path in input_paths(args).items()}
    os.environ.setdefault('KUAVO_WORKFLOW_UID', str(WORKSPACE.stat().st_uid))
    os.environ.setdefault('KUAVO_WORKFLOW_GID', str(WORKSPACE.stat().st_gid))
    os.execvp('bash', ['bash', '-c', RUN, 'dataset-workflow', '', *arguments(args, paths)])


if __name__ == '__main__':
    def stop(signum, frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, stop)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f'无法启动数据处理：{exc}')
