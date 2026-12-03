"""Host-side access to the policy environment, and the lifetime of one docker exec client."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import time


NAME = 'LeTools'
ACTIVATE = '''set -e
umask 002
unset ROS_HOSTNAME
conda_init=
for prefix in /opt/miniforge3 /root/miniforge3 /opt/conda /root/miniconda3 /root/anaconda3; do
    if [[ -r "$prefix/etc/profile.d/conda.sh" ]]; then
        conda_init="$prefix/etc/profile.d/conda.sh"
        break
    fi
done
if [[ -z "$conda_init" ]]; then
    echo "LeTools 容器内未找到 Conda，请完成 letools 环境安装后再运行测评。" >&2
    exit 2
fi
source "$conda_init"
conda activate letools
load_ros() { source /opt/ros/noetic/setup.bash; }
load_ros
if [[ -n "${KUAVO_HOST_TORCH_CACHE:-}" && -z "${TORCH_HOME:-}" && ! -d "${XDG_CACHE_HOME:-$HOME/.cache}/torch/hub/checkpoints" ]]; then
    export TORCH_HOME="$KUAVO_HOST_TORCH_CACHE"
fi
export PYTHONPATH="$1${PYTHONPATH:+:$PYTHONPATH}"
shift
exec python -Bu "$@"
'''


def checked(args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'{NAME} 容器（letools 环境）：{result.stderr.strip() or result.stdout.strip() or result.returncode}')
    return result.stdout


class InferenceContainer:
    def __init__(self, mounts):
        self.binds = sorted(
            [(Path(m['Source']).resolve(), Path(m['Destination']), bool(m.get('RW'))) for m in mounts
             if m.get('Type') == 'bind'], key=lambda item: len(item[0].parts), reverse=True)

    @classmethod
    def connect(cls):
        info = json.loads(checked(['docker', 'inspect', '--type', 'container', NAME]))[0]
        if info['HostConfig']['NetworkMode'] != 'host':
            raise RuntimeError(f'{NAME} 推理容器需要使用 host 网络，与 Kuavo 仿真共用本机 ROS master')
        if not info['State']['Running']:
            checked(['docker', 'start', NAME])
        return cls(info['Mounts'])

    def _mapped(self, path, write):
        local = Path(path).resolve()
        for source, dest, writable in self.binds:
            if local == source or source in local.parents:
                if write and not writable:
                    return None
                return dest/local.relative_to(source)
        return None

    def path(self, host, write=False):
        value = self._mapped(host, write)
        if value is None:
            raise ValueError(f'{NAME} 容器缺少{"可写" if write else "可读"}的宿主机挂载：{host}')
        return str(value)

    def preflight(self, repository):
        repo = self.path(repository)
        checked(['docker', 'exec', '--workdir', '/tmp', NAME, 'bash', '-c', ACTIVATE,
                 'letools-check', repo, self.path(Path(__file__).with_name('letools_client.py')),
                 '--preflight', repo+'/configs/deploy/deploy.yaml'])

    @contextmanager
    def reports(self, directory, scratch):
        """Give the stock client its own report cwd, including when output_dir is on an unmounted drive."""
        mapped = self._mapped(directory, write=True)
        # On a bind mount, container root's new folders must inherit a group the
        # invoking user belongs to. Fall back to a host-owned staging directory
        # for external drives or shared output roots with an unrelated group.
        info = directory.stat()
        if mapped is not None and info.st_gid in {os.getegid(), *os.getgroups()}:
            try:
                if not info.st_mode & stat.S_ISGID:
                    directory.chmod(stat.S_IMODE(info.st_mode) | stat.S_ISGID)
            except PermissionError:
                mapped = None
        else:
            mapped = None
        work = directory
        if mapped is None:
            work = scratch/'client-reports'
            work.mkdir()
            os.chown(work, -1, os.getegid())
            work.chmod(0o2770)
        try:
            yield self.path(work, write=True)
        finally:
            if mapped is None:
                try:
                    subprocess.run(['rsync', '-rt', str(work)+'/', str(directory)+'/'], check=True)
                except (OSError, subprocess.CalledProcessError) as exc:
                    saved = scratch.parent/(scratch.name+'-client-reports')
                    work.rename(saved)
                    raise RuntimeError(f'推理结果同步到 {directory} 失败，文件保留在 {saved}') from exc

    def command(self, repository, config, cwd, uri):
        runner = repository/'kuavo_deploy/src/scripts/script_auto_test.py'
        if not runner.is_file():
            raise FileNotFoundError(runner)
        cache = Path(os.environ.get('TORCH_HOME') or
                     Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache')/'torch')
        shared_cache = self._mapped(cache, write=False) if (cache/'hub/checkpoints').is_dir() else None
        cache_env = ['-e', 'KUAVO_HOST_TORCH_CACHE='+str(shared_cache)] if shared_cache else []
        return ['docker', 'exec', '-i', '--workdir', str(cwd), *cache_env, '-e', 'ROS_MASTER_URI='+uri,
                '-e', 'ROS_IP=127.0.0.1', '-e', 'PYTHONDONTWRITEBYTECODE=1', NAME,
                '/usr/bin/python3', '-B', self.path(__file__), 'bash', '-c', ACTIVATE,
                'letools-eval', self.path(repository), self.path(Path(__file__).with_name('letools_client.py')),
                self.path(runner), '--task', 'auto_test',
                '--config', self.path(config)]


def stop_client(proc):
    # docker exec does not forward a signal delivered to the host CLI. Closing the
    # pipe instructs the container supervisor to stop the specific process group.
    proc.stdin.close()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def supervise(argv):
    """Run inside LeTools. EOF also occurs when the host evaluator is killed."""
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        while child.poll() is None:
            readable, _, _ = select.select([0], [], [], .25)
            if readable and not os.read(0, 128):
                break
    finally:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                child.poll()
                os.killpg(child.pid, 0)
                time.sleep(.1)
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
    return child.returncode


if __name__ == '__main__':
    sys.exit(supervise(sys.argv[1:]))
