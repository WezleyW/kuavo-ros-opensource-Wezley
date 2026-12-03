"""Run a workspace process in the existing Kuavo simulator container."""
import json
from pathlib import Path
import subprocess
import time

from ..repair.paths import WORKSPACE

DOCKER_WS = Path('/root/kuavo_ws')


def check_runtime(container):
    """Use the same GPU container and bind mount as collection, or run inside it."""
    if Path('/.dockerenv').exists():
        return None
    info = json.loads(subprocess.check_output(['docker', 'inspect', container], stderr=subprocess.PIPE, text=True))[0]
    mounted = next((Path(m['Source']) for m in info['Mounts'] if m['Destination'] == str(DOCKER_WS)), None)
    if not mounted or mounted.resolve() != WORKSPACE:
        raise ValueError(f'容器 {container} 的 /root/kuavo_ws 未挂载此工程 {WORKSPACE}')
    if not info['State']['Running']:
        subprocess.run(['docker', 'start', container], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True)
    return container


def worker_path(path, container):
    return str(DOCKER_WS / path.relative_to(WORKSPACE)) if container else str(path)


def interrupt_worker(proc, container, pidfile):
    if proc.poll() is not None:
        return
    if container:
        # docker exec clients do not relay terminal signals to the container.
        for _ in range(75):
            if pidfile.exists() or proc.poll() is not None:
                break
            time.sleep(.1)
        if pidfile.exists() and proc.poll() is None:
            pid = int(pidfile.read_text().strip())
            subprocess.run(['docker', 'exec', container, 'kill', '-TERM', str(pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.terminate()
    proc.wait()
