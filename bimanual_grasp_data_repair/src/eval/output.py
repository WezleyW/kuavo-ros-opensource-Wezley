"""Publish simulator results to the selected host directory across the Docker bind mount."""
from pathlib import Path
import shutil
import subprocess


class SessionOutput:
    def __init__(self, host, workspace, scratch):
        self.host = Path(host).resolve(strict=True)
        self.worker = self.host
        self.last_summary = None
        if workspace in self.host.parents:
            return
        self.worker = scratch/'worker-output'
        self.worker.mkdir()
        # New worker files inherit the host group, including after an interrupted docker exec.
        self.worker.chmod(0o2770)
        # The scorer reads result.json and uses existing retry directories to allocate attempt
        # numbers. Historic logs/assets already reside on the host. roscore.log is appended.
        subprocess.run(['rsync', '-rt', '--include=/round_*/', '--include=/round_*/result.json',
                        '--include=/round_*/retry_*/', '--include=/summary.json',
                        '--include=/roscore.log', '--exclude=*', str(self.host)+'/',
                        str(self.worker)+'/'], check=True)

    def _publish(self):
        # rsync replaces files by rename. summary.json is the progress indicator and must
        # arrive after the round files it describes. LeTools writes separately on the host.
        summary = self.worker/'summary.json'
        snapshot = self.worker.parent/'progress.json'
        if summary.is_file():
            shutil.copy2(summary, snapshot)
        subprocess.run(['rsync', '-rt', '--modify-window=-1', '--exclude=*.tmp',
                        '--exclude=/summary.json', str(self.worker)+'/', str(self.host)+'/'], check=True)
        if snapshot.is_file():
            subprocess.run(['rsync', '-t', '--modify-window=-1', str(snapshot), str(self.host/'summary.json')],
                           check=True)

    def sync_progress(self):
        if self.worker == self.host:
            return
        summary = self.worker/'summary.json'
        try:
            version = summary.stat().st_mtime_ns
        except FileNotFoundError:
            return
        if version != self.last_summary:
            self._publish()
            self.last_summary = version

    def finish(self):
        if self.worker == self.host:
            return
        try:
            self._publish()
        except Exception:
            # Preserve the staged artifacts when, for example, the external disk fills up.
            saved = self.worker.parent.with_name(self.worker.parent.name+'-unsynced')
            self.worker.rename(saved)
            raise RuntimeError(f'测评结果同步到 {self.host} 失败，仿真文件保留在 {saved}')
