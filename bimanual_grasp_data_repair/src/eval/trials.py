"""Shared trial status and on-disk progress for the host and simulation worker."""
import json


SCORED = ('success', 'task_failure')
RETRY_SESSION_EXIT = 75
MAX_ATTEMPTS = 3


class TrialUnavailable(RuntimeError):
    """A live simulation, transport or client failed before a valid score was committed."""


def read_rounds(output, rounds, seed):
    rows = {}
    for number in range(1, rounds + 1):
        directory = f'round_{number:04d}'
        path = output / directory / 'result.json'
        if path.parent.is_symlink() or path.is_symlink() or path.with_suffix('.tmp').is_symlink():
            raise ValueError(f'测评轮次包含符号链接：{path}')
        if path.exists():
            row = json.loads(path.read_text())
            if (row.get('round'), row.get('seed'), row.get('directory')) != (number, seed + number - 1, directory):
                raise ValueError(f'测评轮次或 seed 与已保存结果不匹配：{path}')
            rows[number] = row
    return rows


def trial_counts(rows):
    episodes = [rows[n] for n in sorted(rows)]
    successes = sum(row['status'] == 'success' for row in episodes)
    failures = sum(row['status'] == 'task_failure' for row in episodes)
    return dict(episodes=episodes, successes=successes, failures=failures, completed=successes + failures)


def attempt_directory(directory):
    if not directory.exists():
        directory.mkdir()
        return directory
    attempt = 2
    while (directory / f'retry_{attempt:02d}').exists():
        attempt += 1
    path = directory / f'retry_{attempt:02d}'
    path.mkdir()
    return path
