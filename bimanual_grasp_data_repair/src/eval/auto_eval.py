"""Run the sort-box simulator and the stock LeTools menu-4 client for each checkpoint."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import yaml

WORKSPACE = Path(__file__).resolve().parents[3]
RESEARCH = WORKSPACE/'bimanual_grasp_data_repair'
RESULTS = RESEARCH/'results/policy_evaluations'
LETOOLS = WORKSPACE.parent/'LeTools-Learning'
DEFAULT_CONFIG = RESEARCH/'config/auto_eval.yaml'
BATCH_LOCK_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(WORKSPACE/'src/kuavo_sim_scenarios/scripts'))

from bimanual_grasp_data_repair.src.eval.checkpoints import describe_checkpoint, prepare_evaluation_directory
from bimanual_grasp_data_repair.src.eval.inference_container import InferenceContainer, stop_client
from bimanual_grasp_data_repair.src.eval.output import SessionOutput
from bimanual_grasp_data_repair.src.eval.trials import (
    MAX_ATTEMPTS, RETRY_SESSION_EXIT, SCORED, TrialUnavailable, read_rounds, trial_counts,
)
from bimanual_grasp_data_repair.src.replay.worker_runtime import check_runtime, interrupt_worker, worker_path
from evaluate_sort_box import check_replay_idle, EVALUATION_PLACEMENT, parse_args, write_json


def settings_and_models(argv=None):
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='测评 YAML，默认 config/auto_eval.yaml')
    options, _ = config_parser.parse_known_args(argv)
    settings = yaml.safe_load(options.config.read_text())
    required = {'rounds', 'gui', 'seed', 'pretrained_path'}
    if not isinstance(settings, dict) or not required.issubset(settings):
        raise ValueError('auto_eval.yaml 需要 rounds、gui、seed 和 pretrained_path')
    unknown = settings.keys() - required - EVALUATION_PLACEMENT.keys() - {'output_dir', 'resume'}
    if unknown:
        raise ValueError('auto_eval.yaml 中有未知配置项：' + '、'.join(sorted(map(str, unknown))))
    if type(settings['rounds']) is not int or type(settings['seed']) is not int or type(settings['gui']) is not bool:
        raise ValueError('配置中的 rounds 和 seed 应为整数，gui 应为 true 或 false')
    resume = settings.get('resume', False)
    output_dir = settings.get('output_dir', str(RESULTS))
    if type(resume) is not bool or not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError('配置中的 resume 应为 true 或 false，output_dir 应为非空目录路径')
    config_parser.add_argument('--output_dir', default=output_dir, help='测评结果根目录，相对路径以项目根目录为准')
    config_parser.add_argument('--resume', choices=('true', 'false'), default=str(resume).lower(),
                               help='按 checkpoint 和起始 seed 补齐缺少有效判定的轮次')
    args = parse_args(argv, defaults=settings, parents=[config_parser])
    if not args.output_dir.strip():
        raise ValueError('output_dir 应为非空目录路径')
    args.output_dir = (WORKSPACE / Path(args.output_dir).expanduser()).resolve()
    args.resume = args.resume == 'true'
    paths = settings['pretrained_path']
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p.strip() for p in paths):
        raise ValueError('pretrained_path 应为 checkpoint 路径或非空路径列表')

    deploy = LETOOLS/'configs/deploy/deploy.yaml'
    sys.path.insert(0, str(LETOOLS))
    from kuavo_deploy.config import load_kuavo_config
    effective = load_kuavo_config(str(deploy), task='auto_test')
    if effective.env.inference_env != 'sim':
        raise ValueError('抱箱测评需要 deploy.yaml 中的 env.inference_env 为 sim')
    if effective.inference.policy_type == 'client':
        raise ValueError('deploy.yaml 的 policy_type=client 不会加载本地 checkpoint，请选择实际的策略类型')
    steps = effective.inference.max_episode_steps
    if type(steps) is not int or steps < 1:
        raise ValueError('deploy.yaml 的 max_episode_steps 必须为正整数')
    models = [describe_checkpoint(deploy, path, effective.inference.policy_type, args.dataset_name) for path in paths]
    return args, yaml.safe_load(deploy.read_text()), steps, models


def write_client_config(path, base, model, args, round_count=None, container=None):
    # LeTools merges this copy with its standard deploy_total.yaml, just like menu 4.
    overrides = dict(pretrained_path=model['checkpoint_directory'],
                     eval_episodes=args.rounds if round_count is None else round_count, seed=args.seed)
    if container is not None:
        overrides['pretrained_path'] = container.path(model['checkpoint_directory'])
        go_bag = base.get('inference', {}).get('go_bag_path')
        if go_bag and Path(go_bag).expanduser().is_absolute():
            overrides['go_bag_path'] = container.path(Path(go_bag).expanduser())
    settings = dict(base, inference=dict(base.get('inference', {}), **overrides))
    path.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False))


def start_simulator(args, model, max_steps, uri, container, pidfile, output, numbers, ready_file):
    script = '''set -e
umask 002
printf '%s\\n' "$$" > "$1"
shift
cd /root/kuavo_ws
source installed/setup.bash
source devel/setup.bash
exec /usr/bin/python3 -Bu src/kuavo_sim_scenarios/scripts/evaluate_sort_box.py "$@"
'''
    cmd = ['docker', 'exec', '-e', 'ROS_MASTER_URI=' + uri, '-e', f'KUAVO_EVAL_MAX_STEPS={max_steps}',
           '-e', 'KUAVO_EVAL_ROUND_NUMBERS=' + json.dumps(numbers),
           '-e', 'KUAVO_EVAL_CLIENT_START_FILE=' + worker_path(ready_file, container),
           '-e', 'KUAVO_EVAL_TRAINING_DATASET=' + json.dumps(model, ensure_ascii=False),
           '-e', 'KUAVO_EVAL_OUTPUT=' + worker_path(output.worker, container),
           '-e', 'KUAVO_EVAL_HOST_OUTPUT=' + str(output.host)]
    if os.environ.get('DISPLAY'):
        cmd.extend(['-e', 'DISPLAY=' + os.environ['DISPLAY']])
    cmd.extend([container, 'bash', '-c', script, 'evaluate', worker_path(pidfile, container),
                '--rounds', str(args.rounds), '--gui', args.gui, '--seed', str(args.seed)])
    for key in EVALUATION_PLACEMENT:
        cmd.extend(['--'+key, *map(str, getattr(args, key))])
    return subprocess.Popen(cmd, start_new_session=True)


def check_simulator_exit(code, summary):
    if code == RETRY_SESSION_EXIT:
        reason = json.loads(summary.read_text()).get('reason') if summary.exists() else None
        raise TrialUnavailable(reason or '仿真或客户端在本轮运行中断')
    if code == 130:
        raise KeyboardInterrupt()
    if code in (137, 139, -signal.SIGKILL, -signal.SIGSEGV):
        raise TrialUnavailable(f'仿真进程意外退出（{code}），详见 {summary.parent}')
    if code:
        raise RuntimeError(f'仿真测评退出码 {code}，详见 {summary}')


def run_session(args, base, model, max_steps, container, output, numbers, session):
    scratch = WORKSPACE/'rosbag'
    scratch.mkdir(exist_ok=True)
    summary = output/'summary.json'
    uri = os.environ.get('ROS_MASTER_URI', 'http://127.0.0.1:11311')
    with tempfile.TemporaryDirectory(prefix='.policy-eval-', dir=scratch) as tmp, ExitStack() as stack:
        config = Path(tmp)/'deploy.yaml'
        inference = args.inference_container
        write_client_config(config, base, model, args, round_count=len(numbers), container=inference)
        pidfile = Path(tmp)/'worker.pid'
        ready = Path(tmp)/'sdk_ready'
        results = SessionOutput(output, WORKSPACE, Path(tmp))
        stack.callback(results.finish)
        simulator = start_simulator(args, model, max_steps, uri, container, pidfile, results, numbers, ready)
        stack.callback(interrupt_worker, simulator, container, pidfile)
        # A private marker belongs only to this process pair, even when its round is retried.
        deadline = time.monotonic() + 180.
        while not ready.is_file():
            if simulator.poll() is not None:
                results.sync_progress()
                check_simulator_exit(simulator.returncode, summary)
                raise RuntimeError('仿真在 SDK 服务就绪前退出')
            if time.monotonic() >= deadline:
                raise TrialUnavailable('180 秒内未收到仿真的运控服务就绪信号')
            time.sleep(.2)

        # The stock client opens its own reports/videos with "w" and numbers them from one.
        client_dir = output if session == 1 else output / f'client_session_{session:03d}'
        if session != 1:
            client_dir.mkdir()
        log = stack.enter_context((output/'letools.log').open('a'))
        print(f'\nLeTools session {session} | rounds {numbers[0]}–{numbers[-1]}', file=log, flush=True)
        cwd = stack.enter_context(inference.reports(client_dir, Path(tmp)))
        command = inference.command(LETOOLS, config, cwd, uri)
        client = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        stack.callback(stop_client, client)
        while simulator.poll() is None:
            results.sync_progress()
            if client.poll() is not None:
                # Menu 4 may return zero on an exception. Allow the final ROS reset to
                # finish scoring and tearing down the last round, then require the summary.
                try:
                    simulator.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    raise TrialUnavailable(f'LeTools 客户端提前退出（{client.returncode}），详见 {log.name}')
                break
            time.sleep(.2)
        results.sync_progress()
        check_simulator_exit(simulator.returncode, summary)
        try:
            client.wait(timeout=30)
        except subprocess.TimeoutExpired:
            print(f'仿真已收到轮末复位，正在关闭尚未退出的 LeTools 客户端，详见 {log.name}', flush=True)
        else:
            if client.returncode:
                print(f'LeTools 在轮末复位后退出，退出码 {client.returncode}，详见 {log.name}', flush=True)


def run_checkpoint(args, base, model, max_steps, container, output):
    rows = read_rounds(output, args.rounds, args.seed)
    pending = [n for n in range(1, args.rounds + 1) if rows.get(n, {}).get('status') not in SCORED]
    attempts = {}
    exhausted = []
    # The first LeTools client writes directly to output; later clients need a fresh cwd.
    used = [int(p.name.rsplit('_', 1)[-1]) for p in output.glob('client_session_*')
            if p.name.rsplit('_', 1)[-1].isdigit()]
    if any((output/name).exists() for name in ('letools.log', 'log', 'outputs')):
        used.append(1)
    session = max(used, default=0)
    while pending:
        session += 1
        try:
            run_session(args, base, model, max_steps, container, output, pending, session)
            rows = read_rounds(output, args.rounds, args.seed)
            if any(rows.get(n, {}).get('status') not in SCORED for n in pending):
                raise TrialUnavailable(f'客户端已结束但缺少本次轮次的物理判定，详见 {output}/summary.json')
            break
        except TrialUnavailable as exc:
            rows = read_rounds(output, args.rounds, args.seed)
            pending = [n for n in pending if rows.get(n, {}).get('status') not in SCORED]
            if not pending:
                break
            number = pending[0]
            seed = args.seed + number - 1
            # A dead process may not have written its error. Its last committed score is authoritative.
            directory = output / f'round_{number:04d}'
            row = rows.get(number, dict(round=number, seed=seed, directory=directory.name))
            if row.get('status') != 'error':
                directory.mkdir(exist_ok=True)
                row.update(status='error', reason=str(exc))
                write_json(directory/'result.json', row)
            attempts[number] = attempts.get(number, 0) + 1
            if attempts[number] < MAX_ATTEMPTS:
                print(f'[{number}/{args.rounds}] 运行异常：{exc}。重启仿真和策略，用同一 seed={seed} '
                      f'进行第 {attempts[number]+1}/{MAX_ATTEMPTS} 次尝试。', flush=True)
            else:
                exhausted.append(number)
                pending = pending[1:]
                print(f'[{number}/{args.rounds}] seed={seed} 连续 {MAX_ATTEMPTS} 次运行异常，'
                      f'本轮未计分，继续其余轮次。原因：{exc}', flush=True)
    if exhausted:
        seeds = '、'.join(str(args.seed + n - 1) for n in exhausted)
        raise TrialUnavailable(f'以下 seed 本次三次尝试均未取得物理判定：{seeds}')


def save_batch_progress(args, model, output, rows, status, reason=None):
    """Reconcile the requested seed range with its independently committed round files."""
    path = output/'summary.json'
    previous = json.loads(path.read_text()) if path.is_file() else {}
    result = dict(previous)
    counts = trial_counts(rows)
    complete = counts['completed'] == args.rounds
    # Merely checking a finished run must preserve the settings it was actually measured with.
    if not previous or not complete:
        result.update(training_dataset=model, gui=args.gui == 'true',
                      placement={k: getattr(args, k) for k in EVALUATION_PLACEMENT}, box_position_yaw_unit='rad')
    result.update(counts, seed=args.seed, rounds_requested=args.rounds, status='complete' if complete else status,
                  success_rate=counts['successes']/args.rounds if complete else None)
    for key in ('reason', 'host_error', 'unscored_seeds'):
        result.pop(key, None)
    if reason and not complete:
        result['host_error'] = reason
        result['unscored_seeds'] = [args.seed + n - 1 for n in range(1, args.rounds + 1)
                                    if rows.get(n, {}).get('status') not in SCORED]
    if previous != result:
        write_json(path, result)
    return counts['completed']


def run_batch(args, base, max_steps, models, output_root=None):
    if Path('/.dockerenv').exists():
        raise RuntimeError('请在宿主机的 bimanual_grasp_data_repair 目录运行 ./evaluate_policy.sh，以调度 Kuavo 仿真容器和 LeTools 推理容器')
    parent = args.output_dir if output_root is None else Path(output_root)
    parent.mkdir(parents=True, exist_ok=True)
    # The simulator and ROS master are shared even when two jobs choose different output roots.
    with ExitStack() as stack:
        fd = os.open(BATCH_LOCK_DIRECTORY, os.O_RDONLY)
        stack.callback(os.close, fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有一批自动测评正在使用仿真容器')
        container = None

        def ensure_runtime():
            nonlocal container
            if container is not None:
                return
            check_replay_idle()
            inference = InferenceContainer.connect()
            inference.preflight(LETOOLS)
            candidate = check_runtime(os.getenv('KUAVO_COLLECT_CONTAINER', 'kuavo_container_GPU_4be8c937'))
            network = subprocess.check_output(
                ['docker', 'inspect', '-f', '{{.HostConfig.NetworkMode}}', candidate], text=True).strip()
            if network != 'host':
                raise RuntimeError('测评需要使用 host 网络的仿真容器')
            args.inference_container = inference
            container = candidate

        incomplete = []
        queued = [(i, model, None) for i, model in enumerate(models, start=1)]
        while queued:
            retry = []
            for index, model, output in queued:
                if output is None:
                    output, action = prepare_evaluation_directory(parent, model, resume=args.resume,
                                                                  rounds=args.rounds, seed=args.seed,
                                                                  before_work=ensure_runtime)
                    if action == 'reset':
                        print(f'起始 seed 改为 {args.seed}，已清理该次测评的旧结果：{output}', flush=True)
                print(f'模型 [{index}/{len(models)}] {model["evaluation_name"]}，结果目录 {output}', flush=True)
                if model.get('dataset_warning'):
                    print('提示：' + model['dataset_warning'], flush=True)
                rows = read_rounds(output, args.rounds, args.seed)
                scored = save_batch_progress(args, model, output, rows, 'running')
                if scored == args.rounds:
                    print(f'已完成 {scored}/{args.rounds} 轮，跳过该 checkpoint。', flush=True)
                    continue
                if scored:
                    print(f'已计分 {scored}/{args.rounds} 轮，本次补测 {args.rounds - scored} 轮。', flush=True)
                try:
                    run_checkpoint(args, base, model, max_steps, container, output)
                except (Exception, KeyboardInterrupt) as exc:
                    rows = read_rounds(output, args.rounds, args.seed)
                    scored = save_batch_progress(args, model, output, rows, 'incomplete', str(exc) or '用户中断')
                    if isinstance(exc, KeyboardInterrupt):
                        raise
                    if scored == args.rounds:
                        continue
                    if args.resume and isinstance(exc, TrialUnavailable):
                        retry.append((index, model, output))
                        print(f'本模型尚有未计分轮次，其他模型测试后再补测：{exc}', flush=True)
                    else:
                        incomplete.append(output)
                        print(f'本模型测评未完成：{exc}', file=sys.stderr, flush=True)
            queued = retry
            if queued:
                time.sleep(5)
        if incomplete:
            raise RuntimeError('以下测评未完成：' + '、'.join(str(path) for path in incomplete))


def main(argv=None):
    run_batch(*settings_and_models(argv))
    return 0


if __name__ == '__main__':
    def terminate(_signum, _frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, terminate)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, yaml.YAMLError) as exc:
        sys.exit(f'测评未完成：{exc}')
