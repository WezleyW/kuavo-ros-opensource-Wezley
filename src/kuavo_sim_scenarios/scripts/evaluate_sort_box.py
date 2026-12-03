"""Run a fixed number of sort-box trials for the external LeTools ROS evaluation client."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse
import xmlrpc.client

WORKSPACE = Path(__file__).resolve().parents[3]
RESEARCH = WORKSPACE / 'bimanual_grasp_data_repair'
sys.path.insert(0, str(WORKSPACE))
from bimanual_grasp_data_repair.src.eval.checkpoints import apply_declared_name, evaluation_directory
from bimanual_grasp_data_repair.src.eval.trials import (
    RETRY_SESSION_EXIT, SCORED, TrialUnavailable, attempt_directory, read_rounds, trial_counts,
)

NAMESPACE = '/sort_box_evaluation'
CLIENT_ACK_TIMEOUT = 300.


EVALUATION_PLACEMENT = {
    'box_position_std': (.01, .01, math.radians(3.)), 'box_position_threshold': (.03, .03, math.radians(9.)),
    'target_position_std': (.01, .01), 'target_position_threshold': (.03, .03),
}


def parse_args(argv=None, *, defaults=None, parents=()):
    defaults = defaults or {}
    parser = argparse.ArgumentParser(prog='evaluate_policy.sh',
                                     parents=parents, description='按配置依次启动仿真和 LeTools 策略，测评抱箱成功率。')
    parser.add_argument('--rounds', type=int, default=defaults.get('rounds', 50), help='每个 checkpoint 的评估轮数，策略失败也计数')
    parser.add_argument('--gui', choices=('true', 'false'), default=str(defaults.get('gui', False)).lower(), help='是否显示 MuJoCo，两种模式均启用三路相机')
    parser.add_argument('--seed', type=int, default=defaults.get('seed', 1000), help='每个 checkpoint 的起始场景种子，第 i 轮使用 seed + i - 1')
    parser.add_argument('--dataset-name', help='旧 checkpoint 缺少数据集名称时，可指定 lerobot_<数采时间戳>_<数据版本>')
    for name, default in EVALUATION_PLACEMENT.items():
        configured = defaults.get(name, default)
        parser.add_argument('--'+name, type=float, nargs='+' if name.startswith('box_') else 2,
                            metavar='VALUE', default=configured, help=('箱子 X(m) Y(m) yaw(rad)' if len(default)==3
                            else '目标盒世界坐标 X(m) Y(m)')+f'，默认 {configured}')
    args = parser.parse_args(argv)
    for name, default in EVALUATION_PLACEMENT.items():
        raw = getattr(args, name)
        if not isinstance(raw, (list, tuple)):
            parser.error(f'{name} 需要数值列表')
        values = list(raw)
        if name.startswith('box_') and len(values)==2:
            values.append(0.)
        if len(values) != len(default) or any(type(v) not in (int, float) or not 0 <= v <= sys.float_info.max
                                               for v in values):
            parser.error(f'--{name} 需要 {len(default)} 个有限且非负的数')
        setattr(args, name, [float(v) for v in values])
    if args.rounds < 1 or args.seed < 0 or args.seed + args.rounds - 1 > 2**31-1:
        parser.error('轮数须为正整数，所有轮次的种子须在 ROS 的 32 位非负整数范围内')
    return args


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


class EpisodeGate:
    """ROS handshake shared with LeTools. Reset acknowledges a result; start opens a ready round."""
    def __init__(self, ros):
        from std_msgs.msg import Bool
        from std_srvs.srv import Trigger, TriggerResponse
        self.ros = ros
        self.response = TriggerResponse
        self.trigger = Trigger
        self.client_seen = threading.Event()
        self.client_caller = None
        self.loading_client_seen = False
        self.last_client_probe = 0.
        self.missing_since = None
        self.start = threading.Event()
        self.reset = threading.Event()
        self.lock = threading.Lock()
        self.phase = 'setup'
        self.start_caller = None
        self.arm_actions = None
        self.client_error = None
        self.success = ros.Publisher('/simulator/success', Bool, queue_size=1)
        self.stop = ros.Publisher('/kuavo/stop_state', Bool, queue_size=1)
        self.services = [ros.Service(name, Trigger, fn) for name, fn in (
            ('/simulator/reset', self.on_reset), ('/simulator/start', self.on_start))]

    def on_start(self, request):
        with self.lock:
            if self.phase not in ('ready', 'running'):
                return self.response(False, '场景尚未准备好')
            caller = getattr(request, '_connection_header', {}).get('callerid')
            if not caller or caller != self.client_caller:
                return self.response(False, '不匹配的策略客户端')
            if self.phase == 'ready' and self.arm_actions is not None:
                try:
                    self.arm_actions(caller)
                except Exception as exc:
                    self.client_error = exc
                    return self.response(False, str(exc))
            self.start_caller = caller
            self.phase = 'running'
            self.start.set()
        return self.response(True, '开始执行本轮策略')

    def on_reset(self, request):
        with self.lock:
            caller = getattr(request, '_connection_header', {}).get('callerid')
            if not caller or (self.client_caller is not None and caller != self.client_caller):
                return self.response(False, '复位请求来自其他客户端')
            self.client_caller = caller
            self.client_seen.set()
            if self.phase in ('running', 'finished'):
                self.reset.set()
            elif self.phase == 'ready':
                # The unmodified client also calls reset when constructing the Gym env fails.
                self.client_error = TrialUnavailable('LeTools 在开始本轮前请求复位，请检查部署端日志。')
        return self.response(True, '已收到复位请求')

    def begin(self):
        with self.lock:
            self.phase = 'setup'
            self.start_caller = None
            self.arm_actions = None
            self.reset.clear()
            self.start.clear()

    def check_client(self):
        if self.client_error:
            raise self.client_error
        if self.ros.is_shutdown():
            raise TrialUnavailable('ROS 已关闭')
        now = time.monotonic()
        if not self.client_seen.is_set():
            # Stock LeTools subscribes to stop signals before loading weights. A failed
            # checkpoint load exits before it can announce its /simulator/init service.
            if self.stop.get_num_connections():
                self.loading_client_seen = True
                self.missing_since = None
            elif self.loading_client_seen:
                self._client_missing(now)
        elif not self.reset.is_set() and now - self.last_client_probe >= 2.:
            self.last_client_probe = now
            try:
                # Probe the live server without calling init and opening a second episode.
                self.ros.wait_for_service('/simulator/init', timeout=.2)
                self.missing_since = None
            except self.ros.ROSException:
                self._client_missing(now)

    def _client_missing(self, now):
        if self.missing_since is None:
            self.missing_since = now
        elif now - self.missing_since > 5.:
            self.client_error = TrialUnavailable('LeTools 自动测试客户端已断开，请检查部署端日志。')
            raise self.client_error

    def wait(self, event, timeout, message, check_health=None):
        deadline = time.monotonic() + timeout if timeout is not None else None
        next_check = time.monotonic()
        while not event.wait(.1):
            self.check_client()
            if check_health is not None and time.monotonic() >= next_check:
                check_health()
                next_check = time.monotonic() + .5
            if deadline is not None and time.monotonic() >= deadline:
                raise TrialUnavailable(message)
        self.check_client()

    def wait_for_model(self, check_launch):
        # The stock client makes its first reset only after loading the policy.
        # Expose the SDK services before importing it, and claim WBC only afterwards.
        marker = os.environ.get('KUAVO_EVAL_CLIENT_START_FILE')
        if marker and not self.client_seen.is_set():
            Path(marker).touch()
            print('运控服务已就绪，等待 LeTools 加载模型。', flush=True)
            self.wait(self.client_seen, CLIENT_ACK_TIMEOUT, 'LeTools 加载后未完成首次复位握手', check_launch)

    def ready(self, check_health=None, on_start=None):
        # The client's first reset attaches it. No deadline while the operator loads a model.
        print('场景已就绪，等待 LeTools 自动测试客户端。', flush=True)
        self.wait(self.client_seen, None, '', check_health)
        self.ros.wait_for_service('/simulator/init', timeout=30.)
        with self.lock:
            self.arm_actions = on_start
            self.phase = 'ready'
        init = self.ros.ServiceProxy('/simulator/init', self.trigger)
        deadline = time.monotonic() + CLIENT_ACK_TIMEOUT
        # The stock client clears its init event *after* our reset RPC returns.
        # If the first notification races that clear, resend until start is acknowledged.
        while not self.start.is_set():
            self.check_client()
            if check_health:
                check_health()
            if time.monotonic() >= deadline:
                raise TrialUnavailable('LeTools 未在初始化后调用 /simulator/start')
            ack = init()
            if not ack.success:
                raise RuntimeError('LeTools 拒绝初始化：' + ack.message)
            self.start.wait(1.)

    def reset_requested(self):
        self.check_client()
        return self.reset.is_set()

    def finish(self, result, check_health=None):
        succeeded = result['status'] == 'success'
        with self.lock:
            self.phase = 'finished'
        print('物理判定：' + result['reason'] + '。等待 LeTools 完成本轮并请求复位。', flush=True)
        # False never ends a stock LeTools episode. On failure it reaches its Gym step
        # limit and encodes three videos before reset. Keep the ROS world alive for both.
        deadline = time.monotonic() + CLIENT_ACK_TIMEOUT
        while not self.reset.is_set():
            self.check_client()
            if check_health:
                check_health()
            if time.monotonic() >= deadline:
                raise TrialUnavailable('物理判定后等待 LeTools 复位超时')
            if succeeded:
                self.success.publish(True)
            self.reset.wait(.15)
        self.check_client()

    def close(self):
        for svc in self.services:
            svc.shutdown('评估结束')
        for pub in (self.success, self.stop):
            pub.unregister()


def hand_back_worker_outputs(paths, uid, gid):
    """Change ownership only of this worker's known artifacts, never a whole run tree."""
    for path in paths:
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            continue
        if os.geteuid() == 0:
            os.chown(path, uid, gid)
        path.chmod(0o775 if stat.S_ISDIR(mode) else 0o664)


def run_trials(args, output, gate, run_round, training=None, *, numbers=None, written=None):
    if written is None:
        written = set()
    managed = numbers is not None
    rows = read_rounds(output, args.rounds, args.seed)
    if numbers is None:
        numbers = range(1, args.rounds + 1)
    summary = dict(rounds_requested=args.rounds, seed=args.seed, gui=args.gui == 'true',
                   placement={k:getattr(args,k) for k in EVALUATION_PLACEMENT}, box_position_yaw_unit='rad',
                   training_dataset=training, success_rate=None, status='running')

    def save_progress():
        summary.update(trial_counts(rows))
        write_json(output/'summary.json', summary)
        written.add(output/'summary.json')

    def evaluate_attempt(directory, seed, save_initial):
        # attempt_directory and startup_retry always allocate a fresh, dedicated directory.
        written.update((directory, directory/'episode_scene.xml', directory/'ros.log'))
        return run_round(directory, seed, args.gui == 'true', gate, save_initial)

    save_progress()
    try:
        for number in numbers:
            seed = args.seed + number - 1
            key = f'round_{number:04d}'
            directory = output/key
            previous = rows.get(number, {})
            if previous.get('status') in SCORED:
                raise ValueError(f'已计分轮次被重复分配：{key}')
            attempt = attempt_directory(directory)
            written.update((directory, attempt, directory/'result.json'))
            row = dict(round=number, seed=seed, directory=key, status='running',
                       attempt_directory=str(attempt.relative_to(output)))
            if previous:
                record = dict(directory=previous.get('attempt_directory', key), reason=previous.get('reason'))
                if 'initial_state' in previous:
                    record['initial_state'] = previous['initial_state']
                row['previous_attempts'] = previous.get('previous_attempts', []) + [record]
            rows[number] = row
            write_json(directory/'result.json', row)
            def save_initial(initial):
                row['initial_state'] = initial
                write_json(directory/'result.json', row)

            gate.begin()
            print(f'[{number}/{args.rounds}] seed={seed}  正在初始化场景', flush=True)
            try:
                try:
                    result = evaluate_attempt(attempt, seed, save_initial)
                except Exception as exc:
                    # A managed restart resets both the stock client's episode counter and its WBC owner.
                    if managed or gate.phase != 'setup' or gate.client_error or gate.ros.is_shutdown():
                        raise
                    row['startup_retry_reason'] = str(exc)
                    if 'initial_state' in row:
                        row['startup_retry_initial_state'] = row.pop('initial_state')
                    print(f'[{number}/{args.rounds}] 初始化失败，将以同一 seed={seed} 重试一次：{exc}', flush=True)
                    retry = directory/'startup_retry'
                    retry.mkdir()
                    result = evaluate_attempt(retry, seed, save_initial)
                if result['status'] not in SCORED:
                    raise RuntimeError(result.get('reason', '本轮没有有效的物理判定'))
                row.update(result)
            except (Exception, KeyboardInterrupt) as exc:
                row.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error',
                           reason=str(exc) or '用户中断')
                write_json(directory/'result.json', row)
                print(f'[{number}/{args.rounds}] seed={seed}  本轮未完成：{row["reason"]}', flush=True)
                raise
            write_json(directory/'result.json', row)
            succeeded = row['status'] == 'success'
            save_progress()
            completed = summary['completed']
            message = '成功' if succeeded else '失败'
            print(f'[{number}/{args.rounds}] seed={seed}  {message}  {row.get("reason", "")}  '
                  f'累计成功 {summary["successes"]}/{completed} ({summary["successes"]/completed:.1%})', flush=True)
        if summary['completed'] == args.rounds:
            summary.update(status='complete', success_rate=summary['successes']/args.rounds)
            print(f'测评结束：{summary["successes"]}/{args.rounds} 成功，成功率 {summary["success_rate"]:.1%}', flush=True)
        else:
            summary['status'] = 'incomplete'
    except (Exception, KeyboardInterrupt) as exc:
        summary.update(status='incomplete', reason=str(exc) or '用户中断')
        if not gate.ros.is_shutdown():
            gate.stop.publish(True)
            time.sleep(.15)
        raise
    finally:
        save_progress()


def check_replay_idle():
    # The replay program releases its controller lock between episodes, but owns its batch
    # directory across the entire run. Avoid taking its next episode's controller mid-batch.
    for p in (RESEARCH/'results/replay_results').glob('*/summary.json'):
        fd = os.open(p.parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'批量回放仍在运行：{p.parent.name}。请在回放结束后使用同一仿真容器。')
        finally:
            os.close(fd)


def open_master(uri, stack, output, written):
    from collect_sort_box import stop_group
    parsed = urlparse(uri)
    if parsed.hostname not in ('localhost', '127.0.0.1', socket.gethostname()) or not parsed.port:
        raise ValueError('请在仿真端与 LeTools 端使用同一本机 ROS_MASTER_URI，例如 http://127.0.0.1:11311')
    probe = xmlrpc.client.ServerProxy(uri)
    try:
        probe.getPid('/sort_box_eval_probe')
    except OSError:
        log = stack.enter_context((output/'roscore.log').open('a'))
        written.add(output/'roscore.log')
        core = subprocess.Popen(['roscore', '-p', str(parsed.port)], stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        stack.callback(stop_group, core)
        for _ in range(120):
            if core.poll() is not None:
                break
            try:
                probe.getPid('/sort_box_eval_probe')
                return
            except OSError:
                time.sleep(.1)
        raise RuntimeError('ROS master 启动失败，见 ' + str(output/'roscore.log'))
    else:
        code, _, state = probe.getSystemState('/sort_box_eval_probe')
        if code != 1:
            raise RuntimeError('无法检查现有 ROS master')
        active = {n for section in state for _, nodes in section for n in nodes} - {'/rosout'}
        if active:
            raise RuntimeError('ROS master 已有活动节点，不能在本轮重置：' + ', '.join(sorted(active)[:6]))


def run_simulator(args):
    import rospy
    from evaluate_sort_box_round import evaluate_round
    (WORKSPACE/'rosbag').mkdir(exist_ok=True)
    uid, gid = WORKSPACE.stat().st_uid, WORKSPACE.stat().st_gid
    uri = os.environ.setdefault('ROS_MASTER_URI', 'http://127.0.0.1:11311')
    os.environ.update(ROS_IP='127.0.0.1', ROBOT_VERSION='400062', KUAVO_RUNTIME_PARTITION='0',
                      KUAVO_END_EFFECTOR_TYPE='heiman',
                      MUJOCO_HEADLESS='0' if args.gui == 'true' else '1')
    os.environ.pop('ROS_HOSTNAME', None)
    with ExitStack() as stack:
        check_replay_idle()
        lock = stack.enter_context((WORKSPACE/'rosbag/.auto_sort_box.lock').open('a'))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('仿真正在采集或回放。请在当前任务完成后启动测评。')
        busy = subprocess.run(['pgrep','-af','[h]umanoid_controller|[n]odelet.*manager|[p]inocchio_velocity_ik_node'],
                              capture_output=True, text=True)
        if busy.stdout.strip():
            raise RuntimeError('仿真运控进程仍被占用：' + busy.stdout.strip())
        dataset = json.loads(os.environ.get('KUAVO_EVAL_TRAINING_DATASET', '{}'))
        output_parent = RESEARCH/'results/policy_evaluations'
        written = set()
        stack.callback(hand_back_worker_outputs, written, uid, gid)
        if 'KUAVO_EVAL_OUTPUT' in os.environ:
            # The host prepares a shared run directory (or a mirror for an external drive).
            destination = Path(os.environ['KUAVO_EVAL_OUTPUT'])
            output = (output_parent/destination).resolve(strict=True)
            allowed_parent = WORKSPACE if destination.is_absolute() else output_parent
            relative = output.relative_to(allowed_parent.resolve())
            if destination.is_absolute():
                name = dataset.get('evaluation_name')
                model_run = name and (output.name == name or (
                    output.parent.name == name and output.name.startswith('run_') and output.name[4:].isdigit()))
                staged = (len(relative.parts) == 3 and relative.parts[0] == 'rosbag'
                          and output.parent.name.startswith('.policy-eval-') and output.name == 'worker-output')
                if not (model_run or staged):
                    raise ValueError(f'未识别的测评运行目录：{output}')
            if not relative.parts or not output.is_dir():
                raise ValueError(f'无效的测评运行目录：{output}')
        else:
            output = evaluation_directory(output_parent, apply_declared_name(dataset, args.dataset_name))
            written.add(output)
        location = os.environ.get('KUAVO_EVAL_HOST_OUTPUT') or output.relative_to(WORKSPACE)
        print(f'测评结果：{location}', flush=True)
        open_master(uri, stack, output, written)
        rospy.init_node('sort_box_policy_evaluator', disable_signals=True)
        gate = EpisodeGate(rospy)
        stack.callback(gate.close)
        max_steps = int(os.environ.get('KUAVO_EVAL_MAX_STEPS', '1800'))
        if max_steps < 1:
            raise ValueError('deploy.yaml 中的 max_episode_steps 必须为正整数')
        rospy.set_param(NAMESPACE, dict(rounds=args.rounds, seed=args.seed, active=True,
                                        action_timeout_s=60., max_episode_steps=max_steps))
        stack.callback(rospy.delete_param, NAMESPACE)
        print(f'ROS_MASTER_URI={uri}', flush=True)
        placement = {name:getattr(args,name) for name in EVALUATION_PLACEMENT}
        def run_round(directory, seed, gui, gate, save_initial):
            try:
                return evaluate_round(directory, seed, gui, gate, save_initial, placement=placement)
            except (rospy.ROSException, rospy.ServiceException) as exc:
                raise TrialUnavailable(str(exc)) from exc

        numbers = json.loads(os.environ.get('KUAVO_EVAL_ROUND_NUMBERS', 'null'))
        run_trials(args, output, gate, run_round, training=dataset, numbers=numbers, written=written)
        return 0


def main():
    if not Path('/.dockerenv').exists():
        sys.path.insert(0, str(WORKSPACE))
        from bimanual_grasp_data_repair.src.eval.auto_eval import main as run_batch
        return run_batch()
    return run_simulator(parse_args())


if __name__ == '__main__':
    def terminate(_signum, _frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, terminate)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('测评已中断。', file=sys.stderr)
        sys.exit(130)
    except TrialUnavailable as exc:
        print(f'本轮运行中断：{exc}', file=sys.stderr)
        sys.exit(RETRY_SESSION_EXIT)
    except Exception as exc:
        print(f'测评未完成：{exc}', file=sys.stderr)
        sys.exit(1)
