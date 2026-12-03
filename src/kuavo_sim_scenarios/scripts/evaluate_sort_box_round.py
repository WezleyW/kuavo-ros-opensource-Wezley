#!/usr/bin/env python3
"""Evaluate an external LeTools-Learning policy in one seeded sort-box simulation."""
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE))
from bimanual_grasp_data_repair.src.eval.trials import TrialUnavailable
from bimanual_grasp_data_repair.src.replay.replay_placement import (
    BOX_HALF_SIZE, DWELL_SECONDS, MAX_OBSERVATION_GAP_S, PLACEMENT_PROTOCOL,
)


class EpisodeJudge:
    """Consume fresh physics measurements even while the inference request is in flight."""
    def __init__(self, duration):
        self.duration = duration
        self.lock = threading.Lock()
        self.latest = None
        self.box_yaw_deg = None
        self.target_position = None
        self.arrived = None
        self.error = None
        self.start = None
        self.baseline_z = None
        self.peak = 0.
        self.since = None
        self.stable = 0.
        self.missed = False
        self.verdict = None

    def check_initial_position(self, expected, start=False, *, yaw_deg=None, target=None):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if self.latest is None or time.monotonic() - self.arrived > 1.:
                raise TrialUnavailable('No fresh box observation at policy startup')
            t, position = self.latest
            if np.max(np.abs(np.subtract(position, expected))) > .004:
                raise RuntimeError(f'Spawned carton {position} differs from sampled scene {expected}')
            if yaw_deg is not None and abs((self.box_yaw_deg-yaw_deg+180.)%360.-180.) > .5:
                raise RuntimeError(f'Spawned carton yaw {self.box_yaw_deg} differs from sampled {yaw_deg} degrees')
            if target is not None and not np.allclose(self.target_position, target, atol=1e-6, rtol=0.):
                raise RuntimeError(f'Spawned container {self.target_position} differs from sampled {target}')
            if start:
                self.start, self.baseline_z = t, position[2]

    def observe(self, message):
        # Keep ROS callback exceptions visible to the episode supervisor.
        try:
            self.update(json.loads(message.data))
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            with self.lock:
                self.error = f'Invalid physics telemetry: {exc}'

    def update(self, state):
        from sort_box_planning import inside_container, transform

        t = float(state['sim_time'])
        box, shell = (state['bodies'][name] for name in ('sort_box', 'sort_container'))
        position = np.asarray(box['p'], dtype=float).reshape(3)
        box_pose, shell_pose = (transform(body['p'], body['R']) for body in (box, shell))
        velocity = np.asarray(box['velocity'], dtype=float).reshape(6)
        contacts = {k: float(state['contacts'][k]) for k in ('bottom', 'left', 'right')}
        if not (math.isfinite(t) and np.isfinite(box_pose).all() and np.isfinite(shell_pose).all()
                and np.isfinite(velocity).all() and all(map(math.isfinite, contacts.values()))):
            raise ValueError('Non-finite pose, velocity, contact or time')
        placed = inside_container(box_pose, velocity, BOX_HALF_SIZE, shell_pose, contacts)
        with self.lock:
            previous = self.latest[0] if self.latest is not None else t
            if t < previous:
                self.error = 'Simulation clock regressed'
                return
            self.latest, self.arrived = (t, position), time.monotonic()
            self.box_yaw_deg = math.degrees(math.atan2(box_pose[1,0], box_pose[0,0]))
            self.target_position = shell_pose[:3,3].copy()
            if self.start is None or self.verdict is not None:
                return
            elapsed = t - self.start
            if t - previous > MAX_OBSERVATION_GAP_S:
                self.since = None
                self.missed = True
            if elapsed <= self.duration:
                self.peak = max(self.peak, float(position[2] - self.baseline_z))
                if placed:
                    if self.since is None:
                        self.since = t
                    self.stable = max(self.stable, t - self.since)
                else:
                    self.since = None
                if self.stable > DWELL_SECONDS:
                    self.finish('success', '箱子已释放，平放在盒底并连续稳定超过 1.5 秒', elapsed)
            if elapsed >= self.duration and self.verdict is None:
                if self.missed:
                    self.finish('error', '任务时间内物理观测中断，无法完整判断策略表现', self.duration)
                else:
                    self.finish('task_failure', '达到仿真时限，未完成释放并平放在盒底', self.duration)

    def finish(self, status, reason, elapsed):
        self.verdict = dict(placement_protocol=PLACEMENT_PROTOCOL, status=status, success=status == 'success', reason=reason,
                            duration_sim_s=elapsed, peak_lift_m=self.peak, stable_seconds=self.stable)

    def snapshot(self, requested_reset=False):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if self.arrived is None or time.monotonic() - self.arrived > 1.:
                raise TrialUnavailable('Physics feedback stopped during evaluation')
            if requested_reset and self.verdict is None:
                if self.missed:
                    self.finish('error', '提前结束且物理观测有缺口，无法完整判断策略表现', self.latest[0] - self.start)
                else:
                    self.finish('task_failure', '客户端结束本轮时尚未达到稳定入盒条件', self.latest[0] - self.start)
            return self.latest[0], self.verdict


def prepare_scene(out, seed, placement):
    from collection_randomization import sample_episode, write_episode_scene
    source = WORKSPACE/'src/kuavo_assets/models/biped_s400062/xml/scene_sort_box.xml'
    sample = sample_episode(seed, source, **placement)
    scene = write_episode_scene(source, out/'episode_scene.xml', sample['box_position_world_m'],
                                sample['box_yaw_deg'], sample['target_position_world_m'], mesh_tabletop=True)
    return scene, sample


def verify_sdk_control(launch):
    """Ensure the stock SDK can command this wheel controller before starting the Gym round."""
    import rospy
    from kuavo_msgs.srv import changeArmCtrlMode

    get_mode = '/humanoid_get_arm_ctrl_mode'
    set_mode = '/wheel_arm_change_arm_ctrl_mode'
    deadline = time.monotonic() + 90.
    for service in (get_mode, set_mode):
        while True:
            if launch.poll() is not None or rospy.is_shutdown():
                raise TrialUnavailable(f'等待运控服务 {service} 时仿真已退出')
            if time.monotonic() >= deadline:
                raise TrialUnavailable(f'冷启动 90 秒内未就绪的运控服务：{service}')
            try:
                rospy.wait_for_service(service, timeout=.5)
                break
            except rospy.ROSException:
                continue
    read = rospy.ServiceProxy(get_mode, changeArmCtrlMode)
    current = read(0)
    if current.result and current.mode == 2:
        return
    changed = rospy.ServiceProxy(set_mode, changeArmCtrlMode)(2)
    current = read(0)
    if not (changed.result and current.result and current.mode == 2):
        raise RuntimeError(f'轮臂运控未进入 SDK 外控模式：{changed.message}（模式 {current.mode}）')


def wait_settled(io, judge, health):
    """Condition the WBC before touching physics so its startup transient has passed."""
    start, _ = judge.snapshot()
    since = None
    deadline = time.monotonic() + 20.
    while time.monotonic() < deadline:
        health()
        now, _ = judge.snapshot()
        if io.settled():
            if since is None:
                since = now
            if now - since >= .5 and now - start >= 1.:
                return
        else:
            since = None
        time.sleep(.01)
    raise TrialUnavailable('初始关节速度未稳定，不能开始配对评估')


def verify_reset_observation(pose, observed):
    """Validate the actual frozen sensor values against their canonical wire representations."""
    joints = np.r_[pose['lower_arm_rad'], pose['head_rad']]
    # sensorsData publishes float64 joint/velocity arrays; SG100HandState positions are float32.
    expected = {'joint_q_rad': joints, 'joint_v_rad_s': np.zeros_like(joints),
                'sg100_joint_q_rad': np.asarray(pose['hand_rad'], dtype=np.float32)}
    for key, value in expected.items():
        if not np.array_equal(observed[key], value):
            raise TrialUnavailable(f'冻结后的实测 {key} 与确定性初态不同')
    sensors = {key: observed[key] for key in expected}
    return hashlib.sha256(json.dumps(sensors, allow_nan=False, separators=(',', ':'),
                                     sort_keys=True).encode()).hexdigest()


def evaluate_round(directory, seed, gui, gate, save_initial, *, placement):
    """Run one physical episode on the batch ROS master; the client runs the trained policy."""
    import rospy
    from std_msgs.msg import String
    from collect_sort_box import stop_group
    from evaluate_sort_box_io import SortBoxIO
    from episode_initial_state import reset_policy_initial_state, release_initial_state

    directory = Path(directory).resolve()
    scene, sample = prepare_scene(directory, seed, placement)
    expected = sample['box_position_world_m']
    spawn = dict(yaw_deg=sample['box_yaw_deg'], target=sample['target_position_world_m'])
    duration = float(rospy.get_param('/sort_box_evaluation/action_timeout_s', 60.))
    max_steps = int(rospy.get_param('/sort_box_evaluation/max_episode_steps'))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('action_timeout_s must be a finite positive simulation duration')
    judge = EpisodeJudge(duration)
    with ExitStack() as stack:
        log = stack.enter_context((directory/'ros.log').open('x'))
        rospy.set_param('/scene_initial_head_pose/completed', False)
        launch = subprocess.Popen(
            ['roslaunch', 'kuavo_sim_scenarios', 'evaluate_sort_box.launch', 'scene_file:=' + str(scene)],
            cwd=str(WORKSPACE), env=dict(os.environ, MUJOCO_HEADLESS='0' if gui else '1'),
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        stack.callback(stop_group, launch)
        physics = rospy.Subscriber('/auto_collect/state', String, judge.observe, queue_size=200, tcp_nodelay=True)
        stack.callback(physics.unregister)
        io = SortBoxIO(WORKSPACE)
        stack.callback(io.close)
        def check_launch():
            if launch.poll() is not None or rospy.is_shutdown():
                raise TrialUnavailable('等待策略客户端时仿真已退出，见本轮 ros.log')

        verify_sdk_control(launch)
        gate.wait_for_model(check_launch)
        io.initialize(launch)

        def check_ready_health():
            check_launch()
            io.check_health()

        wait_settled(io, judge, check_ready_health)
        head_rad = [math.radians(rospy.get_param('/scene_initial_head_pose/' + name))
                    for name in ('yaw_deg', 'pitch_deg')]
        pose = dict(lower_arm_rad=rospy.get_param('/simulation_initial_lower_arm_joint_state'),
                    head_rad=head_rad, hand_rad=io.hand_pose.tolist())
        boundary, physics_hash = reset_policy_initial_state(pose)

        def check_frozen():
            check_ready_health()
            current, _ = judge.snapshot()
            if abs(current-boundary) > 1.e-8:
                raise TrialUnavailable('策略首帧前仿真已越过确定性初态')
            judge.check_initial_position(expected, **spawn)

        # Fresh measurements must come from the frozen world, after queued
        # camera, joint and object messages from the warm-up have drained.
        reset_at = time.monotonic()
        io.collect_initial_observation(reset_at + .1)
        deadline = reset_at + 8.
        while True:
            check_ready_health()
            current, _ = judge.snapshot()
            if abs(current-boundary) <= 1.e-8 and io.fresh_since(reset_at + .1):
                break
            if time.monotonic() > deadline:
                raise TrialUnavailable('冻结的确定性初态没有产生新鲜的三视角、关节与物体观测')
            time.sleep(.01)

        check_frozen()
        observed = io.initial_observation()
        joint_hash = verify_reset_observation(pose, observed)
        wbc_hash = io.synchronize_frozen_reference()
        check_frozen()
        initial = dict(protocol='sort_box_policy_reset_v2', seed=seed, scene_sha256=hashlib.sha256(
                           scene.read_bytes()).hexdigest(), initial_state_hash=physics_hash,
                       physics_sha256=physics_hash,
                       joint_observation_sha256=joint_hash, camera_jpeg_sha256=observed['camera_jpeg_sha256'],
                       wbc_hold_sha256=wbc_hash, boundary_verified=True, boundary_sim_s=boundary,
                       box_yaw_deg=sample['box_yaw_deg'], target_spawn_m=sample['target_position_world_m'])
        save_initial(initial)
        io.prepare_first_action()

        def start_policy(caller):
            check_frozen()
            io.begin(caller)

        gate.ready(check_frozen, on_start=start_policy)
        deadline = time.monotonic() + 60.
        while not io.first_acknowledged.wait(.004):
            check_frozen()
            if gate.reset_requested() or time.monotonic() > deadline:
                raise TrialUnavailable('冻结初态时未收到策略首步的双臂、下肢动作及 WBC 确认')
        check_frozen()
        io.send_initial_hand_update()
        judge.check_initial_position(expected, start=True, **spawn)
        release_initial_state()
        io.resume_first_action()
        last_sim, _ = judge.snapshot()
        started_wall = last_progress = time.monotonic()
        while True:
            if launch.poll() is not None or rospy.is_shutdown():
                raise TrialUnavailable('仿真提前退出，见本轮 ros.log')
            io.check_health()
            reset = gate.reset_requested()
            arms, lower = io.action_counts()
            budget_used = io.policy_steps_seen() >= max_steps
            sim, result = judge.snapshot(reset or budget_used)
            if result and result['status'] == 'task_failure' and reset and not budget_used:
                raise TrialUnavailable(f'客户端提前复位，双臂 {arms}、下肢 {lower} 帧，预期 {max_steps} 步')
            now = time.monotonic()
            if sim > last_sim:
                last_sim, last_progress = sim, now
            if now - last_progress > 8.:
                raise TrialUnavailable('MuJoCo 仿真时钟停止')
            if not arms or not lower:
                if reset or result is not None or now - started_wall > 60.:
                    raise TrialUnavailable('未收到 LeTools 客户端有效的完整动作：双臂 %d 帧，下肢 %d 帧' % (arms, lower))
            elif result is not None:
                if result['status'] == 'error':
                    raise TrialUnavailable(result['reason'])
                result = dict(result, box_spawn_m=list(expected), arm_action_count=arms,
                              lower_action_count=lower, time_limit_sim_s=duration, max_episode_steps=max_steps)

                def check_finishing():
                    if launch.poll() is not None:
                        raise TrialUnavailable('等待 LeTools 复位时仿真退出，见本轮 ros.log')
                    io.check_health()
                    if (result['status'] == 'task_failure' and io.policy_steps_seen() < max_steps
                            and time.monotonic() - io.last_action_at > 120.):
                        raise TrialUnavailable('LeTools 动作流在步数上限前中断，请检查部署端日志')

                gate.finish(result, check_finishing)
                result['arm_action_count'], result['lower_action_count'] = io.action_counts()
                result['policy_steps_observed'] = io.policy_steps_seen()
                if result['status'] == 'task_failure' and result['policy_steps_observed'] < max_steps:
                    raise TrialUnavailable('客户端在成功通知或 Gym 步数上限前复位：'
                                       '双臂 %d、下肢 %d、步数上限 %d；请检查部署端日志'
                                       % (*io.action_counts(), max_steps))
                return result
            time.sleep(.01)

