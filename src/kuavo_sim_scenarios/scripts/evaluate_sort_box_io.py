"""Connect an external LeTools joint policy to the sort-box simulation's WBC.

The SDK's two JointState command topics use degrees. The simulation's execution
owner consumes a single 21-D reference in radians, with a 50 ms heartbeat lease.
Only commands from the node that started the current episode can move its robot.
"""
import math
import hashlib
from functools import lru_cache
from pathlib import Path
import threading
import time
import uuid
import xml.etree.ElementTree as ET

import numpy as np
import rospy
import yaml
from genpy.dynamic import generate_dynamic
from kuavo_msgs.msg import SG100HandCommand, SG100HandState, jointCmd, sensorsData
from motion_capture_ik.msg import WholeBodyIkReference
from sensor_msgs.msg import CompressedImage, JointState

from collect_sort_box import initial_hand_positions
from sort_box_planning import INITIAL_ARMS, JOINTS
from bimanual_grasp_data_repair.src.eval.trials import TrialUnavailable


REFERENCE = '/whole_body_velocity_ik/reference'
ARMS = slice(7, 21)
LOWER = slice(3, 7)
NATIVE = '/sort_box_evaluation/native'
REFERENCE_PERIOD = .002  # 500 Hz in the 400062 simulation


@lru_cache(maxsize=None)
def stock_ros_type(native, last_field, md5):
    """Construct the public LeTools message from the shared prefix of this build's .msg.

    The controller appends wrist forces to sensorsData, and feedback freshness/command
    ownership to the SG100 messages. Nested joint, IMU and Header types are shared.
    Check the actual ROS checksum so layout changes cannot silently corrupt observations.
    """
    separator = '\n' + '=' * 80 + '\n'
    root, *dependencies = native._full_text.split(separator)
    declarations = []
    for line in root.splitlines():
        declaration = line.split('#', 1)[0].strip()
        if declaration:
            declarations.append(declaration)
            if declaration.split()[-1] == last_field:
                break
    public = separator.join(['\n'.join(declarations)] +
                            [dep for dep in dependencies if dep.splitlines()[0] != 'MSG: kuavo_msgs/FTsensorData'])
    cls = generate_dynamic(native._type, public)[native._type]
    if cls._md5sum != md5:
        raise RuntimeError(f'Unsupported LeTools wire layout for {native._type}: {cls._md5sum}, expected {md5}')
    return cls


def copy_fields(src, dest, fields):
    for field in fields:
        setattr(dest, field, getattr(src, field))
    return dest


def load_contract(workspace):
    """Use the collection joint order, model position bounds and MuJoCo velocity/braking profile."""
    urdf = ET.parse(workspace / 'src/kuavo_assets/models/biped_s400062/urdf/biped_s400062.urdf')
    limits = [urdf.find("./joint[@name='%s']/limit" % name) for name in JOINTS]
    profile = workspace / 'src/manipulation_nodes/motion_capture_ik/config/pinocchio_e2e_sim_v1.yaml'
    rates = yaml.safe_load(profile.read_text())
    # The first three coordinates describe the fixed simulation base.
    low = [0.] * 3 + [float(limit.attrib['lower']) for limit in limits]
    high = [0.] * 3 + [float(limit.attrib['upper']) for limit in limits]
    return np.array(low), np.array(high), np.array(rates['joint_velocity_limits']), rates['joint_braking_limits']


class SortBoxIO:
    def __init__(self, workspace):
        workspace = Path(workspace)
        self.low, self.high, self.speed, braking = load_contract(workspace)
        self.hand_pose = np.array(initial_hand_positions(workspace, 'open'))
        self.reference = WholeBodyIkReference(
            dof_layout_version=1, dof_names=['base_x', 'base_y', 'base_yaw'] + JOINTS,
            dof_groups=[0]*3 + [1]*4 + [2]*7 + [3]*7,
            session_id=time.time_ns() // 1000, generation=1, producer_instance=str(uuid.uuid4()),
            execution_clock_domain=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            authority_state=WholeBodyIkReference.AUTHORITY_ACTIVE, valid=True,
            takeover_requested=True, takeover_active=True, session_anchor_valid=True,
            base_feedback_valid=True, world_frame='odom', session_frame='odom', task_scale=1.,
            position_lower=self.low.tolist(), position_upper=self.high.tolist(),
            stopping_acceleration=braking, ddq=[0.]*21)
        self.reference.header.frame_id = 'odom'
        self.hand_command = SG100HandCommand(
            control_mode=SG100HandCommand.MODE_JOINT_POSITION, source_id=3, skip_filter=True,
            left_enable_mask=0x7ff, right_enable_mask=0x7ff,
            left_hand_positions=self.hand_pose[0].tolist(), right_hand_positions=self.hand_pose[1].tolist())
        self.lock = threading.Lock()
        # Image hashing and observation copies must not hold the 500 Hz command stream's lock.
        self.observation_lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.owner, self.owner_stamp = '', None
        self.error, self.caller = None, None
        self.counts, self.arrivals = [0, 0], [None, None]
        self.last_seq, self.sent = [None, None], [0, 0]
        self.pending = [None, None]
        self.fresh = {}
        self.observation_after = None
        self.image_hashes = {}
        self.all_joint_angles = self.all_joint_velocities = None
        self.fingers = self.measured = self.measured_velocity = None
        self.waiting_first = False
        self.first_target = self.first_sequence = self.first_q = self.first_dq = None
        self.initial_hand_update = None
        self.hold_first_hand = False
        self.first_acknowledged = threading.Event()
        self.target = None
        self.resetting_reference = False
        self.reset_sequence = None
        self.reset_ack = threading.Event()
        self.pub = rospy.Publisher(REFERENCE, WholeBodyIkReference, queue_size=1, tcp_nodelay=True)
        self.public_command_type = stock_ros_type(SG100HandCommand, 'right_hand_output_limit', '56e3985bb6e098108a9aea4db1766d2d')
        self.public_hand_type = stock_ros_type(SG100HandState, 'right_frame_count', '3ebdd2354b143469546134bf2c43ecce')
        self.public_sensors_type = stock_ros_type(sensorsData, 'end_effector_data', '35fff741b8e115992c1ac46e99c1084f')
        self.hand_pub = rospy.Publisher(NATIVE + '/sg100_hand_command', SG100HandCommand, queue_size=1)
        self.public_hand = rospy.Publisher('/sg100_hand_state', self.public_hand_type, queue_size=2)
        self.public_sensors = rospy.Publisher('/sensors_data_raw', self.public_sensors_type, queue_size=2, tcp_nodelay=True)
        self.subs = [
            rospy.Subscriber(REFERENCE+'/execution_owner', WholeBodyIkReference, self._owner, queue_size=1, tcp_nodelay=True),
            rospy.Subscriber(NATIVE + '/sensors_data_raw', sensorsData, self._sensor, queue_size=1, tcp_nodelay=True),
            rospy.Subscriber(NATIVE + '/sg100_hand_state', SG100HandState, self._hand, queue_size=1),
            rospy.Subscriber('/sg100_hand_command', self.public_command_type, self._hand_target, queue_size=1),
            rospy.Subscriber('/kuavo_arm_traj', JointState, self._command, callback_args=0,
                             queue_size=1, tcp_nodelay=True),
            rospy.Subscriber('/lb_leg_traj', JointState, self._command, callback_args=1,
                             queue_size=1, tcp_nodelay=True),
        ]
        for camera in 'hlr':
            topic = '/cam_%s/color/image_raw/compressed' % camera
            self.subs.append(rospy.Subscriber(topic, CompressedImage, self._camera, callback_args=camera,
                                              queue_size=1, buff_size=2**20, tcp_nodelay=True))

    def _sensor(self, msg):
        if self.public_sensors.get_num_connections():
            self.public_sensors.publish(copy_fields(msg, self.public_sensors_type(), self.public_sensors_type.__slots__))
        angles = msg.joint_data.joint_q[:18]
        if len(angles) == 18 and all(map(math.isfinite, angles)):
            with self.observation_lock:
                self.measured = np.asarray(angles)
                self.measured_velocity = np.asarray(msg.joint_data.joint_v[:18])
                if self.observation_after is not None:
                    self.all_joint_angles = list(msg.joint_data.joint_q)
                    self.all_joint_velocities = list(msg.joint_data.joint_v)
                self.fresh['joints'] = time.monotonic()

    def _hand(self, msg):
        if self.public_hand.get_num_connections():
            self.public_hand.publish(copy_fields(msg, self.public_hand_type(), self.public_hand_type.__slots__))
        if len(msg.left_hand_positions) == len(msg.right_hand_positions) == 11:
            with self.observation_lock:
                self.fingers = np.array([msg.left_hand_positions, msg.right_hand_positions])
                self.fresh['fingers'] = time.monotonic()

    def _hand_target(self, msg):
        with self.lock:
            if self.caller is None or self.caller != (msg._connection_header or {}).get('callerid'):
                return
        native = copy_fields(msg, SG100HandCommand(), msg.__slots__)
        native.source_id = self.hand_command.source_id
        with self.lock:
            if self.hold_first_hand:
                if self.initial_hand_update is None:
                    self.initial_hand_update = native
                return
            self.hand_pub.publish(native)

    def _camera(self, msg, camera):
        if msg.data and msg.header.stamp.to_nsec() > 0:
            with self.observation_lock:
                now = time.monotonic()
                self.fresh[camera] = now
                if (self.observation_after is not None and now >= self.observation_after and
                        camera not in self.image_hashes):
                    self.image_hashes[camera] = hashlib.sha256(msg.data).hexdigest()

    def _command(self, msg, channel):
        caller = getattr(msg, '_connection_header', {}).get('callerid')
        with self.lock:
            if self.caller is None or self.caller != caller:
                return
            section = (ARMS, LOWER)[channel]
            if len(msg.position) != section.stop - section.start or not all(map(math.isfinite, msg.position)):
                self.error = ValueError('Invalid %s policy joint command from %s' % (('arm', 'lower')[channel], caller))
                return
            self.pending[channel] = np.clip(np.deg2rad(msg.position), self.low[section], self.high[section])
            self.counts[channel] += 1
            # The inline 5W env publishes exactly one message per channel per step.
            # ROS1 assigns a per-publisher uint32 sequence at serialization. Count
            # interior gaps without confusing delivered frames with issued steps.
            previous = self.last_seq[channel]
            seq = msg.header.seq
            delta = (seq - previous) % (2**32) if previous is not None else 1
            self.sent[channel] += delta if 0 < delta < 2**31 else 1
            self.last_seq[channel] = seq
            self.arrivals[channel] = time.monotonic()
            # LeTools publishes arm and lower components separately for one
            # policy action. Expose a complete target to the heartbeat thread.
            if all(component is not None for component in self.pending):
                self.target[ARMS], self.target[LOWER] = self.pending
                if self.waiting_first and self.first_target is None:
                    self.first_target = self.target.copy()
                self.pending = [None, None]

    def _owner(self, msg):
        ref = self.reference
        if msg.producer_instance != ref.producer_instance or msg.session_id != ref.session_id:
            return
        with self.lock:
            if (msg.execution_epoch or msg.safety_braking or not msg.valid or not msg.takeover_active or
                    msg.authority_state != msg.AUTHORITY_ACTIVE or not msg.execution_owner_instance):
                if self.owner or msg.execution_epoch:
                    self.error = TrialUnavailable(f'WBC rejected or braked the policy reference (epoch {msg.execution_epoch})')
                return
            if self.owner and self.owner != msg.execution_owner_instance:
                self.error = TrialUnavailable('WBC execution owner changed during the episode')
                return
            if (self.resetting_reference and self.reset_sequence is not None
                    and msg.reference_seq >= self.reset_sequence
                    and np.array_equal(msg.q, self.target) and not any(msg.dq)):
                self.reset_ack.set()
            if self.waiting_first and self.first_sequence is not None and msg.reference_seq >= self.first_sequence:
                if not np.array_equal(msg.q, self.first_q) or not np.array_equal(msg.dq, self.first_dq):
                    self.error = RuntimeError('WBC acknowledged a different initial policy command')
                    return
                self.first_acknowledged.set()
            self.owner = msg.execution_owner_instance
            self.owner_stamp = time.monotonic()

    def _stream(self, initial):
        # Independent of model inference and the ROS service/physics supervision thread.
        # New position-only targets move no faster than the simulation profile.
        # Once reached, the target is held with zero desired joint velocity.
        position = initial.copy()
        previous = deadline = time.monotonic()
        message = self.reference
        try:
            while not self.stop.is_set() and not rospy.is_shutdown():
                now = time.monotonic()
                dt = min(max(now - previous, 1.e-5), .025)
                with self.lock:
                    owner = self.owner
                    if self.resetting_reference:
                        # Discard any pre-reset ramp once the new world is frozen.
                        position = self.target.copy()
                        velocity = np.zeros_like(position)
                        if self.reset_sequence is None:
                            self.reset_sequence = message.reference_seq + 1
                    elif self.waiting_first and self.first_target is not None:
                        # Calculate precisely one 2 ms ramp step and repeat it while the
                        # paired physics state is frozen, independently of ROS latency.
                        if self.first_sequence is None:
                            self.first_dq = np.clip((self.first_target - position)/REFERENCE_PERIOD, -self.speed, self.speed)
                            self.first_q = position + self.first_dq*REFERENCE_PERIOD
                            self.first_sequence = message.reference_seq + 1
                        position = self.first_q.copy()
                        velocity = self.first_dq
                    else:
                        velocity = np.clip((self.target - position)/dt, -self.speed, self.speed)
                        position += velocity*dt
                message.q = position.tolist()
                message.dq = velocity.tolist()
                message.header.stamp = rospy.Time.now()
                message.reference_seq += 1
                message.generated_monotonic_ns = time.monotonic_ns()
                message.execution_owner_instance = owner
                self.pub.publish(message)
                previous = now
                deadline += REFERENCE_PERIOD
                ended = time.monotonic()
                if deadline <= ended:
                    # Skip expired slots so a delayed thread never issues a burst.
                    deadline += (math.floor((ended-deadline) / REFERENCE_PERIOD) + 1) * REFERENCE_PERIOD
                self.stop.wait(max(0., deadline - ended))
        except Exception as exc:
            with self.lock:
                self.error = TrialUnavailable(f'Joint reference publication failed: {exc}')

    def initialize(self, launch):
        deadline = time.monotonic() + 90
        nominal = np.asarray(rospy.get_param('/simulation_initial_lower_arm_joint_state',
                                             [0.] * 4 + INITIAL_ARMS), dtype=float)
        if nominal.shape != (18,) or not np.isfinite(nominal).all():
            raise ValueError('Invalid lower/arm initialization target')
        initial = np.r_[[0.]*3, nominal]

        pending = []
        while time.monotonic() < deadline:
            if rospy.is_shutdown() or launch.poll() is not None:
                raise TrialUnavailable('Simulation exited during policy initialization')
            self.hand_command.header.stamp = rospy.Time.now()
            self.hand_pub.publish(self.hand_command)
            now = time.monotonic()
            with self.observation_lock:
                pending = [key for key in ('h','l','r','joints','fingers') if now - self.fresh.get(key, 0.) > 2.]
                if self.fingers is None or not np.all(np.abs(self.fingers - self.hand_pose) < .04):
                    pending.append('SG100 initial pose')
                if self.measured is None or not np.all(np.abs(self.measured - nominal) < .12):
                    pending.append('lower/arm initial pose')
            if not self.pub.get_num_connections():
                pending.append('WBC subscriber')
            if not rospy.get_param('/scene_initial_head_pose/completed', False):
                pending.append('head initial pose')
            if not pending:
                break
            time.sleep(.05)
        else:
            raise TrialUnavailable('Policy initialization timed out waiting for %s' % ', '.join(pending))
        if rospy.get_param(REFERENCE + '/consumer_transport_active', '') != 'ros':
            raise RuntimeError('Wheel controller did not select ROS reference transport')
        self.target = initial.copy()
        with self.observation_lock:
            measured = np.clip(np.concatenate((np.zeros(3), self.measured)), self.low, self.high)
        self.thread = threading.Thread(target=self._stream, args=(measured,), daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 5.
        while time.monotonic() < deadline:
            self.check_health()
            if launch.poll() is not None or rospy.is_shutdown():
                raise TrialUnavailable('Simulation stopped during WBC handshake')
            with self.lock:
                if self.owner:
                    return
            time.sleep(.01)
        raise TrialUnavailable('No WBC acknowledgement for initial joint reference')

    def synchronize_frozen_reference(self):
        """Re-anchor the policy ramp and verify the WBC hold on fresh frozen feedback."""
        with self.lock:
            if self.caller is not None or self.resetting_reference:
                raise RuntimeError('Invalid policy synchronization phase')
            self.resetting_reference = True
            self.reset_sequence = None
            self.reset_ack.clear()
            nominal = self.target[3:].tolist()

        stable = threading.Event()
        digest = None
        count = 0

        def observe(msg):
            nonlocal digest, count
            if stable.is_set():
                return
            # A wheel jointCmd has four lower, fourteen arm and two head entries.
            # Hash the command payload, excluding the live ROS header and sequence.
            fields = (msg.joint_q, msg.joint_v, msg.tau, msg.tau_max,
                      msg.tau_ratio, msg.joint_kp, msg.joint_kd, msg.control_modes)
            if (any(len(field) != 20 for field in fields) or
                    list(msg.joint_q[:18]) != nominal or any(msg.joint_v[:18])):
                count = 0
                return
            payload = np.asarray(fields, dtype='<f8')
            if not np.isfinite(payload).all():
                count = 0
                return
            current = hashlib.sha256(payload.tobytes()).hexdigest()
            count = count + 1 if digest == current else 1
            digest = current
            if count >= 4:
                stable.set()

        sub = None
        try:
            if not self.reset_ack.wait(5.):
                self.check_health()
                raise TrialUnavailable('冻结初态下 WBC 未确认标准关节保持参考')
            sub = rospy.Subscriber('/joint_cmd', jointCmd, observe, queue_size=1, tcp_nodelay=True)
            if not stable.wait(5.):
                self.check_health()
                raise TrialUnavailable('冻结初态下 WBC 未连续输出相同的关节保持指令')
            return digest
        finally:
            if sub is not None:
                sub.unregister()
            with self.lock:
                self.resetting_reference = False

    def prepare_first_action(self):
        with self.lock:
            self.waiting_first = True
            self.hold_first_hand = True

    def resume_first_action(self):
        with self.lock:
            if not self.first_acknowledged.is_set():
                raise RuntimeError('Waiting for WBC to acknowledge the first complete policy command')
            self.waiting_first = False

    def send_initial_hand_update(self):
        # Only an action from the authorized policy is allowed to change the
        # restored fingers. If none was sent their captured targets stay active.
        with self.lock:
            if self.initial_hand_update is not None:
                self.hand_pub.publish(self.initial_hand_update)
                self.initial_hand_update = None
            self.hold_first_hand = False

    def settled(self):
        with self.observation_lock:
            return (self.measured_velocity is not None and self.measured_velocity.shape == (18,) and
                    np.max(np.abs(self.measured_velocity)) <= .02)

    def collect_initial_observation(self, since):
        with self.observation_lock:
            self.observation_after = since
            self.image_hashes.clear()

    def initial_observation(self):
        with self.observation_lock:
            if (set(self.image_hashes) != set('hlr') or self.fingers is None or
                    self.all_joint_angles is None or self.all_joint_velocities is None):
                raise RuntimeError('初态观测不完整')
            self.observation_after = None
            return {'joint_q_rad': self.all_joint_angles, 'joint_v_rad_s': self.all_joint_velocities,
                    'sg100_joint_q_rad': self.fingers.tolist(), 'camera_jpeg_sha256': self.image_hashes.copy()}

    def fresh_since(self, since):
        with self.observation_lock:
            return all(self.fresh.get(key, 0.) > since for key in ('joints','fingers','h','l','r'))

    def begin(self, callerid):
        """Accept actions only from the ROS node that called /simulator/start."""
        if not callerid or not callerid.startswith('/'):
            raise RuntimeError('Missing ROS caller id for policy start')
        self.check_health()
        with self.lock:
            if self.caller is not None:
                raise RuntimeError('Policy action gate already opened')
            self.caller = callerid

    def action_counts(self):
        with self.lock:
            return tuple(self.counts)

    def policy_steps_seen(self):
        with self.lock:
            if None in self.arrivals:
                return 0
            if abs(self.sent[0] - self.sent[1]) > 3 and abs(self.arrivals[0] - self.arrivals[1]) > 5.:
                raise TrialUnavailable('策略只持续发送了双臂、下肢命令中的一路')
            return max(self.sent)

    @property
    def last_action_at(self):
        """Last time both independent action channels were current (wall monotonic)."""
        with self.lock:
            return min(self.arrivals) if None not in self.arrivals else None

    def check_health(self):
        now = time.monotonic()
        with self.lock:
            if self.error:
                raise self.error
            if self.owner_stamp is not None and now - self.owner_stamp > 1.:
                raise TrialUnavailable('WBC joint reference acknowledgement stalled')
        if self.thread is not None:
            with self.observation_lock:
                stale = [name for name, stamp in self.fresh.items() if now - stamp > 3.]
            if stale:
                raise TrialUnavailable('Policy observation streams stalled: %s' % ', '.join(stale))

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2.)
        for sub in self.subs:
            sub.unregister()
        self.pub.unregister()
        self.hand_pub.unregister()
        self.public_sensors.unregister()
        self.public_hand.unregister()
