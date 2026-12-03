"""Execute one saved post-IK joint action stream through the original WBC in a fresh MuJoCo scene."""
import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import gc
import fcntl
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time
import uuid
import xmlrpc.client

import numpy as np
import rosbag
import rospy
from kuavo_msgs.msg import SG100HandCommand, SG100HandState, sensorsData
from motion_capture_ik.msg import WholeBodyIkReference
from std_msgs.msg import String

from ..repair.topics import IK_NAMES
from ..repair.paths import WORKSPACE
from . import ReferencePublishTimeout
from .replay_placement import score_placement, VERIFY_SECONDS
from .replay_video import ReplayVideoRecorder

sys.path.insert(0, str(WORKSPACE / 'src/kuavo_sim_scenarios/scripts'))
from collect_sort_box import permissions, stop_group
from sort_box_planning import SimulationClock
from episode_initial_state import (PROTOCOL, capture_initial_state, read_initial_state,
                                   release_initial_state, restore_initial_state)

REF = '/whole_body_velocity_ik/reference'
HAND = '/sg100_hand_command'
STATE = '/auto_collect/state'


def read_actions(bag_path, round_dir, checkpoint=None):
    references, hands, wall, sim = [], [], [], []
    expected = None
    with rosbag.Bag(str(bag_path)) as bag:
        for topic, m, _ in bag.read_messages([REF + '/shm_mirror', HAND, STATE]):
            if topic == STATE:
                state = json.loads(m.data)
                if expected is None:
                    expected = state['bodies']['sort_box']['p']
                wall.append(state['stamp'])
                sim.append(state['sim_time'])
            else:
                (hands if topic == HAND else references).append(m)
    if not references or not hands or len(wall) < 2:
        raise ValueError('Missing recorded reference, hand commands or clock')
    if np.any(np.diff(wall) < 0) or np.any(np.diff(sim) < 0):
        raise ValueError('Nonmonotonic source clock')
    plan = json.loads((round_dir/'plan.json').read_text())
    if np.max(np.abs(np.asarray(plan['box'])[:3,3] - expected)) > .003:
        raise ValueError('Recorded box position differs from this round')
    for m in references:
        if not (m.valid and m.takeover_active and m.session_anchor_valid and m.base_feedback_valid
                and m.authority_state == m.AUTHORITY_ACTIVE and not m.safety_braking
                and m.dof_layout_version == 1 and list(m.dof_names) == IK_NAMES
                and len(m.q) == len(m.dq) == len(m.ddq) == 21 and np.isfinite((m.q, m.dq, m.ddq)).all()):
            raise ValueError('Incomplete or inactive post-IK reference in source')
    def mapped(stream):
        stamp = np.asarray([m.header.stamp.to_sec() for m in stream])
        if np.any(np.diff(stamp) <= 0):
            raise ValueError('Nonmonotonic source action headers')
        return np.interp(stamp, wall, sim)
    rt, ht = mapped(references), mapped(hands)
    if checkpoint is not None:
        # The recorder is connected before the boundary. Do not play the
        # recorded preparation on top of the restored physical state.
        stamp, origin = checkpoint['boundary_ros_s'], checkpoint['boundary_sim_s']
        if np.any(np.diff([m.reference_seq for m in references]) != 1):
            raise ValueError('Gap in 500 Hz whole-body IK source sequence')
        for stream, times in ((references, rt), (hands, ht)):
            stamps = [m.header.stamp.to_sec() for m in stream]
            i = bisect_right(stamps, stamp) - 1
            if i < 0 or i + 1 >= len(stream) or not sim[0] <= origin < sim[-1]:
                raise ValueError('Source actions do not bracket the captured physics boundary')
            if stream is references:
                references, rt = stream[i:], np.maximum(times[i:], origin)
                rt[0] = origin
            else:
                hands, ht = stream[i:], np.maximum(times[i:], origin)
                ht[0] = origin
    return references, rt, hands, ht, expected


def original_start(round_dir, checkpoint):
    """Each variant is conditioned using the *unmodified* source observations and references."""
    stamp = None if checkpoint is None else checkpoint['boundary_ros_s']
    topics = (REF+'/shm_mirror', HAND, '/sensors_data_raw', '/sg100_hand_state', STATE)
    result = {}
    with rosbag.Bag(str(round_dir/'episode.bag')) as bag:
        for topic in topics:
            # Use strictly source-time data. Bag receipt can lag publication.
            start = rospy.Time.from_sec(stamp-1) if stamp is not None else None
            for _, m, _ in bag.read_messages(topics=[topic], start_time=start):
                if topic == STATE:
                    m = json.loads(m.data)
                    at = m['stamp']
                else:
                    at = m.header.stamp.to_sec()
                if stamp is not None and at > stamp:
                    break
                result[topic] = m
                if stamp is None:
                    break
            if topic not in result:
                raise ValueError('Missing original startup sample for '+topic)
    return result


class Replay:
    def __init__(self, inputs, original, checkpoint_path, scene, native, trace_joints=False):
        self.refs, self.rt, self.hands, self.ht, self.expected = inputs
        self.original, self.checkpoint_path, self.scene = original, checkpoint_path, scene
        self.native = native
        self.preparing = True
        self.initial_evidence = None
        self.clock = SimulationClock()
        self.states = []
        self.sensor, self.fingers = None, None
        self.measured_joints = [] if trace_joints else None
        self.state_stamp, self.owner_stamp = 0., 0.
        self.session = int(time.time_ns() // 1000)
        self.producer = str(uuid.uuid4())
        self.domain = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        self.owner_instance = ''
        self.sequence = 0
        self.ack = self.last_index_ack = -1
        self.sent = {}
        self.owned = False
        self.last_publication = self.max_publish_gap = 0.
        self.late_publication = (0, 0.)  # First sequence after a missed lease, and the gap in seconds.
        self.ack_samples = 0
        self.error = None
        self.active = True
        self.pub = rospy.Publisher(REF, WholeBodyIkReference, queue_size=1, tcp_nodelay=True)
        self.hand_pub = rospy.Publisher(HAND, SG100HandCommand, queue_size=1, tcp_nodelay=True)
        self.subs = [
            rospy.Subscriber(STATE, String, self.observe, queue_size=50, tcp_nodelay=True),
            rospy.Subscriber(REF+'/execution_owner', WholeBodyIkReference, self.feedback, queue_size=1, tcp_nodelay=True),
            rospy.Subscriber('/sensors_data_raw', sensorsData, self.observe_joints, queue_size=32 if trace_joints else 1),
            rospy.Subscriber('/sg100_hand_state', SG100HandState, lambda m: setattr(self, 'fingers', m), queue_size=1),
        ]

    def observe_joints(self, msg):
        self.sensor = msg
        if self.measured_joints is not None:
            self.measured_joints.append((msg.header.stamp.to_nsec(), msg.sensor_time.to_nsec(),
                                         msg.joint_data.joint_q[:18]))

    def save_joint_trace(self, path, start_sim_s, end_sim_s):
        # Keep the native clocks: the replay action boundary and the source
        # physics boundary can have different timestamps in each simulation.
        samples = self.measured_joints.copy()
        state = self.states.copy()
        if len(samples) < 2 or len(state) < 2:
            raise ValueError('Insufficient measured joints or physics clock data for trajectory verification')
        stamp, sensor_time, q = zip(*samples)
        q = np.asarray(q, dtype=float)
        if q.shape != (len(samples), 18) or not np.isfinite(q).all():
            raise ValueError('Invalid measured joint sample in replay')
        clock_ros = np.asarray([s['stamp'] for s in state])
        clock_sim = np.asarray([s['sim_time'] for s in state])
        ticks = np.asarray(stamp, dtype=np.int64)
        t = np.interp(ticks * 1e-9, clock_ros, clock_sim)
        span = t[(t >= start_sim_s) & (t <= end_sim_s)]
        if (len(span) < 2 or np.any(np.diff(ticks) < 0) or
                np.max(np.diff(np.r_[start_sim_s, span, end_sim_s])) > .10):
            raise ValueError('Measured joint trace does not cover the replay action and verification interval')
        np.savez_compressed(path, sensor_header_ns=np.asarray(stamp, dtype=np.int64),
                            sensor_time_ns=np.asarray(sensor_time, dtype=np.int64), joint_q=q,
                            state_ros_s=clock_ros, state_sim_s=clock_sim)
        return dict(file=path.name, joint_frames=len(q), physics_clock_frames=len(state))

    def observe(self, msg):
        s = json.loads(msg.data)
        if self.error is None and self.states and s['sim_time'] < self.states[-1]['sim_time']:
            self.error = RuntimeError('New physics clock regressed')
        self.states.append(s)
        self.state_stamp = time.monotonic()
        self.clock.observe(s['sim_time'], self.state_stamp)

    def feedback(self, m):
        if self.error or not self.active or m.producer_instance != self.producer or m.session_id != self.session:
            return
        if (not m.valid or m.execution_epoch != 0 or m.authority_state != m.AUTHORITY_ACTIVE
                or m.safety_braking or not m.execution_owner_instance):
            if self.owned or m.execution_epoch:
                # Feedback can arrive before the publisher wakes, or just after it
                # resumes. A subsequently acknowledged gap cannot explain a later rejection.
                late_seq, late_gap = self.late_publication
                ongoing = time.monotonic() - self.last_publication if self.last_publication else 0.
                gap = max(ongoing, late_gap if self.ack < late_seq else 0.)
                self.max_publish_gap = max(self.max_publish_gap, gap)
                reason = ('Controller rejected/braked replay reference (epoch %d, last acknowledged source '
                          'index %d, maximum publisher interval %.1f ms)' %
                          (m.execution_epoch, self.last_index_ack, self.max_publish_gap*1000))
                if gap > self.reference_timeout_s:
                    self.error = ReferencePublishTimeout(reason)
                else:
                    self.error = RuntimeError(reason)
            return
        if self.owner_instance and m.execution_owner_instance != self.owner_instance:
            self.error = RuntimeError('Controller owner changed during playback')
            return
        entry = self.sent.get(m.reference_seq)
        if entry is None:
            return
        index, holding, src = entry
        targets = (src.q, (0.,)*21 if holding else src.dq, (0.,)*21 if holding else src.ddq)
        if any(tuple(getattr(m, key)) != tuple(value) for key, value in zip(('q','dq','ddq'), targets)):
            self.error = RuntimeError('Controller did not apply recorded joint positions/velocities/accelerations')
            return
        self.owner_instance = m.execution_owner_instance
        self.ack_samples += int(m.reference_seq != self.ack)
        self.ack = m.reference_seq
        self.last_index_ack = index
        self.owned = True
        self.owner_stamp = time.monotonic()

    def publish(self, i, j, hold=False, send_hand=True):
        self.sequence += 1
        src = self.original[REF+'/shm_mirror'] if self.preparing else self.refs[i]
        # Copy the message container, leaving the immutable recorded q/dq/ddq array payloads shared.
        wall = time.monotonic()
        if self.last_publication:
            interval = wall - self.last_publication
            self.max_publish_gap = max(self.max_publish_gap, interval)
            if interval > self.reference_timeout_s:
                self.late_publication = (self.sequence, interval)
        self.last_publication = wall
        m = copy.copy(src)
        m.header = copy.copy(src.header)
        m.header.stamp = rospy.Time.now()
        m.execution_clock_domain, m.producer_instance = self.domain, self.producer
        m.session_id, m.generation, m.reference_seq = self.session, 1, self.sequence
        m.execution_epoch = m.recovery_anchor_seq = m.owner_feedback_seq = m.producer_lease_deadline_ns = 0
        m.execution_owner_instance = self.owner_instance
        if hold:
            m.dq = m.ddq = (0.,)*21
        self.sent[self.sequence] = (i, hold, src)
        self.sent.pop(self.sequence - 512, None)
        m.generated_monotonic_ns = time.monotonic_ns()
        self.pub.publish(m)
        if send_hand:
            self.hand(j)

    def hand(self, j):
        m = self.original[HAND] if self.preparing else self.hands[j]
        m.header.stamp = rospy.Time.now()
        self.hand_pub.publish(m)

    def condition_and_align(self, launch, video):
        source = self.original['/sensors_data_raw'].joint_data
        fingers = self.original['/sg100_hand_state']
        expected = self.original[STATE]['bodies']
        limits = dict(body_q_rad=np.deg2rad(.15), body_dq_rad_s=.06,
                      finger_q_rad=np.deg2rad(.2), box_p_m=.0005, box_angle_rad=np.deg2rad(.2),
                      base_p_m=.0005, base_angle_rad=np.deg2rad(.2))
        def measured_errors():
            joint = self.sensor.joint_data
            metrics = dict(body_q_rad=np.max(np.abs(np.subtract(source.joint_q, joint.joint_q))),
                           body_dq_rad_s=np.max(np.abs(np.subtract(source.joint_v, joint.joint_v))),
                           finger_q_rad=max(np.max(np.abs(np.subtract(getattr(fingers, name),
                                getattr(self.fingers, name)))) for name in ('left_hand_positions','right_hand_positions')))
            for body, prefix in (('sort_box','box'),('base_link','base')):
                a, b = expected[body], self.states[-1]['bodies'][body]
                metrics[prefix+'_p_m'] = np.linalg.norm(np.subtract(a['p'], b['p']))
                relative = np.reshape(a['R'],(3,3)).T @ np.reshape(b['R'],(3,3))
                metrics[prefix+'_angle_rad'] = np.arccos(np.clip((np.trace(relative)-1)/2, -1.,1.))
            return metrics

        # Yield time to the live WBC/SHM producer lease during independent
        # service I/O. For both variants the preparing source is episode.bag.
        def keepalive():
            if self.error or launch.poll() is not None or rospy.is_shutdown():
                raise self.error or RuntimeError('Simulation stopped while preparing replay')
            self.publish(0, 0)
            time.sleep(.002)
        since = None
        deadline = time.monotonic()+15
        while True:
            keepalive()
            now = self.states[-1]['sim_time']
            error = measured_errors()
            wall_now = rospy.Time.now().to_sec()
            fresh = all(0 <= wall_now-t < .15 for t in (
                self.sensor.header.stamp.to_sec(), self.fingers.header.stamp.to_sec(),
                self.states[-1]['stamp']))
            if fresh and all(error[k] <= lim for k,lim in limits.items()):
                since = now if since is None else since
                if now-since >= .25: break
            else:
                since = None
            if time.monotonic()>deadline:
                raise RuntimeError('Cannot reproduce original measured startup; no trial scored: '+str(error))
        with ThreadPoolExecutor(max_workers=1) as pool:
            operation = restore_initial_state if self.checkpoint_path.exists() else capture_initial_state
            job = pool.submit(operation, self.checkpoint_path, self.scene, release=False)
            try:
                while not job.done(): keepalive()
                aligned = job.result()
                self.initial_evidence = dict(protocol=PROTOCOL, physics_sha256=aligned['physics_sha256'],
                          scene_sha256=aligned['scene_sha256'], pre_boundary_conditioning_errors=error,
                          conditioning_limits=limits, source='collection_checkpoint' if self.native else 'legacy_paired_reconstruction',
                          boundary_sim_s=aligned['boundary_sim_s'])
                video.start(aligned['boundary_sim_s'])
            finally:
                # If the controller exits during service I/O, still release a
                # successful capture/restore before unwinding the ROS launch.
                if job.exception() is None:
                    release_initial_state()
        self.initial_evidence['boundary_verified'] = True
        self.preparing=False
        return aligned['boundary_sim_s']

    def run(self, launch, video):
        deadline = time.monotonic() + 90
        while True:
            if launch.poll() is not None or rospy.is_shutdown():
                raise RuntimeError('Simulation launch exited during startup')
            if time.monotonic() > deadline:
                if not video.ready:
                    raise RuntimeError('Timed out waiting for synchronized head, wrist and third-person camera frames')
                raise RuntimeError('Timed out waiting for live head, fingers, torso or physics initialization')
            self.hand(0)
            if (self.state_stamp > time.monotonic() - .5 and self.sensor and self.fingers
                    and self.pub.get_num_connections() and video.ready
                    and rospy.get_param('/scene_initial_head_pose/completed',False)):
                f = self.fingers
                posture = (f.left_hand_positions, f.right_hand_positions)
                target = (self.original[HAND].left_hand_positions, self.original[HAND].right_hand_positions)
                if all(len(a) == len(b) == 11 and np.max(np.abs(np.subtract(a,b))) < .04
                       for a,b in zip(posture,target)):
                    break
            time.sleep(.02)
        if np.max(np.abs(np.asarray(self.states[-1]['bodies']['sort_box']['p']) - self.expected)) > .003:
            raise ValueError('New simulation box does not match recorded initial position')
        if np.max(np.abs(np.subtract(self.sensor.joint_data.joint_q[:18], self.original[REF+'/shm_mirror'].q[3:]))) > .12:
            raise ValueError('New simulator lower/arm initial angles differ from first recorded reference')
        if rospy.get_param(REF+'/consumer_transport_active', '') != 'ros':
            raise RuntimeError('Controller is not listening to the ROS reference transport')
        self.reference_timeout_s = max(.01, float(rospy.get_param('/vr_ik/velocity_ik_reference_timeout_sec', .05)))
        handshake = time.monotonic()+5
        while not self.owned:
            if self.error or time.monotonic()>handshake:
                raise self.error or RuntimeError('No matching active controller acknowledgement for first recorded reference')
            self.publish(0, 0)
            time.sleep(.004)
        start = self.condition_and_align(launch, video)
        first_unused = 2 if self.measured_joints is None else 3
        for sub in self.subs[first_unused:]:
            sub.unregister()
        del self.subs[first_unused:]
        # Use source physics seconds. Before and after the action stream only the
        # verification hold is extended; no release or placement action is added.
        begin = min(self.rt[0],self.ht[0])
        end = max(self.rt[-1],self.ht[-1])
        verify = None
        wall_deadline = time.monotonic() + 6 * (end - begin + VERIFY_SECONDS) + 30
        i = j = -1
        max_backlog = 0.
        while True:
            wall = time.monotonic()
            if self.error or rospy.is_shutdown() or launch.poll() is not None:
                raise self.error or RuntimeError('Simulation stopped during replay')
            if wall>wall_deadline or wall-self.state_stamp > .5 or wall-self.owner_stamp>.5:
                raise RuntimeError('Playback stalled: sim state or execution owner feedback missing')
            now = self.clock.now(wall)
            source_t = begin + now - start
            due_ref = max(bisect_right(self.rt, source_t) - 1, 0)
            due_hand = max(bisect_right(self.ht, source_t) - 1, 0)
            # The observer clock sometimes advances by multiple source samples.
            # Catch up in order, so each recorded action is actually published.
            previous_i, previous_j = i, j
            i, j = min(i + 1, due_ref), min(j + 1, due_hand)
            max_backlog = max(max_backlog, self.rt[due_ref] - self.rt[i], self.ht[due_hand] - self.ht[j])
            if max_backlog > .1:
                raise ReferencePublishTimeout(f'Playback fell {max_backlog*1000:.1f} ms behind recorded actions')
            if not self.native:
                self.publish(i, j, hold=verify is not None)
            else:
                # A shorter scheduler tick makes it possible to send every
                # 2 ms source frame without flooding the consumer with duplicates.
                # Maintain the WBC lease across sparse source times and verification.
                if i != previous_i or wall - self.last_publication >= .004:
                    self.publish(i, j, hold=verify is not None, send_hand=False)
                if j != previous_j:
                    self.hand(j)
            if verify is None and i == len(self.refs)-1 and j == len(self.hands)-1 and source_t >= end:
                verify = now
            if verify is not None and self.states[-1]['sim_time'] >= verify + VERIFY_SECONDS:
                break
            time.sleep(.0005 if self.native else .002)
        if self.error:
            raise self.error
        if self.last_index_ack != len(self.refs)-1:
            raise RuntimeError('Simulation finished without acknowledging the final reference')
        self.active=False
        final = self.states[-1]
        end_sim_time = float(final['sim_time'])
        result=score_placement(self.states, start_sim_time=float(start), verify_start_sim_time=float(verify),
                               end_sim_time=end_sim_time)
        result.update(initial_state=self.initial_evidence, action_start_sim_time=float(start), end_sim_time=end_sim_time,
                      final_box_center_m=final['bodies']['sort_box']['p'],
                      final_box_velocity=final['bodies']['sort_box']['velocity'],
                      final_contacts_n=final['contacts'],
                      source_joint_topic=REF+'/shm_mirror', execution_topic=REF, recorded_reference_count=len(self.refs),
                      source_reference_hz=(len(self.refs)-1)/(self.refs[-1].header.stamp-self.refs[0].header.stamp).to_sec(),
                      distinct_reference_indices_published=i+1, hand_frames_published=j+1,
                      last_ack_source_index=self.last_index_ack,
                      physics_action_duration_s=float(end-begin), verification_hold_s=VERIFY_SECONDS,
                      max_publish_backlog_s=float(max_backlog), max_publish_interval_s=self.max_publish_gap,
                      verified_owner_samples=self.ack_samples)
        return result

    def close(self):
        self.active = False
        for sub in self.subs:
            sub.unregister()
        self.pub.unregister()
        self.hand_pub.unregister()


def execute(args):
    scene = args.round_dir/'episode_scene.xml'
    reference_file = args.round_dir/'initial_state.json'
    native = reference_file.is_file()
    if not native:
        result_path = args.round_dir/'result.json'
        if result_path.exists():
            recorded = json.loads(result_path.read_text())
            if 'expected_reference_rate_hz' in recorded or 'reference_recording' in recorded:
                raise ValueError('500 Hz collection missing its initial-state snapshot')
    checkpoint = read_initial_state(reference_file, scene) if native else None
    if not native:
        reference_file = args.paired_initial_state or args.out/'paired_initial_state.json'
    original = original_start(args.round_dir, checkpoint)
    inputs = read_actions(args.bag, args.round_dir, checkpoint)
    if not scene.is_file():
        raise FileNotFoundError(scene)
    uri='http://127.0.0.1:%d'%args.port
    os.environ.pop('ROS_HOSTNAME', None)
    os.environ.update(ROS_MASTER_URI=uri, ROS_IP='127.0.0.1', ROBOT_VERSION='400062',
                      KUAVO_RUNTIME_PARTITION='0', MUJOCO_HEADLESS='0' if args.gui == 'true' else '1')
    with ExitStack() as scope:
        (WORKSPACE/'rosbag').mkdir(exist_ok=True)
        lock=scope.enter_context((WORKSPACE/'rosbag/.auto_sort_box.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        busy = subprocess.run(['pgrep','-af','[h]umanoid_controller|[n]odelet.*manager|[p]inocchio_velocity_ik_node'],
                              capture_output=True,text=True)
        if busy.stdout.strip():
            raise RuntimeError('Another controller is running: '+busy.stdout.strip())
        try:
            xmlrpc.client.ServerProxy(uri).getPid('/research_replay_probe')
        except OSError:
            pass
        else:
            raise RuntimeError('Private ROS master port is occupied')
        log=scope.enter_context((args.out/'ros.log').open('w'))
        def start(command):
            process=subprocess.Popen(command,cwd=str(WORKSPACE),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            scope.callback(stop_group,process)
            return process
        master=start(['roscore','-p',str(args.port)])
        for _ in range(150):
            if master.poll() is not None:
                raise RuntimeError('Private roscore exited')
            try:
                xmlrpc.client.ServerProxy(uri).getPid('/research_replay_probe')
                break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError('Private roscore failed to start')
        rospy.init_node('saved_joint_action_replay',disable_signals=True)
        launch=start(['roslaunch',str(Path(__file__).with_suffix('.launch')),'scene_file:='+str(scene.resolve())])
        worker=Replay(inputs, original, reference_file, scene, native, trace_joints=args.trace_joints)
        scope.callback(worker.close)
        # Full-bag native ROS messages are long lived during playback. A cycle
        # collection can pause this process longer than the producer lease.
        gc.disable()
        scope.callback(gc.enable)
        video = ReplayVideoRecorder(args.out)
        result = {}
        try:
            result = worker.run(launch, video)
        except Exception as exc:
            result = dict(status='error', success=False, reason=f'{type(exc).__name__}: {exc}')
            if isinstance(exc, ReferencePublishTimeout):
                result.update(error_kind=exc.kind, max_publish_interval_s=worker.max_publish_gap,
                              reference_timeout_s=worker.reference_timeout_s, last_ack_source_index=worker.last_index_ack)
        finally:
            end = result.get('end_sim_time')
            if end is None and worker.states:
                end = worker.states[-1]['sim_time']
            result['videos'] = video.close(end_sim_time=end)
        if args.trace_joints and result['status'] != 'error':
            result['measured_joints'] = worker.save_joint_trace(
                args.out/'measured_joints.npz', result['action_start_sim_time'], result['end_sim_time'])
        if not result['videos']['complete'] and result['status'] != 'error':
            result['placement_status'] = result['status']
            result['placement_reason'] = result.get('reason', '')
            result.update(status='error', success=False, reason='Video recording incomplete: ' + str(result['videos']['error']))
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag',required=True,type=Path)
    parser.add_argument('--round-dir',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--port',type=int,default=11479)
    parser.add_argument('--trace-joints', action='store_true', help='保存实测18轴关节和 ROS/物理时钟')
    parser.add_argument('--gui', type=str.lower, choices=('true', 'false'), default='false',
                        help='显示 MuJoCo 窗口；两种模式均录制回放视频')
    parser.add_argument('--paired-initial-state',type=Path, help='Shared snapshot for a legacy original/repaired pair')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    def interrupted(signum,frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    try:
        result=execute(args)
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        result=dict(status='error',success=False,reason='%s: %s'%(type(exc).__name__,exc))
    (args.out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    permissions(args.out,WORKSPACE.stat().st_uid,WORKSPACE.stat().st_gid)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return {'success':0,'task_failure':2,'error':1}[result['status']]


if __name__=='__main__':
    # Catkin also installs a top-level "src". When called directly from the
    # research directory, give the spawned recorder the same unambiguous module
    # name that the batch launcher uses from the workspace root.
    if __package__ == 'src.replay':
        sys.path.insert(0, str(WORKSPACE))
        runpy.run_module('bimanual_grasp_data_repair.src.replay.replay_repaired_round',
                         run_name='__main__', alter_sys=True)
    else:
        sys.exit(main())
