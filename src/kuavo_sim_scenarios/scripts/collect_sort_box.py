#!/usr/bin/env python3
"""Owned simulation episodes + start-recording service + synthetic VR task.

Run through bimanual_grasp_data_repair/collect_data.sh, or directly inside the GPU container after sourcing
devel/setup.bash. No Quest connection or recorded demonstration is required.
--rounds sets the number of successfully validated recordings to collect.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import threading
import xmlrpc.client

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sort_box_planning import JOINTS, Planner, HumanNoise, MotionPath, SimulationClock, transform, interpolate, smoothstep, fits_cavity, inside_container, box_in_container_frame
from sort_box_planning import FLOOR_HEIGHT_M
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from bimanual_grasp_data_repair.src.replay.replay_placement import BOX_HALF_SIZE, PLACEMENT_PROTOCOL
from bimanual_grasp_data_repair.src.replay.replay_video import ReplayVideoRecorder
from bimanual_grasp_data_repair.src.repair.topics import ACTION_SLICES
from collection_batch import resume_history, write_json, write_summary
from collection_randomization import box_pose_components, validate_std_threshold, sample_episode, write_episode_scene

REFERENCE_TOPIC = '/whole_body_velocity_ik/reference/shm_mirror'
REFERENCE_RATE_HZ = 500
REPLAY_TOPICS = {'/sensors_data_raw', '/sg100_hand_state', '/sg100_hand_command',
                 '/mm/teleop_tcp_target', '/joint_cmd', '/auto_collect/state', REFERENCE_TOPIC}
REPLAY_TOPICS.update('/cam_%s/color/image_raw/compressed' % camera for camera in 'hlr')
RECORDER_NODE = '/sort_box_bag_recorder'
RELEASE_FLOOR_CLEARANCE_M = .012
FAILURE_BAG_CENTER_LIMIT_M = .050
FAILURE_BAG_FLOOR_CLEARANCE_M = .080


class PhysicalTaskFailure(RuntimeError):
    """A measured task failure, distinguishable from recording or runtime errors."""


def stop_group(process, timeout=25.):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=8.)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise RuntimeError('Process did not shut down cleanly after SIGINT')


def recording_topics(workspace):
    topics = json.loads((workspace/'src/demo/examples_code/record_data/record_topics.json').read_text())['record_topics']
    if not isinstance(topics,list) or any(not isinstance(t,str) or not t.startswith('/') for t in topics):
        raise ValueError('Invalid record_topics.json')
    missing = sorted((REPLAY_TOPICS | ACTION_SLICES.keys()).difference(topics))
    if missing:
        raise ValueError(f'record_topics.json is missing required collection topics: {missing}')
    return topics


class Recorder:
    def __init__(self, workspace, directory):
        self.directory = directory
        self.process = None
        self.started = None
        self.ready = False
        self.lock = threading.Lock()
        self.next_connection_poll = 0.
        self.missing_connections = set(REPLAY_TOPICS)
        self.topics = recording_topics(workspace)
        self.video = ReplayVideoRecorder(directory, clock_topic='/auto_collect/camera_capture_time')

    def start(self, _request):
        from std_srvs.srv import TriggerResponse
        with self.lock:
            if not self.ready:
                return TriggerResponse(False, 'Initialization has not completed')
            if self.process is not None:
                return TriggerResponse(False, 'Recording already started')
            self.log = (self.directory/'recorder.log').open('w')
            self.process = subprocess.Popen([sys.executable, str(Path(__file__).with_name('record_sort_box_bag.py')),
                                             str(self.directory/'episode.bag'), '__ns:=/',
                                             '__name:=' + RECORDER_NODE[1:]] + self.topics,
                                            env=dict(os.environ, ROS_LOG_DIR=str(self.directory/'ros_logs')),
                                            stdout=self.log,stderr=subprocess.STDOUT,start_new_session=True)
            self.started = time.monotonic()
        return TriggerResponse(True, 'Recorder launched; task must wait >=1 second')

    def connected(self):
        """Wait for active TCPROS subscriptions, not just an advertised recorder service."""
        import rospy
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError('The collection bag recorder exited before the task began')
        if time.monotonic() < self.next_connection_poll:
            return False
        self.next_connection_poll = time.monotonic() + .1
        caller = rospy.get_name()
        status, _, uri = rospy.get_master().lookupNode(RECORDER_NODE)
        if status == 1:
            try:
                status, _, connections = xmlrpc.client.ServerProxy(uri).getBusInfo(caller)
            except OSError:
                return False
            if status == 1:
                incoming = {row[4] for row in connections if row[2] == 'i' and row[5]}
                self.missing_connections = REPLAY_TOPICS - incoming
                return not self.missing_connections and (self.directory/'episode.bag.active').is_file()
        return False

    def stop(self):
        if self.process is None:
            return
        try:
            stop_group(self.process)
        finally:
            self.log.close()
        if self.process.returncode not in (0, -signal.SIGINT):
            raise RuntimeError('The collection bag recorder exited with code %s' % self.process.returncode)
        if not (self.directory/'episode.bag').is_file() or list(self.directory.glob('*.active')):
            raise RuntimeError('rosbag did not finalize')

def initial_hand_positions(workspace, gesture):
    """Return the collection SG100 preset at zero trigger, one 11-D vector per hand."""
    import yaml
    poses = []
    for side in ('left', 'right'):
        path = workspace / ('src/manipulation_nodes/motion_capture_ik/config/sg100_%s_gesture.yaml' % side)
        document = yaml.safe_load(path.read_text())
        gestures = document.get('gestures', document) if isinstance(document, dict) else document
        pose = next((p for p in gestures if p.get('name') == gesture), None)
        if pose is None or len(pose.get('position', [])) != 11:
            raise ValueError('Gesture %s: expected 11 position curves in %s' % (gesture, path))
        poses.append([float(np.interp(0., *np.asarray(curve).T)) for curve in pose['position']])
    return poses


class Task:
    def __init__(self, args, directory):
        import rospy
        from geometry_msgs.msg import Pose
        from std_msgs.msg import String
        from sensor_msgs.msg import CompressedImage
        from kuavo_msgs.msg import sensorsData, SG100HandCommand, SG100HandState
        from motion_capture_ik.msg import TeleopTcpTarget, WholeBodyIkReference, VelocityIkShadow
        self.rospy, self.Pose, self.Target = rospy, Pose, TeleopTcpTarget
        self.args, self.directory = args, directory
        self.randomization=json.loads((directory/'randomization.json').read_text())
        self.planner = Planner(args.workspace,directory/'episode_scene.xml')
        self.state = self.sensor = self.reference = self.diagnostic = None
        self.clock=SimulationClock()
        self.received = {}
        self.subscribers=[]
        def subscribe(topic, cls, field):
            def cb(msg):
                if field=='state':
                    msg=json.loads(msg.data)
                    self.clock.observe(msg['sim_time'],time.monotonic())
                setattr(self,field,msg)
                self.received[field]=time.monotonic()
            self.subscribers.append(rospy.Subscriber(topic,cls,cb,queue_size=1,tcp_nodelay=True))
        subscribe('/auto_collect/state',String,'state')
        subscribe('/sensors_data_raw',sensorsData,'sensor')
        subscribe('/sg100_hand_state',SG100HandState,'hand_state')
        # rosbag has its own native full-rate connection. This process only
        # needs a recent IK sample for startup/health and 25 Hz diagnostics.
        def reference_callback(raw):
            now=time.monotonic()
            if now-self.received.get('reference',-1e9)<.02:
                return
            self.reference=WholeBodyIkReference().deserialize(raw._buff)
            self.received['reference']=now
        self.subscribers.append(rospy.Subscriber(REFERENCE_TOPIC,rospy.AnyMsg,reference_callback,
                                                 queue_size=1,tcp_nodelay=True))
        subscribe('/whole_body_velocity_ik/diagnostics/reference',VelocityIkShadow,'diagnostic')
        for camera in 'hlr':
            subscribe('/cam_%s/color/image_raw/compressed'%camera,CompressedImage,'camera_'+camera)
        self.publisher=rospy.Publisher('/mm/teleop_tcp_target',TeleopTcpTarget,queue_size=1,tcp_nodelay=True)
        self.meta_pub=rospy.Publisher('/auto_collect/command',String,queue_size=2)
        self.hand_pub=rospy.Publisher('/sg100_hand_command',SG100HandCommand,queue_size=1,tcp_nodelay=True)
        self.String=String
        self.hand=SG100HandCommand(control_mode=7,left_enable_mask=0x7ff,right_enable_mask=0x7ff,source_id=3,skip_filter=True)
        poses=initial_hand_positions(args.workspace, args.gesture)
        self.hand.left_hand_positions,self.hand.right_hand_positions=poses
        self.hand_positions=poses
        self.seed=args.seed
        self.session=int(time.time()*1e6) % (2**63)
        self.sequence=0
        self.profile=args.effective_profile
        self.noise=HumanNoise(self.seed+7919,180.,self.profile,args.cumulative_noise_scale)
        self.motion_time=0.
        self.noise_time=0.
        self.progress_scale=1.
        self.visual_correction=np.zeros(6)
        self.visual_velocity=np.zeros(6)
        self.object_integral=np.zeros(6)
        self.object_velocity=np.zeros(6)
        self.grasp_anchor=None
        self.object_reference=None
        self.grasp_box=None
        self.last_biased_world=None
        self.last_goal_position=None
        self.plan_data=None
        self.hands=self.planner.fk(self.planner.q0).copy()
        self.q=self.planner.q0.copy()
        self.pinch=np.zeros(2)  # left/right inward command biases, independently sampled
        self.stage='initialization'
        self.control_state=TeleopTcpTarget.CONTROL_ARMED
        self.target_ready=False
        self.noise_enabled=False
        self.last_tick=time.monotonic()
        self.next_publication=self.last_tick
        self.last_meta=-1e9
        self.publish_intervals=[]
        self.previous_publication=None
        self.log=(directory/'commands.jsonl').open('w')
        self.peak_box_z=-np.inf
        self.initial_box_z=None

    def close(self):
        self.log.close()
        for s in self.subscribers: s.unregister()
        for p in (self.publisher,self.meta_pub,self.hand_pub): p.unregister()

    def body(self,name):
        b=self.state['bodies'][name]
        return transform(b['p'],b['R'])

    def pose_msg(self,t):
        p=self.Pose()
        p.position.x,p.position.y,p.position.z=t[:3,3]
        p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w=Rot.from_matrix(t[:3,:3]).as_quat()
        return p

    def sim_time(self):
        return self.clock.now(time.monotonic())

    def tick(self):
        rospy=self.rospy
        if rospy.is_shutdown(): raise RuntimeError('ROS shutdown')
        now=time.monotonic(); dt=min(.05,now-self.last_tick); self.last_tick=now
        nominal=self.hands.copy(); command=nominal.copy()
        if self.grasp_anchor is None:
            inward_axis = np.array(self.plan_data['box'])[:3,1] if self.plan_data else np.array([0.,1.,0.])
            command[0,:3,3]-=self.pinch[0]*inward_axis
            command[1,:3,3]+=self.pinch[1]*inward_axis
        else:
            anchor=self.grasp_anchor.copy()
            lower_hands=self.motion.sample(self.plan_data['phase_times']['lower'])[0]
            opening=0.
            if self.motion_time>=self.plan_data['phase_times']['lower']:
                opening=max(0.,.5*((nominal[0,1,3]-lower_hands[0,1,3])-(nominal[1,1,3]-lower_hands[1,1,3])))
            offset=self.grasp_preload-self.pinch+opening
            anchor[0,1,3]+=offset[0];anchor[1,1,3]-=offset[1]
            command=self.object_reference[None]@anchor
            if self.motion_time>=self.plan_data['phase_times']['release']:
                command[:,2,3]+=nominal[:,2,3].mean()-lower_hands[:,2,3].mean()
        biased=command.copy()
        self.last_biased_world=biased.copy()
        error=self.noise.sample(self.noise_time) if self.noise_enabled else np.zeros(13)
        # Establish bilateral contact before exposing the grasp to the full
        # accumulated carry error. The reach is still noisy; loading up all
        # drift before either palm touches tended to tip the box with one hand.
        noise_gain=1.
        if self.plan_data is not None:
            grasp=self.plan_data['phase_times']['grasp']
            reach_gain=float(self.profile.get('reach_noise_scale',.35))
            noise_gain=reach_gain+(1.-reach_gain)*smoothstep((self.motion_time-grasp)/1.6)
        error*=noise_gain
        common_rotation=Rot.from_rotvec(error[6:9]).as_matrix()
        left_tcp_axes=command[0,:3,:3]@self.planner.hand_to_tcp[0][:3,:3]
        relative_position=common_rotation@left_tcp_axes@error[3:6]
        relative_rotation=left_tcp_axes@error[9:12]
        midpoint=command[:,:3,3].mean(axis=0)
        for i in range(2):
            sign=-1. if i==0 else 1.
            command[i,:3,3]=midpoint+common_rotation@(command[i,:3,3]-midpoint)+error[:3]+sign*.5*relative_position
            command[i,:3,:3]=common_rotation@Rot.from_rotvec(sign*.5*relative_rotation).as_matrix()@command[i,:3,:3]
        drift=np.array([np.r_[c[:3,3]-b[:3,3],Rot.from_matrix(c[:3,:3]@b[:3,:3].T).as_rotvec()]
                        for c,b in zip(command,biased)])
        observed_torso=self.body('waist_yaw_link') if self.state else None
        torso_q=self.motion.torso_configuration(self.motion_time) if self.plan_data is not None else self.q
        source,feature=self.planner.source_poses(command,torso_q,observed_torso)
        feature[2]+=error[12]
        msg=self.Target()
        self.sequence+=1
        msg.header.seq=self.sequence; msg.header.stamp=rospy.Time.now()
        msg.header.frame_id='ik_session_base'
        msg.mapper_receive_stamp=msg.mapper_publish_stamp=msg.header.stamp
        msg.left_controlled_frame='left_teleop_tcp'; msg.right_controlled_frame='right_teleop_tcp'
        msg.left_tcp_pose,msg.right_tcp_pose=[self.pose_msg(t) for t in source]
        msg.left_valid=msg.right_valid=True
        msg.source=self.Target.SOURCE_QUEST_CONTROLLER
        msg.body_tracking_frame='quest_tracking_robot_axes'
        calibration=Rot.from_euler('xyz',[np.pi/2,0,np.pi/2]).as_matrix()
        chest=transform([0,0,1.+feature[0]/.5],Rot.from_euler('xyz',[0,feature[1],feature[2]/.7]).as_matrix()@calibration)
        root=transform([0,0,0],np.eye(3)); head=chest.copy(); head[2,3]+=.35
        ls=chest.copy(); ls[1,3]+=.20; rs=chest.copy(); rs[1,3]-=.20
        for key,t in zip(('root','chest','head','left_shoulder','right_shoulder'),(root,chest,head,ls,rs)):
            setattr(msg,key+'_pose',self.pose_msg(t)); setattr(msg,key+'_valid',True)
        msg.body_high_confidence=True
        msg.body_coordinate_epoch=1
        msg.session_id=self.session; msg.generation=1; msg.absolute_state=2
        msg.control_state=self.control_state; msg.control_valid=True
        msg.torso_control_enabled=True
        msg.torso_position_hold=False
        if self.target_ready:
            self.publisher.publish(msg)
            published=time.monotonic()
            if self.previous_publication is not None:self.publish_intervals.append(published-self.previous_publication)
            self.previous_publication=published
        self.hand.header.stamp=msg.header.stamp
        self.hand_pub.publish(self.hand)
        if self.state:
            self.peak_box_z=max(self.peak_box_z,self.body('sort_box')[2,3])
        # Raw targets are recorded at full rate. Serialize heavy diagnostic
        # arrays at 25Hz to keep disk/JSON work out of most publication cycles.
        if self.state and now-self.last_meta>=.04:
            self.last_meta=now
            payload=dict(stage=self.stage,sim_time=self.state['sim_time'],stamp=msg.header.stamp.to_sec(),
                         source='synthetic_quest_style',hand_frames=['l_hand_base','r_hand_base'],pose_frame='world',
                         nominal_hands=nominal.tolist(),command_hands=command.tolist(),drift=drift.tolist(),
                         pinch_each_m=self.pinch.tolist(),mode='whole_body',trajectory_time=self.motion_time,
                         noise_time=self.noise_time,
                         progress_scale=self.progress_scale,
                         common_visual_correction=self.visual_correction.tolist(),
                         grasp_reference_mode='box-relative command attachment' if self.grasp_anchor is not None else 'reach-to-grasp',
                         waist_yaw_noise_rad=float(error[12]),human_error_components=error.tolist(),
                         torso_intent_height_pitch_yaw=feature.tolist(),
                         torso_guide_q=torso_q[:4].tolist(),
                         noise_envelope=float(noise_gain),
                         measured_hand_gap_m=float(np.linalg.norm(self.body('l_hand_base')[:3,3]-self.body('r_hand_base')[:3,3])),
                         command_hand_gap_m=float(np.linalg.norm(command[0,:3,3]-command[1,:3,3])))
            payload.update(measured_hands=[self.body(n).tolist() for n in ('l_hand_base','r_hand_base')],
                           box=self.state['bodies']['sort_box'],contacts=self.state['contacts'],
                           measured_q=list(self.sensor.joint_data.joint_q) if self.sensor else None,
                           reference_q=list(self.reference.q) if self.reference else None)
            tcp_cmd=[command[i]@self.planner.hand_to_tcp[i] for i in range(2)]
            tcp_real=[self.body(n)@self.planner.hand_to_tcp[i] for i,n in enumerate(('l_hand_base','r_hand_base'))]
            payload.update(command_tcp_gap_m=float(np.linalg.norm(tcp_cmd[0][:3,3]-tcp_cmd[1][:3,3])),
                           measured_tcp_gap_m=float(np.linalg.norm(tcp_real[0][:3,3]-tcp_real[1][:3,3])))
            text=json.dumps(payload)
            self.meta_pub.publish(self.String(data=text)); self.log.write(text+'\n')
        self.next_publication+=1./self.args.publish_hz
        if self.next_publication<time.monotonic()-2./self.args.publish_hz:
            self.next_publication=time.monotonic()
        time.sleep(max(0.,self.next_publication-time.monotonic()))

    def wait(self,predicate,timeout,description):
        deadline=time.monotonic()+timeout
        while not predicate():
            if time.monotonic()>deadline:
                raise RuntimeError('Timeout: '+description)
            self.tick()

    def fresh(self,field,age=.75):
        return time.monotonic()-self.received.get(field,-1e9)<age

    def hold(self,seconds):
        start=self.sim_time(); wall=time.monotonic()
        while self.sim_time()-start<seconds:
            if time.monotonic()-wall>max(15.,seconds*5.): raise RuntimeError('Simulation stalled')
            self.health(); self.tick()

    def health(self):
        if not self.fresh('state') or not self.fresh('sensor'):
            raise RuntimeError('Lost physics/controller telemetry')
        if self.state['arm_table_contacts']>0:
            raise PhysicalTaskFailure('Arm/hand contacted table')
        if self.control_state==self.Target.CONTROL_ACTIVE and (not self.fresh('reference',1.)
                or not self.reference.valid or not self.reference.takeover_active):
            raise RuntimeError('Lost absolute-IK execution ownership')
        if self.initial_box_z and self.body('sort_box')[2,3]<.55:
            raise PhysicalTaskFailure('Box fell off table')

    def update_grasp_reference(self,delta):
        """Object-relative shared servo; never changes inter-hand noise/pinch.

        Follow actual carton motion first, with a bounded lead toward the task
        goal. An object slipping down therefore cannot be left behind by palms
        blindly continuing upward. All changes are robot command poses only.
        """
        plan=self.plan_data
        if self.grasp_anchor is None or self.motion_time>=plan['phase_times']['release']:
            return 0.
        actual=self.body('sort_box')
        # Subtract the rotating centre-to-palm offset as the grasp aligns with the shell.
        lever=np.array(plan['grasp_hand_center'])-np.array(plan['box'])[:3,3]
        grasp_rotation=np.array(plan['grasp_hand_rotation'])
        goal=self.hands[:,:3,3].mean(axis=0)-self.hands[0,:3,:3]@grasp_rotation.T@lever
        progress=smoothstep((self.motion_time-plan['phase_times']['grasp'])/
                            (plan['phase_times']['transfer']-plan['phase_times']['grasp']))
        goal+=(1.-progress)*(self.grasp_box[:3,3]-np.array(plan['box'])[:3,3])
        ramp=float(smoothstep((self.motion_time-plan['phase_times']['grasp'])/.6))
        desired_rotation=interpolate(self.grasp_box,self.body('sort_container'),float(smoothstep(
            (self.motion_time-plan['phase_times']['grasp'])/5.)))[:3,:3]
        position_error=goal-actual[:3,3]
        orientation_error=Rot.from_matrix(desired_rotation@actual[:3,:3].T).as_rotvec()
        error=np.r_[position_error,orientation_error]
        velocity=np.zeros(3) if self.last_goal_position is None else np.clip((goal-self.last_goal_position)/max(delta,.001),-.20,.20)
        self.last_goal_position=goal.copy()
        # WBC has finite stiffness under the squeezing/contact load. A 2-4cm
        # command lead could not overcome that steady tracking error and made
        # the object-following servo stall without lifting the carton.
        bound=np.array([.10,.08,.12,.25,.25,.25])
        proposal=np.clip(self.object_integral+.20*error*delta,-bound,bound)
        target=np.r_[1.2*position_error+.35*velocity,.65*orientation_error]+proposal
        # Anti-windup: keep memory only while the lead is not saturated or the
        # requested correction moves back into its supported envelope.
        admissible=(np.abs(target)<bound)|(target*error<0.)
        self.object_integral=np.where(admissible,proposal,self.object_integral)
        target=np.clip(np.r_[1.2*position_error+.35*velocity,.65*orientation_error]+self.object_integral,-bound,bound)*ramp
        desired=self.grasp_box.copy()
        desired[:3,3]=actual[:3,3]+target[:3]
        desired[:3,:3]=Rot.from_rotvec(target[3:]).as_matrix()@actual[:3,:3]
        # Filter the whole object reference, not just the lead. Directly
        # feeding back unfiltered box motion also feeds contact chatter into
        # both palms and can create a positive-feedback oscillation.
        frame_error=np.r_[desired[:3,3]-self.object_reference[:3,3],
                          Rot.from_matrix(desired[:3,:3]@self.object_reference[:3,:3].T).as_rotvec()]
        acceleration=np.clip(64.*frame_error-16.*self.object_velocity,
                             -np.r_[[.30]*3,[1.2]*3],np.r_[[.30]*3,[1.2]*3])
        self.object_velocity=np.clip(self.object_velocity+delta*acceleration,
                                     -np.r_[[.15]*3,[.50]*3],np.r_[[.15]*3,[.50]*3])
        self.object_reference[:3,3]+=delta*self.object_velocity[:3]
        self.object_reference[:3,:3]=Rot.from_rotvec(delta*self.object_velocity[3:]).as_matrix()@self.object_reference[:3,:3]
        self.visual_correction=np.r_[self.object_reference[:3,3]-actual[:3,3],
            Rot.from_matrix(self.object_reference[:3,:3]@self.grasp_box[:3,:3].T).as_rotvec()]
        return float(np.linalg.norm(position_error))

    def initialize(self):
        required=['state','sensor','hand_state','camera_h','camera_l','camera_r']
        self.wait(lambda: all(self.fresh(k,2.) for k in required),self.args.startup_timeout,'states + three rendered cameras')
        self.rospy.wait_for_service('/sim_start',timeout=5.)
        self.wait(lambda:self.rospy.get_param('/scene_initial_head_pose/completed',False),40.,'head initialization')
        self.wait(lambda: all(len(actual)==11 and np.max(np.abs(np.array(actual)-target))<.04
                             for actual,target in zip((self.hand_state.left_hand_positions,self.hand_state.right_hand_positions),self.hand_positions)),
                  15.,'fixed YAML SG100 posture')
        measured=np.array(self.sensor.joint_data.joint_q)
        if len(measured)<20 or np.max(np.abs(measured[:18]-self.planner.q0))>.12:
            raise RuntimeError('Startup pose differs from safe lower=0/raised-arm pose: '+str(measured[:18]))
        self.health()
        self.hands=np.array([self.body('l_hand_base'),self.body('r_hand_base')])
        self.q=measured[:18].copy()
        self.initial_box_z=self.body('sort_box')[2,3]
        # Cameras continue to the native bag writer; this command producer
        # only needed one fresh frame to establish readiness.
        for s in self.subscribers:
            if s.resolved_name.startswith('/cam_'):s.unregister()
        self.rospy.loginfo('Planning continuous whole-body sort_box, waist yaw free')
        plan=self.planner.plan(self.body('sort_box'),self.body('sort_container'),self.profile,
                               seed=self.seed,hand_y=self.args.hand_y,
                               pinch_mean=self.args.pinch_mean,pinch_threshold=self.args.pinch_threshold,
                               grasp_offsets_xz=self.randomization['grasp_offsets_xz_m'])
        plan.update(hand_base_to_controller_tcp=[t.tolist() for t in self.planner.hand_to_tcp],
                    source_shoulder_alignment=[t.tolist() for t in self.planner.alignment],
                    fixed_hand_positions_rad=self.hand_positions,pose_frame='world',angles='radians',
                    randomization=self.randomization)
        (self.directory/'plan.json').write_text(json.dumps(plan,indent=2))
        self.motion=MotionPath(plan)
        self.plan_data=plan
        # First ARMED packet must anchor against the completed measured startup
        # pose, never the controller's transient pre-initialization posture.
        self.target_ready=True
        self.rospy.loginfo('Plan: whole_body, pinch left/right=%s mm; grasp offsets=%s',
                          (np.asarray(plan['pinch_each_m'])*1000).round(2).tolist(),plan['grasp_offsets_m'])
        self.wait(lambda:self.diagnostic is not None and self.diagnostic.session_id==self.session
                  and self.diagnostic.session_anchor_valid,25.,'IK ARMED session anchor')
        # The large diagnostic ROS message is only needed during the handshake.
        for subscriber in self.subscribers:
            if subscriber.resolved_name=='/whole_body_velocity_ik/diagnostics/reference':
                subscriber.unregister()
        self.control_state=self.Target.CONTROL_ACTIVE
        self.wait(lambda:self.reference is not None and self.fresh('reference') and
                  self.reference.session_id==self.session and self.reference.valid and self.reference.takeover_active,
                  30.,'IK reference + execution ownership')
        self.hold(1.)
        return plan

    def run(self,recorder):
        from std_srvs.srv import Trigger
        from episode_initial_state import capture_initial_state
        plan=self.initialize()
        self.wait(lambda: recorder.video.ready, 15., 'four synchronized camera views and their capture time')
        recorder.video.start(self.state['sim_time'])
        recorder.ready=True
        self.rospy.wait_for_service('/data_collector/start_recording',timeout=5.)
        response=self.rospy.ServiceProxy('/data_collector/start_recording',Trigger)()
        if not response.success: raise RuntimeError(response.message)
        self.stage='recording_warmup'
        try:
            self.wait(recorder.connected, 15., 'recorder topic connections')
        except RuntimeError as exc:
            raise RuntimeError(f'{exc}; unconnected topics: {sorted(recorder.missing_connections)}') from exc
        # Allow a full second of usable measurements after recorder connections.
        start=time.monotonic(); self.hold(1.)
        while time.monotonic()-start<1.: self.tick()
        if recorder.process.poll() is not None: raise RuntimeError('Recorder exited during warm-up')
        # Capture the state with the original command active. The service may
        # briefly stop physics; continue feeding the wall-clock IK lease.
        with ThreadPoolExecutor(max_workers=1) as pool:
            capture = pool.submit(capture_initial_state, self.directory/'initial_state.json',
                                  self.directory/'episode_scene.xml')
            while not capture.done():
                self.tick()
            initial = capture.result()
        warmup_wall=time.monotonic()-start
        motion_start=max(self.sim_time(),initial['boundary_sim_s']);last_motion_clock=motion_start;wall_start=time.monotonic();grasp_checked=False
        alignment_wait=0.;gate_wait={'transfer':0.,'lower':0.}
        self.noise_enabled=True
        while self.motion_time<self.motion.duration:
            clock=self.sim_time();delta=np.clip(clock-last_motion_clock,0.,.05);last_motion_clock=clock
            self.noise_time=clock-motion_start
            desired_scale=1.
            lag=self.update_grasp_reference(delta)
            if plan['phase_times']['grasp']<self.motion_time<=plan['phase_times']['lower']:
                # Finite stiffness and the filtered grasp reference normally
                # leave several cm of lag. Do not slow the whole body for that
                # normal offset, which previously made a 5.8s reach take 12s.
                excess=max(0.,lag-.055)
                desired_scale=float(np.clip(1./(1.+(excess/.060)**2),.35,1.))
            self.progress_scale+=(desired_scale-self.progress_scale)*(1.-np.exp(-delta/.25))
            proposed=min(self.motion.duration,self.motion_time+delta*self.progress_scale)
            footprint=box_in_container_frame(self.body('sort_box'),np.array([.15]*3),self.body('sort_container'))
            fits=fits_cavity(footprint)
            gate=None
            for phase in ('transfer','lower'):
                boundary=plan['phase_times'][phase]
                if self.motion_time<=boundary and proposed>boundary:
                    near_floor=np.min(footprint[:,2]) < FLOOR_HEIGHT_M + RELEASE_FLOOR_CLEARANCE_M
                    bottom_fits=fits_cavity(footprint[np.argsort(footprint[:,2])[:4]])
                    safe=fits if phase=='transfer' else (fits or bottom_fits) and (self.state['contacts']['bottom']>2. or near_floor)
                    if not safe:gate=boundary;break
            if gate is not None:
                # One physical alignment gate, not a pause at numerical knots.
                # At these task extrema the path has zero vertical velocity.
                proposed=gate;alignment_wait+=delta
                gate_name='transfer' if gate==plan['phase_times']['transfer'] else 'lower'
                gate_wait[gate_name]+=delta
                if gate_wait[gate_name]>10.:
                    raise PhysicalTaskFailure('Box alignment/support did not become ready before '+('lowering' if gate==plan['phase_times']['transfer'] else 'release'))
            self.motion_time=proposed
            self.hands,self.q,self.pinch,self.stage=self.motion.sample(self.motion_time)
            self.health();self.tick()
            self.rospy.loginfo_throttle(1.,'Collect stage: %s, box z=%.3f',self.stage,self.body('sort_box')[2,3])
            if not grasp_checked and self.motion_time>=plan['phase_times']['grasp']:
                grasp_checked=True;c=self.state['contacts']
                if min(c['left'],c['right'])<.5:
                    raise PhysicalTaskFailure('No bilateral box contact after continuous grasp: '+json.dumps(c))
                self.grasp_box=self.body('sort_box')
                self.grasp_anchor=np.linalg.inv(self.grasp_box)[None]@self.last_biased_world
                self.grasp_preload=self.pinch.copy()
                self.object_reference=self.grasp_box.copy()
            if self.stage=='transfer' and self.body('sort_box')[2,3]<self.initial_box_z+.10:
                raise PhysicalTaskFailure('Lost box height during transfer')
            if time.monotonic()-wall_start>self.motion.duration*6.:
                raise RuntimeError('Motion simulation timeout')
        self.stage='verify'
        last_motion_stamp=self.rospy.Time.now().to_sec()
        stable_since=None; start=self.state['sim_time']
        while self.state['sim_time']-start<8.:
            b=self.state['bodies']['sort_box']
            ok=inside_container(self.body('sort_box'),np.array(b['velocity']),
                np.array([.15]*3),self.body('sort_container'),self.state['contacts'])
            stable_since=(self.state['sim_time'] if stable_since is None else stable_since) if ok else None
            if stable_since is not None and self.state['sim_time']-stable_since>1.5:
                return dict(success=True,physical_success=True,mode=plan['mode'],peak_box_z=self.peak_box_z,
                            first_task_motion_sim_time=motion_start,warmup_wait_wall_s=warmup_wall,
                            expected_reference_rate_hz=REFERENCE_RATE_HZ,
                            initial_boundary_sim_s=initial['boundary_sim_s'],
                            last_motion_ros_s=last_motion_stamp,
                            trajectory_schema_version=plan['schema_version'],waist_yaw_locked=False,alignment_wait_sim_s=alignment_wait,
                            physical_gate_wait_s=gate_wait,
                            pinch_each_m=plan['pinch_each_m'],grasp_offsets_m=plan['grasp_offsets_m'],
                            publication_interval_ms_percentiles=np.percentile(np.array(self.publish_intervals)*1000,[50,95,99]).tolist(),
                            final_state=self.state)
            self.health();self.tick()
        raise PhysicalTaskFailure('Box did not settle released inside container; position=%s contacts=%s' %
                           (self.state['bodies']['sort_box']['p'],self.state['contacts']))


def permissions(directory,uid,gid):
    for path in [directory]+list(directory.rglob('*')):
        if path.is_symlink(): continue
        if os.geteuid()==0: os.chown(path,uid,gid)
        path.chmod(0o775 if path.is_dir() else 0o664)


def audit_reference_stream(messages, boundary_ros_s, last_motion_ros_s=None):
    """Verify producer sequence continuity and header time in the finalized bag."""
    expected_names = ['base_x','base_y','base_yaw'] + JOINTS
    first = previous = session = None
    count = 0
    max_dt = 0.
    for _, message, _ in messages:
        seq = message.reference_seq
        stamp = message.header.stamp.to_nsec()
        identity = (message.producer_instance, message.session_id, message.generation)
        if first is None:
            first = (seq, stamp)
            session = identity
        if previous is not None:
            if seq != previous[0]+1 or stamp <= previous[1]:
                raise ValueError('IK recording discontinuity: seq %d -> %d, header delta %.6f s' %
                                 (previous[0], seq, (stamp-previous[1])*1.e-9))
            max_dt = max(max_dt,(stamp-previous[1])*1.e-9)
        if (identity != session or not message.valid or not message.takeover_active
                or not message.base_feedback_valid or not message.session_anchor_valid or message.safety_braking
                or message.authority_state != message.AUTHORITY_ACTIVE or message.dof_layout_version != 1
                or list(message.dof_names) != expected_names):
            raise ValueError(f'Inactive or incompatible IK recording at seq {seq}')
        if not all(len(v)==21 and np.isfinite(v).all() for v in (message.q,message.dq,message.ddq)):
            raise ValueError(f'Invalid IK joint data at seq {seq}')
        count += 1
        previous = (seq, stamp)
    if count < 2:
        raise ValueError('Missing 500 Hz IK reference stream')
    first_s, last_s = first[1]*1.e-9, previous[1]*1.e-9
    if not first_s <= boundary_ros_s < last_s:
        raise ValueError('The recorded IK stream does not bracket the initial physics checkpoint')
    if last_motion_ros_s is not None and not boundary_ros_s <= last_motion_ros_s <= last_s:
        raise ValueError('The recorded IK stream does not cover the entire motion')
    rate = (count-1)*1.e9/(previous[1]-first[1])
    # ROS is scheduled on wall time. Require every sequence and a measured
    # mean within 5% of the solver cadence; keep the worst timing gap for review.
    if abs(rate-REFERENCE_RATE_HZ) > REFERENCE_RATE_HZ*.05:
        raise ValueError(f'IK stream measured {rate:.2f} Hz; expected 500 Hz')
    return dict(expected_hz=REFERENCE_RATE_HZ, measured_hz=rate, frames=count,
                first_reference_seq=first[0], last_reference_seq=previous[0],
                first_header_ros_s=first_s, last_header_ros_s=last_s, max_header_delta_s=max_dt)


def failure_bag_retention(directory, result):
    """Decide whether a failed recording shows a placement followed by an actual release."""
    if not (directory/'episode.bag').is_file():
        return dict(retained=False, reason='no_finalized_bag')
    if result.get('physical_success') is True:
        # Task.run already observed the full release and stable, flat placement.
        return dict(retained=True, reason='placement_verified_before_recording_error')
    if result.get('stage') not in ('release', 'withdraw', 'verify'):
        return dict(retained=False, reason='release_not_reached')

    try:
        state = result['final_state']
        target = state['bodies']['sort_container']
        container = transform(target['p'], target['R'])

        def center_in_target(body):
            center = np.asarray(body['p'], dtype=float).reshape(3)
            local_xy = (container[:3, :3].T @ (center - container[:3, 3]))[:2]
            # Local coordinates come from subtracting world poses; allow roundoff at 50 mm.
            return np.all(np.abs(local_xy) <= FAILURE_BAG_CENTER_LIMIT_M + 1e-12)

        if not center_in_target(state['bodies']['sort_box']):
            return dict(retained=False, reason='box_center_outside_target')
        forces = state['contacts']
        if not np.isfinite([forces[k] for k in ('left', 'right', 'bottom')]).all():
            raise ValueError('Non-finite final contact force')
        if forces['bottom'] <= 2.:
            return dict(retained=False, reason='no_box_floor_support')
        if not 0. <= forces['left'] + forces['right'] < .25:
            return dict(retained=False, reason='hands_not_clear')

        phases = json.loads((directory/'plan.json').read_text())['phase_times']
        release_start, release_end = phases['lower'], phases['release']
        grip_at_target = False
        initial_gaps = None
        with (directory/'commands.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['stage'] not in ('lower', 'release', 'withdraw'):
                    continue
                t = row['trajectory_time']
                gaps = np.array([row['command_hand_gap_m'], row['measured_hand_gap_m']], dtype=float)
                if not np.isfinite(gaps).all():
                    raise ValueError('Non-finite hand gap')
                # The alignment gate can hold exactly at the lower endpoint while
                # MotionPath.sample() already reports "release". Update the baseline
                # even on these held samples, so drift there cannot count as opening.
                if t <= release_start + 1e-9:
                    initial_gaps = gaps
                    contacts = row['contacts']
                    if (not grip_at_target and min(contacts['left'], contacts['right']) >= .5
                            and center_in_target(row['box'])):
                        # Confirm the carton was carried down to the shell, even
                        # when a hand unloaded just before reaching the floor.
                        box = transform(row['box']['p'], row['box']['R'])
                        lowest = box_in_container_frame(box, BOX_HALF_SIZE, container)[:, 2].min()
                        grip_at_target = contacts['bottom'] > 2. or lowest < FLOOR_HEIGHT_M + FAILURE_BAG_FLOOR_CLEARANCE_M
                elif (t <= release_end + 1e-9 and grip_at_target and initial_gaps is not None
                      and np.all(gaps - initial_gaps >= .010)):
                    return dict(retained=True, reason='placed_and_released')
        return dict(retained=False, reason='release_motion_unconfirmed' if grip_at_target else 'no_bilateral_grip_at_target')
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(retained=False, reason='missing_placement_evidence', detail=str(exc))


def finalize_episode(output,directory,index,result):
    """Validate the closed recording, then archive or discard the whole attempt."""
    if directory != output/('round_%04d' % index):
        raise ValueError('Unexpected collection staging directory: %s' % directory)
    checkpoint = directory/'initial_state.json'
    check_stream = checkpoint.is_file() or 'expected_reference_rate_hz' in result
    if result['success'] or (check_stream and (directory/'episode.bag').is_file()):
        try:
            import rosbag
            if list(directory.glob('*.bag.active')):
                raise RuntimeError('Recording still has an incomplete .bag.active file')
            with rosbag.Bag(str(directory/'episode.bag')) as bag:
                recorded=bag.get_type_and_topic_info().topics
                result['recorded_topics']=list(recorded)
                # Older archivers accepted pre-checkpoint recordings without the observer topic.
                required = REPLAY_TOPICS if check_stream else REPLAY_TOPICS - {'/auto_collect/state'}
                missing = sorted(required.difference(recorded))
                if missing:
                    raise ValueError('Missing required recorded topics: '+str(missing))
                if check_stream:
                    from episode_initial_state import read_initial_state
                    boundary = read_initial_state(checkpoint,directory/'episode_scene.xml')['boundary_ros_s']
                    result['reference_recording'] = audit_reference_stream(
                        bag.read_messages(topics=[REFERENCE_TOPIC]), boundary, result.get('last_motion_ros_s'))
                    for name in ACTION_SLICES:
                        if (name not in recorded or recorded[name].msg_type != 'sensor_msgs/JointState'
                                or recorded[name].message_count != recorded[REFERENCE_TOPIC].message_count):
                            raise ValueError(f'{name} must contain one JointState per IK reference')
        except Exception as exc:
            error = 'Finalized bag validation failed: '+str(exc)
            result['recording_validation_error']=error
            result['success']=False
            result.setdefault('error',error)
    result['placement_protocol'] = PLACEMENT_PROTOCOL
    category='success' if result['success'] else 'failure'
    destination=output/category/directory.name
    if destination.exists():
        raise FileExistsError('Refusing to overwrite an archived episode: %s'%destination)
    error=result.get('error') or next((result[k] for k in (
        'recorder_error','task_close_error','service_shutdown_error','shutdown_error') if k in result),None)
    summary = dict(round=index, seed=result.get('seed'), success=result['success'], error=error,
                   directory=None, bag_files=[])
    if not result['success']:
        retention = failure_bag_retention(directory, result)
        summary['failure_bag_retention'] = retention
        if not retention['retained']:
            shutil.rmtree(directory)
            return summary
        result['failure_bag_retention'] = retention
        (directory/'episode.bag.active').unlink(missing_ok=True)
    # roslaunch creates an absolute link back to the temporary staging path.
    latest_log = directory/'ros_logs/latest'
    if latest_log.is_symlink():
        latest_log.unlink()
    relative=destination.relative_to(output).as_posix()
    result['directory']=relative
    result['bag_files']=sorted(p.name for p in directory.glob('*.bag*') if p.is_file())
    (directory/'task_result.txt').write_text(category+'\n')
    write_json(directory/'result.json', result)
    destination.parent.mkdir(parents=True,exist_ok=True)
    directory.rename(destination)
    summary.update(directory=relative, bag_files=result['bag_files'])
    return summary


def workspace_path(value, workspace):
    path = Path(value).expanduser()
    host = os.environ.get('KUAVO_HOST_WORKSPACE')
    if host and (path == Path(host) or Path(host) in path.parents):
        path = path.relative_to(host)
    return (workspace/path).resolve()


def resume_switch(value):
    if value.lower() in ('true', 'false'):
        return value.lower() == 'true'
    raise argparse.ArgumentTypeError('resume 必须为 true 或 false')


def yaml_options(path, allowed):
    values = yaml.safe_load(path.read_text())
    if not isinstance(values, dict):
        raise ValueError('采集配置应为 YAML 键值表：%s' % path)
    tokens = []
    for name, value in values.items():
        if name not in allowed:
            raise ValueError('未知的采集配置项：%s' % name)
        if value is None and name == 'origin_data_path':
            continue
        if name == 'data_path' and value is None:
            value = ''
        tokens.append('--' + name)
        tokens.extend(map(str, value if isinstance(value, list) else [value]))
    return tokens


def parse_args(argv=None):
    """Resolve and validate all sampling settings before any ROS/file side effects.

    cumulative_*_std has units per sqrt(second), not a per-tick standard
    deviation. Translations use metres, cumulative rotations use radians,
    and the box spawn yaw uses radians.
    The resolved profile is frozen into config.json for reproducible episodes.
    """
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[3])
    parser.add_argument('--config', type=Path, help='采集 YAML，相对路径从工作空间根目录解析')
    parser.add_argument('--resume', type=resume_switch, default=False, metavar='true|false')
    parser.add_argument('--data_path', default='rosbag', help='新批次的存放根目录，相对于工作空间，按 auto_sort_box 分类')
    parser.add_argument('--origin_data_path', help='续采的原始批次目录，开启 resume 时必填')
    parser.add_argument('--rounds',type=int,default=1,
                        help='Total target of successful recordings across the batch, including archived successes on resume')
    parser.add_argument('--seed',type=int,default=1)
    sampling_options={'cumulative_noise_scale': 0, 'pinch_mean': 0, 'pinch_threshold': 0,
                      'grasp_std': 2, 'grasp_threshold': 2,
                      'box_position_std': 3, 'box_position_threshold': 3,
                      'target_position_std': 2, 'target_position_threshold': 2}
    parser.add_argument('--cumulative_noise_scale',type=float,
                        help='Multiplier of all five cumulative-noise std strengths; thresholds unchanged (default 1)')
    for channel,units in [('common_position','m'),('relative_position','m'),
                          ('common_rotation','rad'),('relative_rotation','rad'),('yaw','rad')]:
        count=0 if channel=='yaw' else 3
        for suffix in ('std','threshold'):
            name='cumulative_'+channel+'_'+suffix
            sampling_options[name]=count
            help_text=('Zero-mean Gaussian increment strength (%s/sqrt(s)); per-step SD = std*sqrt(0.05)'%units
                       if suffix=='std' else 'Non-negative per-component soft limit +/-threshold (%s); 0 disables component'%units)
            kwargs={'nargs':count,'metavar':('X','Y','Z')} if count else {}
            parser.add_argument('--'+name,type=float,help=help_text,**kwargs)
    parser.add_argument('--pinch_mean',type=float,help='Independent L/R uniform inward bias centre (m)')
    parser.add_argument('--pinch_threshold',type=float,help='Uniform half-range about pinch_mean (m); 0 fixes bias')
    parser.add_argument('--grasp_std',type=float,nargs=2,metavar=('X','Z'),
                        help='Zero-mean independent L/R side-grasp standard deviations (m; default 0.015 0.015)')
    parser.add_argument('--grasp_threshold',type=float,nargs=2,metavar=('X','Z'),
                        help='Clip grasp samples to +/-threshold (m; default 0.03 0.03)')
    parser.add_argument('--box_position_std',type=float,nargs='+',metavar='VALUE',
                        help='Box spawn SD: world X (m), Y (m), yaw (rad); legacy X Y holds yaw fixed')
    parser.add_argument('--box_position_threshold',type=float,nargs='+',metavar='VALUE',
                        help='Symmetric box spawn bounds: X (m), Y (m), yaw (rad)')
    parser.add_argument('--target_position_std',type=float,nargs=2,metavar=('X','Y'),
                        help='Target container world X/Y spawn standard deviations (m)')
    parser.add_argument('--target_position_threshold',type=float,nargs=2,metavar=('X','Y'),
                        help='Target container world X/Y clipping bounds (m)')
    parser.add_argument('--hand_y',type=float,default=.218)
    parser.add_argument('--publish_hz',type=float,default=100.)
    parser.add_argument('--noise_profile',type=Path,help='JSON settings; explicit CLI options override corresponding keys')
    parser.add_argument('--gesture',default='open')
    parser.add_argument('--startup_timeout',type=float,default=150.)
    parser.add_argument('--output_dir',type=Path,
                        help='Exact new batch directory (default: <data_path>/auto_sort_box/auto_sort_box_YYYYMMDD_HHMMSS)')
    parser.add_argument('--master_port',type=int,default=11361)
    parser.add_argument('--host_uid',type=int,default=None)
    parser.add_argument('--host_gid',type=int,default=None)
    argv = list(sys.argv[1:] if argv is None else argv)
    # Parse just the config location first; feed YAML through the very same
    # option types, arities and validation as explicit command-line arguments.
    bootstrap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    bootstrap.add_argument('--config')
    bootstrap.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[3])
    boot, _ = bootstrap.parse_known_args(argv)
    workspace = boot.workspace.resolve()
    defaults = []
    if boot.config:
        config_path = workspace_path(boot.config, workspace)
        try:
            allowed = set(sampling_options) | {
                'rounds', 'seed', 'resume', 'data_path', 'origin_data_path', 'gesture', 'hand_y', 'publish_hz',
                'startup_timeout', 'noise_profile', 'master_port'}
            defaults = yaml_options(config_path, allowed)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            parser.error(str(exc))
    args = parser.parse_args(defaults + argv)
    args.workspace = workspace
    args.config = config_path if boot.config else None
    if args.output_dir is not None:
        args.output_dir = workspace_path(args.output_dir, workspace)
    explicit = {token.split('=', 1)[0][2:] for token in argv if token.startswith('--')}
    if args.origin_data_path and args.origin_data_path.lower() != 'null':
        args.origin_data_path = workspace_path(args.origin_data_path, workspace)
    else:
        args.origin_data_path = None
    # --output_dir historically requested a fresh batch. Keep that entry point.
    if args.output_dir is not None and 'resume' not in explicit and 'origin_data_path' not in explicit:
        args.resume = False
    frozen = None
    fixed_options = ('seed', 'publish_hz', 'hand_y', 'gesture')
    if args.resume:
        args.data_path = None
        if args.origin_data_path is None:
            parser.error('resume 为 true 时必须指定 origin_data_path，请填写已有采集批次目录')
        if args.output_dir is not None:
            parser.error('--output_dir 新建批次，续采请仅指定 --origin_data_path')
        try:
            frozen = json.loads((args.origin_data_path/'config.json').read_text())
            if frozen['rounds_semantics'] != 'successful_episodes' or frozen['box_position_yaw_unit'] != 'rad':
                raise ValueError('原始批次缺少兼容的成功配额或弧度配置')
            for name in (*fixed_options, *sampling_options):
                if name not in explicit:
                    setattr(args, name, frozen[name])
        except (OSError, TypeError, ValueError, KeyError) as exc:
            parser.error('无法读取续采批次 %s：%s' % (args.origin_data_path, exc))
    elif args.output_dir is None:
        if not args.data_path.strip() or Path(args.data_path).expanduser().is_absolute():
            parser.error('data_path 必须是相对于工作空间的非空路径')
        args.data_path = workspace_path(args.data_path, workspace)
    args.noise_profile = workspace_path(args.noise_profile or 'src/kuavo_sim_scenarios/config/human_teleop_profile.json', workspace)
    if (args.rounds<1 or args.seed<0 or not 50<=args.publish_hz<=150
            or not np.isfinite(args.hand_y) or args.hand_y<=0
            or not np.isfinite(args.startup_timeout) or args.startup_timeout<=0
            or not 1<=args.master_port<=65535):
        parser.error('Invalid rounds/seed/publish_hz/hand_y/startup_timeout/master_port')
    try:
        recording_topics(args.workspace)
        profile = (dict(frozen['effective_profile']) if frozen is not None and 'noise_profile' not in explicit
                   else json.loads(args.noise_profile.read_text()))
        # Older noise profiles stored the third box component in degrees.
        profile_yaw_unit = profile.get('box_position_yaw_unit', 'deg')
        if profile_yaw_unit not in ('rad', 'deg'):
            raise ValueError('box_position_yaw_unit in noise_profile must be rad or deg')
        for name,count in sampling_options.items():
            value=getattr(args,name)
            if value is None:
                if name.startswith('target_position_') and name not in profile:
                    profile[name]=[.01,.01] if name.endswith('_std') else [.03,.03]
                if name not in profile:
                    raise ValueError('Missing %s in noise_profile; use the current underscore/std schema'%name)
                value=profile[name]
                if name in ('box_position_std','box_position_threshold') and profile_yaw_unit == 'deg' and len(value) == 3:
                    value = [value[0], value[1], np.deg2rad(value[2])]
            if name in ('box_position_std','box_position_threshold'):
                value=box_pose_components(value)
            values=np.asarray(value,dtype=float)
            if values.shape!=((count,) if count else ()) or not np.all(np.isfinite(values)) or np.any(values<0):
                raise ValueError('%s must have %s finite non-negative value(s)'%(name,count or 1))
            value=values.tolist() if count else float(values)
            setattr(args,name,value)
            profile[name]=value
        validate_std_threshold(args.grasp_std,args.grasp_threshold,'grasp X/Z')
        validate_std_threshold(args.box_position_std,args.box_position_threshold,'box X/Y/yaw',3)
        validate_std_threshold(args.target_position_std,args.target_position_threshold,'target X/Y')
        if args.pinch_threshold>args.pinch_mean:
            raise ValueError('pinch_threshold must not exceed pinch_mean (inward bias must be non-negative)')
        # Also validate temporal noise controls before launching a simulation.
        HumanNoise(args.seed,1.,profile,args.cumulative_noise_scale)
    except (OSError,ValueError,TypeError,KeyError) as exc:
        parser.error(str(exc))
    profile['box_position_yaw_unit'] = 'rad'
    if frozen is not None:
        conflicts = [name for name in (*fixed_options, *sampling_options) if getattr(args, name) != frozen[name]]
        if profile != frozen.get('effective_profile') or conflicts:
            parser.error('续采参数与原批次不一致（%s），更改采样方案请使用 --resume false' %
                         ', '.join(conflicts or ['noise_profile']))
    args.effective_profile=profile
    if args.host_uid is None: args.host_uid=args.workspace.stat().st_uid
    if args.host_gid is None: args.host_gid=args.workspace.stat().st_gid
    return args


def main():
    batch_start = time.monotonic()
    args = parse_args()
    lock_path = args.workspace/'rosbag/.auto_sort_box.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock, ExitStack() as batch_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            output = args.origin_data_path
        else:
            collection_timestamp = time.strftime('%Y%m%d_%H%M%S')
            output = args.output_dir or args.data_path/'auto_sort_box'/f'auto_sort_box_{collection_timestamp}'
            if output.exists():
                raise FileExistsError('批次目录已存在：%s' % output)
            check_simulation_idle(args.master_port)
            output.mkdir(parents=True, exist_ok=False)

        # A second checkout may point to this same dataset through another mount.
        directory_fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        batch_lock.callback(os.close, directory_fd)
        fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            summaries = resume_history(output, args.seed, lambda: check_simulation_idle(args.master_port))
            if sum(row['success'] for row in summaries) >= args.rounds:
                return 0
            check_simulation_idle(args.master_port)
        else:
            for category in ('success', 'failure'):
                (output/category).mkdir()
            summaries = []
            config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            config.update(box_position_yaw_unit='rad', collection_timestamp=collection_timestamp,
                          rounds_semantics='successful_episodes')
            write_summary(output, summaries)
            write_json(output/'config.json', config)
        return collect_episodes(args, output, summaries, batch_start)


def check_simulation_idle(master_port):
    uri='http://127.0.0.1:%d'%master_port
    try:
        xmlrpc.client.ServerProxy(uri).getPid('/auto_collect_probe')
    except (ConnectionError,OSError): pass
    else: raise RuntimeError('ROS master port already occupied; choose --master_port')
    # SHM transport is per host, even if ROS masters differ. Do not collide
    # with a manually-running controller on a different master.
    active=subprocess.run(['pgrep','-af','[h]umanoid_controller|[n]odelet.*manager|[p]inocchio_velocity_ik_node|[r]ecord_sort_box_bag.py|[r]osbag.*sort_box_bag_recorder'],capture_output=True,text=True)
    if active.stdout.strip(): raise RuntimeError('Stop the existing robot simulation first: '+active.stdout)


def collect_episodes(args, output, summaries, batch_start):
    uri = 'http://127.0.0.1:%d' % args.master_port
    os.environ.update(ROS_MASTER_URI=uri,ROBOT_VERSION='400062',KUAVO_RUNTIME_PARTITION='0',
                      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    master_log=(output/'master.log').open('a')
    master=subprocess.Popen(['roscore','-p',str(args.master_port)],stdout=master_log,stderr=subprocess.STDOUT,start_new_session=True)
    launched=None
    def interrupted(_signum,_frame):
        raise KeyboardInterrupt('Collection interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    try:
        deadline=time.monotonic()+20.
        while True:
            try:
                xmlrpc.client.ServerProxy(uri).getPid('/auto_collect_probe');break
            except (ConnectionError,OSError):
                if master.poll() is not None or time.monotonic()>deadline: raise RuntimeError('ROS master startup failed')
                time.sleep(.1)
        import rospy
        from rosgraph.roslogging import RosStreamHandler
        from std_srvs.srv import Trigger
        rospy.init_node('auto_sort_box_collector',disable_signals=True)
        # Keep planning and motion logs in ROS, with only round outcomes on the console.
        rosout = logging.getLogger('rosout')
        for handler in rosout.handlers[:]:
            if isinstance(handler, RosStreamHandler):
                rosout.removeHandler(handler)
        base_seed=args.seed
        successful_episodes = sum(row['success'] for row in summaries)
        round_index = sum(row['directory'] is not None for row in summaries)
        marker = output/'.pending_attempt.json'
        while successful_episodes<args.rounds:
            args.seed = base_seed + len(summaries)
            directory = output/('round_%04d' % round_index)
            write_json(marker, dict(round=round_index, seed=args.seed))
            directory.mkdir()
            launch_log=(directory/'simulation.log').open('w')
            recorder=service=task=None;result={'success':False,'seed':args.seed}
            try:
                recorder=Recorder(args.workspace,directory)
                service=rospy.Service('/data_collector/start_recording',Trigger,recorder.start)
                source_scene=args.workspace/'src/kuavo_assets/models/biped_s400062/xml/scene_sort_box.xml'
                randomization=sample_episode(args.seed,source_scene,
                    grasp_std=args.grasp_std,grasp_threshold=args.grasp_threshold,
                    box_position_std=args.box_position_std,box_position_threshold=args.box_position_threshold,
                    target_position_std=args.target_position_std,target_position_threshold=args.target_position_threshold)
                write_json(directory/'randomization.json', randomization)
                episode_scene=write_episode_scene(source_scene,directory/'episode_scene.xml',randomization['box_position_world_m'],
                                                  randomization['box_yaw_deg'],randomization['target_position_world_m'])
                launched=subprocess.Popen(['roslaunch','kuavo_sim_scenarios','collect_sort_box.launch',
                                           'scene_file:='+str(episode_scene)],
                                          env=dict(os.environ, ROS_LOG_DIR=str(directory/'ros_logs')),
                                          cwd=str(args.workspace),stdout=launch_log,stderr=subprocess.STDOUT,start_new_session=True)
                task=Task(args,directory)
                result.update(task.run(recorder))
            except (Exception,KeyboardInterrupt) as exc:
                result.update(success=False,error=str(exc),traceback=traceback.format_exc())
                if task is not None:
                    result.update(final_state=task.state,stage=task.stage,peak_box_z=task.peak_box_z)
                if isinstance(exc,PhysicalTaskFailure): result['physical_success']=False
                if isinstance(exc,KeyboardInterrupt): result['interrupted']=True
            finally:
                # Record the last task state before the simulator is stopped, including failed grasps.
                if recorder is not None:
                    end = task.state.get('sim_time') if task is not None and task.state else None
                    recorder.video.request_stop(end)
                    try: recorder.stop()
                    except Exception as exc: result.update(success=False,recorder_error=str(exc))
                    try:
                        result['videos'] = recorder.video.close()
                        if not result['videos']['complete']:
                            raise RuntimeError(result['videos']['error'])
                    except Exception as exc:
                        result.update(success=False, video_error=str(exc))
                        result.setdefault('error', 'Video recording incomplete: ' + str(exc))
                if task is not None:
                    try: task.close()
                    except Exception as exc: result.update(success=False,task_close_error=str(exc))
                if service is not None:
                    try: service.shutdown()
                    except Exception as exc: result.update(success=False,service_shutdown_error=str(exc))
                try: stop_group(launched)
                except Exception as exc: result.update(success=False,shutdown_error=str(exc))
                launched=None;launch_log.close()
            summary = finalize_episode(output, directory, round_index, result)
            summaries.append(summary)
            if summary['directory'] is not None:
                round_index += 1
            # Only count the archived result: recording or shutdown validation
            # can still downgrade an otherwise successful robot motion.
            successful_episodes+=int(summary['success'])
            write_summary(output,summaries)
            marker.unlink()
            permissions(output,args.host_uid,args.host_gid)
            if summary['directory'] is not None:
                hours, remainder = divmod(int(time.monotonic() - batch_start), 3600)
                minutes, seconds = divmod(remainder, 60)
                outcome = '成功' if summary['success'] else '失败'
                print(f'{directory.name} 箱子入盒{outcome}，当前用时{hours:02d}:{minutes:02d}:{seconds:02d}', flush=True)
            elif not result.get('interrupted'):
                print(f'{directory.name} 箱子入盒失败且不满足录包条件，重新采集', flush=True)
            if result.get('interrupted'):break
        return 0 if successful_episodes>=args.rounds else 2
    finally:
        if launched is not None: stop_group(launched)
        stop_group(master);master_log.close()
        permissions(output,args.host_uid,args.host_gid)


if __name__=='__main__':
    sys.exit(main())
