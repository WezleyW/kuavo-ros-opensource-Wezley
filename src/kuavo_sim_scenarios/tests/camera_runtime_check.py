#!/usr/bin/env python3
"""Validate real MuJoCo RGB, head motion and grip recording on an isolated Master.

Run in the sourced GPU container. --mpc checks the ordinary controller instead.
Only this test's temporary graph receives synthetic joystick/head commands.
"""
import argparse
from collections import defaultdict, deque
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import threading
import time
import xmlrpc.client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpc", action="store_true")
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    output = Path(tempfile.mkdtemp(prefix="kuavo-rgb-camera-check-"))
    env = os.environ.copy()
    env.pop("ROS_HOSTNAME", None)
    env.update(ROS_MASTER_URI="http://127.0.0.1:%d" % port, ROS_IP="127.0.0.1",
               ROS_LOG_DIR=str(output / "roslogs"), KUAVO_RUNTIME_PARTITION="0",
               ROBOT_VERSION="400062")
    os.environ.pop("ROS_HOSTNAME", None)
    os.environ.update(env)
    log = (output / "simulation.log").open("w")
    command = ["roslaunch", "--port", str(port), "kuavo_sim_scenarios", "box_carry.launch",
               "use_whole_body_ik_reference:=" + str(not args.mpc).lower(),
               "reference_transport:=ros", "enable_cameras:=true", "rviz:=false",
               "use_joystick:=false", "use_vr_control:=false", "output_system_info:=false",
               "initial_knee:=10", "initial_leg:=-10", "initial_head_pitch:=20",
               "bag_output_dir:=" + str(output / "bags")]
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    recorder = None
    print("Test directory:", output, "mode:", "mpc" if args.mpc else "absolute", flush=True)
    try:
        deadline = time.monotonic() + 30
        while True:
            if process.poll() is not None:
                raise RuntimeError("simulation launch exited; inspect " + str(output))
            try:
                xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getPid("/camera_test")
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.1)
        import cv2
        import numpy as np
        import rosbag
        import rospy
        from kuavo_msgs.msg import JoySticks, robotHeadMotionData, sensorsData
        from sensor_msgs.msg import CompressedImage, Image
        from std_msgs.msg import String

        rospy.init_node("camera_runtime_check", anonymous=True, disable_signals=True)
        lock = threading.Lock()
        latest, status = {}, {}
        arrivals = defaultdict(lambda: deque(maxlen=6000))
        stamps = defaultdict(set)
        topics = ["/cam_%s/color/image_raw/compressed" % side for side in ("h", "l", "r")]

        def receive(topic, msg):
            with lock:
                latest[topic] = msg
                arrivals[topic].append(time.monotonic())
                if hasattr(msg, "header"):
                    stamps[topic].add(msg.header.stamp.to_nsec())

        subscriptions = [rospy.Subscriber(topic, CompressedImage,
                         lambda msg, topic=topic: receive(topic, msg), queue_size=1)
                         for topic in topics]
        subscriptions += [rospy.Subscriber(topic.rsplit("/", 1)[0], Image,
                          lambda msg, topic=topic: receive(topic + ":raw", msg), queue_size=1)
                          for topic in topics]
        subscriptions += [rospy.Subscriber("/sensors_data_raw", sensorsData,
                          lambda msg: receive("state", msg), queue_size=1)]
        subscriptions += [rospy.Subscriber("/vr_rosbag_recorder/status", String,
                          lambda msg: status.update(json.loads(msg.data)), queue_size=10)]
        joy = rospy.Publisher("/quest_joystick_data", JoySticks, queue_size=1)
        head = rospy.Publisher("/robot_head_motion_data", robotHeadMotionData, queue_size=1)

        def drive(seconds, grip=0., yaw=None):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                if process.poll() is not None:
                    raise RuntimeError("simulation exited; inspect " + str(output))
                if not args.mpc:
                    joy.publish(JoySticks(left_grip=grip, right_grip=grip))
                if yaw is not None:
                    head.publish(robotHeadMotionData(joint_data=[yaw, 20.]))
                time.sleep(.02)

        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            with lock:
                images_ready = all(t in latest and t + ":raw" in latest for t in topics)
            if images_ready and rospy.get_param("/scene_initial_head_pose/completed", False):
                break
            drive(.1)
        else:
            raise RuntimeError("RGB/head initialization not ready; inspect " + str(output))
        drive(2.)
        for index, topic in enumerate(topics):
            with lock:
                msg, raw = latest[topic], latest[topic + ":raw"]
            image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            assert image is not None and image.shape == (480, 640, 3), topic
            assert image.std() > 3., (topic, "blank image")
            assert (raw.width, raw.height, raw.encoding) == (640, 480, "rgb8"), topic
            assert msg.header.frame_id == "cam_%s_color_optical_frame" % ("h", "l", "r")[index]
            (output / ("cam_%s.jpg" % ("h", "l", "r")[index])).write_bytes(bytes(msg.data))
        # Do not saturate this Python observer with ~83 MB/s of raw RGB while
        # judging high-rate joint feedback. Native rosbag below is authoritative.
        for subscription in subscriptions[3:6]:
            subscription.unregister()
        print("PASS: three valid 640x480 RGB/JPEG streams, optical frame IDs, nonblank pixels", flush=True)

        if args.mpc:
            bag_path = output / "camera-recording.bag"
            recorder = subprocess.Popen(["rosbag", "record", "-O", str(bag_path)] + topics +
                                        ["/sensors_data_raw"], env=env,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                        start_new_session=True)
            drive(1.)
        else:
            assert status.get("state") == "paused", status
            drive(.2)
            drive(.12, grip=1.)
            drive(1.)
            assert status.get("state") == "recording", status
            bag_path = Path(status["current_file"])
        start = time.monotonic()
        drive(4.)
        now = time.monotonic()
        rates = {}
        with lock:
            for topic in topics + ["state"]:
                count = sum(start <= t <= now for t in arrivals[topic])
                rates[topic] = count / (now - start)
                assert now - arrivals[topic][-1] < .5, (topic, "stale stream")
            common = set.intersection(*(stamps[topic] for topic in topics))
        assert all(rates[t] >= 15. for t in topics), rates
        assert len(common) >= 10, "camera streams must share frame timestamps"
        print("PASS: recording rates Hz:", json.dumps(rates), "common frames:", len(common), flush=True)
        if args.mpc:
            recorder.send_signal(signal.SIGINT)
            recorder.wait(timeout=20)
        else:
            drive(.12, grip=1.)
            drive(1.)
            deadline = time.monotonic() + 20
            while status.get("state") != "paused" and time.monotonic() < deadline:
                drive(.1)
            assert status.get("state") == "paused", status
        assert bag_path.is_file() and not Path(str(bag_path) + ".active").exists(), bag_path
        with rosbag.Bag(str(bag_path)) as bag:
            info = bag.get_type_and_topic_info().topics
            assert all(info[t].message_count >= 10 for t in topics), info
            assert info["/sensors_data_raw"].message_count > 0
            feedback_stamps = [m.header.stamp.to_sec() for _, m, _ in
                               bag.read_messages(topics=["/sensors_data_raw"])]
            bag_feedback_hz = (len(feedback_stamps) - 1) / (feedback_stamps[-1] - feedback_stamps[0])
            assert bag_feedback_hz >= 300., bag_feedback_hz
        print("PASS: real indexed bag contains all three image streams and joint feedback:", bag_path, flush=True)
        print("PASS: recorded joint feedback rate Hz:", bag_feedback_hz, flush=True)

        with lock:
            before = cv2.imdecode(np.frombuffer(latest[topics[0]].data, np.uint8), cv2.IMREAD_COLOR)
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            drive(.1, yaw=15.)
            with lock:
                angle = math.degrees(latest["state"].joint_data.joint_q[-2])
            if abs(angle - 15.) < 3.:
                break
        else:
            raise RuntimeError("isolated test head yaw did not move")
        drive(.5, yaw=15.)
        with lock:
            after_msg = latest[topics[0]]
        after = cv2.imdecode(np.frombuffer(after_msg.data, np.uint8), cv2.IMREAD_COLOR)
        difference = float(np.abs(after.astype(float) - before.astype(float)).mean())
        assert difference > 1., difference
        (output / "cam_h_after_yaw.jpg").write_bytes(bytes(after_msg.data))
        print("PASS: head camera follows measured head motion; mean pixel change:", difference, flush=True)
        result = {"mode": "mpc" if args.mpc else "absolute", "rates_hz": rates,
                  "bag_joint_feedback_hz": bag_feedback_hz,
                  "common_camera_stamps": len(common), "head_pixel_change": difference,
                  "bag": str(bag_path), "directory": str(output)}
        (output / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        if recorder is not None and recorder.poll() is None:
            recorder.send_signal(signal.SIGINT)
            recorder.wait(timeout=20)
        if "rospy" in locals():
            rospy.signal_shutdown("camera runtime validation complete")
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=10)
        log.close()
        print("Simulation cleanup:", process.returncode, flush=True)


if __name__ == "__main__":
    main()
