#!/usr/bin/env python3
"""Exercise six launch initialization angles in an isolated simulated ROS graph.

Run from a sourced GPU container, once normally and once with --absolute.
The test starts no VR receiver and sends no body/head commands itself.
"""

import argparse
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import xmlrpc.client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--absolute", action="store_true")
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = os.environ.copy()
    env.pop("ROS_HOSTNAME", None)
    env.update(ROS_MASTER_URI="http://127.0.0.1:%d" % port, ROS_IP="127.0.0.1",
               ROS_LOG_DIR=tempfile.mkdtemp(prefix="kuavo-scene-initial-"))
    os.environ.pop("ROS_HOSTNAME", None)
    os.environ.update(env)
    mode = "absolute" if args.absolute else "mpc"
    log_path = Path("/tmp/kuavo-scene-initial-%s.log" % mode)
    lower = [10.0, -10.0, 0.0, 0.0]
    head = [5.0, 20.0]
    command = ["roslaunch", "--port", str(port), "kuavo_sim_scenarios", "box_carry.launch",
               "use_whole_body_ik_reference:=" + ("true" if args.absolute else "false"),
               "rviz:=false", "use_joystick:=false", "use_vr_control:=false",
               "output_system_info:=false", "initial_knee:=10", "initial_leg:=-10",
               "initial_waist_pitch:=0", "initial_waist_yaw:=0",
               "initial_head_yaw:=5", "initial_head_pitch:=20"]
    log = log_path.open("w")
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    print("Started", mode, "simulation on port", port, "log:", log_path, flush=True)
    try:
        deadline = time.monotonic() + 25
        while True:
            if process.poll() is not None:
                raise RuntimeError("simulation launch exited; see %s" % log_path)
            try:
                xmlrpc.client.ServerProxy(env["ROS_MASTER_URI"]).getPid("/scene_initial_check")
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        import rospy
        import rosnode
        from kuavo_msgs.msg import robotHeadMotionData, sensorsData

        rospy.init_node("scene_initial_check", anonymous=True, disable_signals=True)
        latest = {}

        def on_sensor(msg):
            if len(msg.joint_data.joint_q) >= 20:
                latest["state"] = (time.monotonic(),
                                   [math.degrees(x) for x in msg.joint_data.joint_q])

        def on_head(msg):
            latest["command"] = list(msg.joint_data)

        subscribers = [rospy.Subscriber("/sensors_data_raw", sensorsData, on_sensor, queue_size=1),
                       rospy.Subscriber("/robot_head_motion_data", robotHeadMotionData,
                                        on_head, queue_size=1)]
        deadline = time.monotonic() + 15
        while not rospy.has_param("/simulation_initial_lower_arm_joint_state"):
            if time.monotonic() >= deadline:
                raise RuntimeError("scene initialization parameters were not loaded")
            time.sleep(0.1)
        configured = rospy.get_param("/simulation_initial_lower_arm_joint_state")
        assert len(configured) == 18
        assert all(abs(x - math.radians(y)) < 1e-12 for x, y in zip(configured[:4], lower))
        assert bool(rospy.get_param("/vr_ik/use_velocity_ik_reference")) == args.absolute
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("simulation launch exited; see %s" % log_path)
            snapshot = latest.get("state")
            if (rospy.get_param("/scene_initial_head_pose/completed", False)
                    and snapshot is not None and time.monotonic() - snapshot[0] < 0.5):
                angles = snapshot[1]
                if (all(abs(a - b) < 1.0 for a, b in zip(angles[:4], lower))
                        and all(abs(a - b) < 3.0 for a, b in zip(angles[-2:], head))):
                    break
            time.sleep(0.1)
        else:
            raise RuntimeError("initial pose not reached; latest=%s; see %s" % (latest, log_path))
        assert latest.get("command") == head
        time.sleep(1.5)
        assert "/scene_initial_head_pose" not in rosnode.get_node_names(), "initializer must exit"
        snapshot = latest["state"]
        assert time.monotonic() - snapshot[0] < 0.5
        assert all(abs(a - b) < 1.0 for a, b in zip(snapshot[1][:4], lower))
        assert all(abs(a - b) < 3.0 for a, b in zip(snapshot[1][-2:], head))
        print("PASS:", mode, "lower feedback", [round(x, 2) for x in snapshot[1][:4]],
              "head feedback", [round(x, 2) for x in snapshot[1][-2:]], flush=True)
        print("PASS: automatic initialization completed and exited; pose retained without set_robot.sh",
              flush=True)
    finally:
        if "rospy" in locals():
            rospy.signal_shutdown("scene initialization check complete")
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
