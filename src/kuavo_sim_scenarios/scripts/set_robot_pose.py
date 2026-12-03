#!/usr/bin/env python3
"""普通 MPC 模式下设置四关节和头部角度：rosrun kuavo_sim_scenarios set_robot_pose.py。"""

import argparse
import math
import sys
import time
import xml.etree.ElementTree as ET

import rosgraph
import rospy
from kuavo_msgs.msg import robotHeadMotionData, sensorsData
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool


JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4"]
MODEL_JOINT_NAMES = ["knee_joint", "leg_joint", "waist_pitch_joint", "waist_yaw_joint"]
PUBLISH_PERIOD = 1.0 / 50.0
MAX_VELOCITY = 12.0  # deg/s，与 leg_joint_tui.py 一致
MAX_ACCELERATION = 15.0  # deg/s²，与 leg_joint_tui.py 一致


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joints", type=float, nargs=4, default=[8, -8, 0, 0],
                        metavar=("KNEE", "LEG", "WAIST_PITCH", "WAIST_YAW"),
                        help="四关节目标角度，单位度（默认 8 -8 0 0）")
    parser.add_argument("--head", type=float, nargs=2, default=[0, -20],
                        metavar=("YAW", "PITCH"), help="头部角度，单位度（默认 0 -20）")
    parser.add_argument("--duration", type=float, default=4.0,
                        help="下肢最短运动时间，秒；大行程自动延长以遵守限速（默认 4）")
    parser.add_argument("--timeout", type=float, default=15.0,
                        help="连接及各阶段反馈到位的等待时间，秒（默认 15）")
    args = parser.parse_args(rospy.myargv(argv=sys.argv)[1:])
    if not all(math.isfinite(v) for v in args.joints + args.head):
        parser.error("关节角度必须是有限数值")
    if not all(math.isfinite(v) and v > 0 for v in [args.duration, args.timeout]):
        parser.error("duration 和 timeout 必须是正的有限数值")
    for name, angle, limit in zip(["head_yaw", "head_pitch"], args.head, [30, 25]):
        if not -limit <= angle <= limit:
            parser.error("%s 应在 [%s, %s] 度内" % (name, -limit, limit))
    return args


def validate_joint_limits(target):
    description = rospy.get_param("/robot_description", "")
    if not description:
        raise RuntimeError("未找到 /robot_description，请先启动轮臂仿真")
    robot = ET.fromstring(description)
    for name, angle in zip(MODEL_JOINT_NAMES, target):
        limit = robot.find("joint[@name='%s']/limit" % name)
        if limit is None:
            raise RuntimeError("机器人模型中缺少 %s 的限位，无法校验四关节目标" % name)
        lower = math.degrees(float(limit.attrib["lower"]))
        upper = math.degrees(float(limit.attrib["upper"]))
        if not lower - 1e-6 <= angle <= upper + 1e-6:
            raise ValueError("%s=%.2f° 超出当前模型 [%.2f°, %.2f°]" %
                             (name, angle, lower, upper))


def plan_duration(start, target, minimum):
    duration = minimum
    for initial, final in zip(start, target):
        distance = abs(final - initial)
        duration = max(duration, (15.0 / 8.0) * distance / MAX_VELOCITY,
                       math.sqrt((10.0 * math.sqrt(3.0) / 3.0) * distance / MAX_ACCELERATION))
    return duration


class InitialPose:
    def __init__(self, args):
        self.args = args
        self.latest = None
        self.lock_service = None
        self.restore_lock_needed = False
        self.absolute_pipeline = bool(rospy.get_param("/vr_ik/use_velocity_ik_reference", False))
        self.body_pub = rospy.Publisher("/lb_leg_traj", JointState, queue_size=1, latch=True)
        self.head_pub = rospy.Publisher("/robot_head_motion_data", robotHeadMotionData,
                                        queue_size=1, latch=True)
        self.sub = rospy.Subscriber("/sensors_data_raw", sensorsData, self.sensor_callback,
                                    queue_size=1, tcp_nodelay=True)
    def check_initialization_available(self):
        if self.absolute_pipeline:
            raise RuntimeError("当前使用源库的整身绝对式控制接口，set_robot_pose.py 的 /lb_leg_traj 不用于此模式。"
                               "请在场景启动时设置 initial_knee/initial_leg/initial_waist_pitch/initial_waist_yaw，"
                               "或使用源库的 X+A 准备动作。")

    def sensor_callback(self, msg):
        q = msg.joint_data.joint_q
        if len(q) < 20:
            return
        angles = [math.degrees(v) for v in list(q[:4]) + list(q[-2:])]
        if all(math.isfinite(v) for v in angles):
            self.latest = (angles, time.monotonic())

    def state(self):
        snapshot = self.latest
        if snapshot is None or time.monotonic() - snapshot[1] > 0.5:
            return None
        return snapshot[0]

    def publish_body(self, angles):
        self.check_initialization_available()
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = JOINT_NAMES
        msg.position = list(angles)  # /lb_leg_traj 接收度，不是弧度
        msg.velocity = [0.0] * 4
        self.body_pub.publish(msg)

    def wait_for_connection(self):
        deadline = time.monotonic() + self.args.timeout
        while not rospy.is_shutdown():
            self.check_initialization_available()
            if (self.body_pub.get_num_connections()
                    and self.head_pub.get_num_connections() and self.state()):
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("等待控制器连接或 /sensors_data_raw 超时，请先启动仿真")
            time.sleep(PUBLISH_PERIOD)
        raise rospy.ROSInterruptException("ROS 已停止")

    def unlock_if_available(self):
        try:
            rospy.wait_for_service("/quest3/set_lock_knee_leg", timeout=0.5)
        except rospy.ROSException:
            rospy.loginfo("未启动 knee/leg 锁服务，直接使用关节接口")
            return
        self.lock_service = rospy.ServiceProxy("/quest3/set_lock_knee_leg", SetBool)
        result = self.lock_service(False)
        if not result.success:
            raise RuntimeError("解锁 knee/leg 失败：" + result.message)
        self.restore_lock_needed = True

    def restore_lock(self):
        if self.restore_lock_needed:
            result = self.lock_service(True)
            if not result.success:
                raise RuntimeError("重新锁定 knee/leg 失败：" + result.message)
            self.restore_lock_needed = False

    def wait_for_target(self, include_head=False):
        target = self.args.joints + (self.args.head if include_head else [])
        tolerances = [1.0] * 4 + ([2.0] * 2 if include_head else [])
        deadline = time.monotonic() + self.args.timeout
        reached_since = None
        while not rospy.is_shutdown():
            self.publish_body(self.args.joints)
            measured = self.state()
            reached = measured is not None and all(
                abs(a - b) <= tolerance
                for a, b, tolerance in zip(measured, target, tolerances)
            )
            now = time.monotonic()
            if reached:
                if reached_since is None:
                    reached_since = now
                if now - reached_since >= 0.25:
                    return measured
            else:
                reached_since = None
            if now >= deadline:
                raise RuntimeError("等待%s到位超时，当前角度=%s；请检查是否有 VR 或其他程序覆盖指令" %
                                   ("下肢和头部" if include_head else "下肢", measured))
            time.sleep(PUBLISH_PERIOD)
        raise rospy.ROSInterruptException("ROS 已停止")

    def run(self):
        self.wait_for_connection()
        self.unlock_if_available()
        start = self.state()
        if start is None:
            raise RuntimeError("下肢反馈已过期，请检查仿真是否暂停")
        duration = plan_duration(start[:4], self.args.joints, self.args.duration)
        rospy.loginfo("下肢当前角度 %s → 目标 %s，预计 %.2f 秒", start[:4], self.args.joints, duration)
        beginning = time.monotonic()
        while not rospy.is_shutdown():
            tau = min(1.0, (time.monotonic() - beginning) / duration)
            scale = tau ** 3 * (10.0 + tau * (-15.0 + 6.0 * tau))
            self.publish_body([a + scale * (b - a) for a, b in zip(start[:4], self.args.joints)])
            if tau >= 1.0:
                break
            if self.state() is None:
                raise RuntimeError("运动过程中传感器反馈中断，请检查仿真状态")
            time.sleep(PUBLISH_PERIOD)
        measured = self.wait_for_target()
        self.restore_lock()
        print("set body ok! 当前四关节角度：" + str([round(v, 2) for v in measured[:4]]), flush=True)
        msg = robotHeadMotionData()
        msg.joint_data = self.args.head
        self.check_initialization_available()
        self.head_pub.publish(msg)
        measured = self.wait_for_target(include_head=True)
        print("set head ok! 当前 yaw/pitch：" + str([round(v, 2) for v in measured[-2:]]), flush=True)


def main():
    args = parse_args()
    if not rosgraph.is_master_online():
        print("未连接到 ROS Master，请先启动轮臂仿真。", file=sys.stderr)
        return 1
    rospy.init_node("set_robot_initial_pose", anonymous=True)
    pose = None
    try:
        validate_joint_limits(args.joints)
        pose = InitialPose(args)
        pose.run()
        return 0
    except (ValueError, RuntimeError, ET.ParseError, rospy.ROSException, rospy.ServiceException) as exc:
        rospy.logerr("初始姿态设置失败：%s", exc)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if pose is not None:
            try:
                pose.restore_lock()
            except (RuntimeError, rospy.ROSException, rospy.ServiceException) as exc:
                rospy.logerr("恢复 knee/leg 锁服务失败：%s", exc)


if __name__ == "__main__":
    sys.exit(main())
