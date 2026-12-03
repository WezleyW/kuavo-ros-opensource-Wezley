#!/usr/bin/env python3
"""Set the simulated head through the original ROS interface after startup."""

import math
import time

import rospy
from geometry_msgs.msg import PoseStamped
from kuavo_msgs.msg import robotHeadMotionData, sensorsData
from std_msgs.msg import Bool


class HeadInitializer:
    def __init__(self):
        self.target = [float(rospy.get_param("~yaw_deg", 0.0)),
                       float(rospy.get_param("~pitch_deg", 0.0))]
        for value, limit, name in zip(self.target, [30.0, 25.0], ["yaw", "pitch"]):
            if not math.isfinite(value) or abs(value) > limit:
                raise ValueError("initial_head_%s 必须在 [%g, %g] 度内" % (name, -limit, limit))
        self.timeout = float(rospy.get_param("~timeout", 120.0))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout 必须为正的有限秒数")
        self.sample = None
        self.enabled = False
        self.last_update = None
        self.publisher = rospy.Publisher("/robot_head_motion_data", robotHeadMotionData,
                                         queue_size=1, tcp_nodelay=True)
        self.subscribers = [
            rospy.Subscriber("/sensors_data_raw", sensorsData, self.on_sensor,
                             queue_size=1, tcp_nodelay=True),
            rospy.Subscriber("/enable_control_state", Bool, self.on_enable, queue_size=1),
            # This FK is published only from the original controller's update(),
            # after preUpdate() has initialized the head from measured joints.
            rospy.Subscriber("/sensors_data_raw/ee_fk/zarm_l7_end_effector", PoseStamped,
                             self.on_update, queue_size=1, tcp_nodelay=True),
        ]

    def on_sensor(self, msg):
        q, v = msg.joint_data.joint_q, msg.joint_data.joint_v
        if len(q) < 20 or len(v) != len(q):
            return
        position = [math.degrees(x) for x in q[-2:]]
        velocity = [math.degrees(x) for x in v[-2:]]
        if all(math.isfinite(x) for x in position + velocity):
            self.sample = (time.monotonic(), position, velocity)

    def on_enable(self, msg):
        self.enabled = msg.data

    def on_update(self, _msg):
        self.last_update = time.monotonic()

    def run(self):
        deadline = time.monotonic() + self.timeout
        command_started = reached_since = None
        command = robotHeadMotionData(joint_data=self.target)
        rospy.loginfo("等待仿真运控就绪，初始化头部 yaw/pitch=%s 度", self.target)
        while not rospy.is_shutdown():
            now = time.monotonic()
            sample = self.sample
            ready = (self.enabled and sample is not None and now - sample[0] < 0.5
                     and self.last_update is not None and now - self.last_update < 0.5
                     and self.publisher.get_num_connections() > 0)
            if ready:
                if command_started is None:
                    command_started = now
                self.publisher.publish(command)
                reached = (all(abs(a - b) <= 3.0 for a, b in zip(sample[1], self.target))
                           and all(abs(x) <= 5.0 for x in sample[2]))
                reached_since = (reached_since if reached_since is not None else now) if reached else None
                if (reached_since is not None and now - reached_since >= 0.5
                        and now - command_started >= 1.0):
                    rospy.set_param("~measured_deg", sample[1])
                    rospy.set_param("~completed", True)
                    rospy.loginfo("头部初始化完成：目标=%s，反馈=%s 度", self.target,
                                  [round(x, 2) for x in sample[1]])
                    return
            else:
                command_started = reached_since = None
            if now >= deadline:
                raise RuntimeError("头部初始化超时：运控就绪=%s，目标=%s，反馈=%s" %
                                   (ready, self.target, sample[1] if sample else None))
            # Use wall time so a paused simulator cannot block the timeout.
            time.sleep(0.05)


def main():
    rospy.init_node("scene_initial_head_pose")
    rospy.set_param("~completed", False)
    try:
        HeadInitializer().run()
    except rospy.ROSInterruptException:
        return 0
    except (ValueError, RuntimeError, rospy.ROSException) as error:
        rospy.logerr("头部初始化失败：%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
