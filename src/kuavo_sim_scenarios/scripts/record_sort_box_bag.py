"""Record one collection episode, including two training actions per native IK sample."""
from pathlib import Path
import sys
import threading

import rosbag
import rospy
from motion_capture_ik.msg import WholeBodyIkReference

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from bimanual_grasp_data_repair.src.repair.topics import ACTION_SLICES, IK, training_joint_states


def record(path, topics):
    active = path.with_suffix('.bag.active')
    if active.exists() or path.exists():
        raise FileExistsError(path)
    rospy.init_node('sort_box_bag_recorder')
    lock = threading.Lock()
    closed = False
    error = None
    with rosbag.Bag(str(active), 'w') as bag:
        def receive(message, topic):
            nonlocal error
            stamp = rospy.Time.now()
            with lock:
                if closed or error is not None:
                    return
                try:
                    # AnyMsg forwards the original serialized bytes, including camera images.
                    bag.write(topic, message, stamp, connection_header=message._connection_header)
                    if topic == IK:
                        ref = WholeBodyIkReference().deserialize(message._buff)
                        for name, joint_state in training_joint_states(ref):
                            bag.write(name, joint_state, stamp)
                except Exception as exc:
                    error = exc
            if error is not None:
                rospy.signal_shutdown(str(error))

        subscribers = []
        try:
            for topic in topics:
                if topic not in ACTION_SLICES:
                    subscribers.append(rospy.Subscriber(topic, rospy.AnyMsg, receive, callback_args=topic,
                                                        tcp_nodelay=True, buff_size=4 * 1024 * 1024))
            rospy.spin()
        finally:
            with lock:
                closed = True
            for sub in subscribers:
                sub.unregister()
        if error is not None:
            raise error
    active.rename(path)


if __name__ == '__main__':
    _, output, *topics = rospy.myargv()
    record(Path(output), topics)
