"""Native S400062 recording topics and the order of the post-IK reference."""
import math

TCP = '/mm/teleop_tcp_target'
IK = '/whole_body_velocity_ik/reference/shm_mirror'
JOINTS = '/sensors_data_raw'
IK_NAMES = ['base_x', 'base_y', 'base_yaw', 'knee_joint', 'leg_joint', 'waist_pitch_joint', 'waist_yaw_joint'] + [
    f'zarm_{side}{i}_joint' for side in ('l', 'r') for i in range(1, 8)
]

ARMS = '/kuavo_arm_traj'
LOWER = '/lb_leg_traj'
ACTION_SLICES = {ARMS: slice(7, 21), LOWER: slice(3, 7)}


def editable_ik_reference(ref):
    return (ref.valid and ref.takeover_active and not ref.safety_braking
            and ref.authority_state == ref.AUTHORITY_ACTIVE)


def training_joint_states(ref):
    """Split the recorded 21-DoF IK target into degree-valued LeTools action messages."""
    from sensor_msgs.msg import JointState
    if (ref.dof_layout_version != 1 or list(ref.dof_names) != IK_NAMES or
            len(ref.q) != len(IK_NAMES) or not all(map(math.isfinite, ref.q))):
        raise ValueError('Invalid whole-body IK joint layout or target angles')
    for topic, section in ACTION_SLICES.items():
        msg = JointState()
        msg.header = ref.header
        msg.name = list(ref.dof_names[section])
        msg.position = [math.degrees(rad) for rad in ref.q[section]]
        yield topic, msg
