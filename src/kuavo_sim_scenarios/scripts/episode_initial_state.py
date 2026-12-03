"""Capture and restore the physics-step boundary used by paired sort-box trials."""
import copy
import hashlib
import math
import json
import os
from pathlib import Path
import tempfile


PROTOCOL = 'sort_box_initial_state_v1'
SERVICE = '/auto_collect/initial_state'


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':'))


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _request(operation):
    import rospy
    from std_srvs.srv import Trigger
    name = SERVICE + '/' + operation
    rospy.wait_for_service(name, timeout=8.)
    response = rospy.ServiceProxy(name, Trigger)()
    if not response.success:
        raise RuntimeError(f'Initial-state {operation} failed: {response.message}')
    return json.loads(response.message)


def physics_digest(snapshot):
    # Absolute times belong to the current ROS/physics session. The state vector
    # and controller/filter phases use the same frame relative to this boundary.
    identity = {key: snapshot[key] for key in
                ('schema_version', 'mujoco_version', 'model_sha256', 'timestep',
                 'state_spec', 'state', 'actuator_state')}
    return _digest(_json(identity).encode())


def read_initial_state(path, scene_path):
    record = json.loads(Path(path).read_text())
    if record.get('protocol') != PROTOCOL:
        raise ValueError(f'Unknown initial-state format: {path}')
    if _digest(Path(scene_path).read_bytes()) != record['scene_sha256']:
        raise ValueError(f'Scene does not match initial state: {scene_path}')
    if physics_digest(record['physics']) != record['physics_sha256']:
        raise ValueError(f'Invalid initial-state checksum: {path}')
    if (record['boundary_sim_s'] != record['physics']['sim_time'] or
            record['boundary_ros_s'] != record['physics']['stamp']):
        raise ValueError(f'Inconsistent initial-state clock: {path}')
    return record



def reset_policy_initial_state(pose):
    """Install the evaluation pose in the current scene and leave physics frozen."""
    import rospy
    rospy.set_param(SERVICE + '/canonical_pose', _json(pose))
    physics = _request('reset')
    try:
        return physics['sim_time'], physics_digest(physics)
    except BaseException:
        release_initial_state()
        raise


def release_initial_state():
    return _request('release')


def _save_record(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(_json(record) + '\n')
            stream.flush()
            os.chmod(temporary, 0o664)
            os.link(temporary, path)  # Never replace a reference used by another trial.
        finally:
            temporary.unlink(missing_ok=True)


def capture_initial_state(path, scene_path, *, release=True):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    scene_hash = _digest(Path(scene_path).read_bytes())
    snapshot = _request('capture')
    try:
        record = dict(protocol=PROTOCOL, scene_sha256=scene_hash,
                      physics_sha256=physics_digest(snapshot), physics=snapshot,
                      boundary_sim_s=snapshot['sim_time'], boundary_ros_s=snapshot['stamp'])
        _save_record(path, record)
    except BaseException:
        release_initial_state()
        raise
    if release:
        release_initial_state()
    return record


def restore_initial_state(path, scene_path, *, release=True):
    import rospy
    record = read_initial_state(path, scene_path)
    rospy.set_param(SERVICE + '/snapshot', _json(record['physics']))
    applied = _request('restore')
    try:
        comparable = copy.deepcopy(applied)
        original_filters = record['physics']['actuator_state']['sg100']
        for actual, original in zip(comparable['actuator_state']['sg100'], original_filters):
            if not math.isclose(actual['age_s'], original['age_s'], abs_tol=1e-10, rel_tol=0.):
                raise RuntimeError('Restored SG100 filter phase differs from reference')
            actual['age_s'] = original['age_s']
        if physics_digest(comparable) != record['physics_sha256']:
            raise RuntimeError('Restored MuJoCo/actuator state differs from the paired reference')
        result = dict(record, physics=comparable, boundary_sim_s=applied['sim_time'], boundary_ros_s=applied['stamp'])
    except BaseException:
        release_initial_state()
        raise
    if release:
        release_initial_state()
    return result
