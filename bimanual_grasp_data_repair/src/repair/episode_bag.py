"""Write and audit native bags with one measured contact reference per episode."""
import json
from pathlib import Path
import tempfile

import numpy as np
import rosbag
from scipy.spatial.transform import Rotation

from .episode_commands import propose_episode, trajectory_fit_candidates
from .endpoint_fixed_grasp import landing_windows
from .topics import IK, IK_NAMES, JOINTS, TCP
from .geometry import JOINTS as MODEL_JOINTS
from .joint_ik import TORSO, arm_fk
from .joint_bag import verify_episode, write_episode
from .paths import REPAIR_METHODS, DEFAULT_PROFILE, GRASP_PROFILES, RESEARCH, collection_timestamp, host_path, input_digest
from .observed_commands import interpolate, quest_alignment, torso_poses
from .observed_stages import TRANSPORT_STAGES, annotated_stages, collector_stages
from .observed_vision import camera_coverage, load_visual_intervals
from .repair_joint_actions import repair_joint_labels


def native_inputs(path, shoulders):
    """Align recorded ROS clocks, FK observations and bilateral 6D action targets."""
    stamps = {topic: [] for topic in (TCP, IK, JOINTS)}
    measured, commands, positions, quats, active, epochs = [], [], [], [], [], []
    with rosbag.Bag(str(path)) as bag:
        origin = min(index.time.to_nsec() for entries in bag._connection_indexes.values() for index in entries[:1])
        for topic, msg, _ in bag.read_messages(list(stamps)):
            stamps[topic].append(msg.header.stamp.to_nsec())
            if topic == JOINTS:
                measured.append(msg.joint_data.joint_q[:18])
            elif topic == IK:
                if msg.dof_layout_version != 1 or list(msg.dof_names) != IK_NAMES:
                    raise ValueError('Unrecognized native joint order')
                q = msg.q[7:21]
                commands.append(q if msg.valid and msg.takeover_active and not msg.safety_braking else [np.nan]*14)
            else:
                poses = [msg.left_tcp_pose, msg.right_tcp_pose]
                positions.append([[p.position.x, p.position.y, p.position.z] for p in poses])
                quats.append([[p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w] for p in poses])
                active.append(msg.control_valid and msg.left_valid and msg.right_valid and
                              msg.control_state == 2 and not msg.arm_hold and msg.header.frame_id == 'ik_session_base' and
                              (msg.left_controlled_frame, msg.right_controlled_frame) == ('left_teleop_tcp','right_teleop_tcp'))
                epochs.append((msg.session_id, msg.generation))
    t = {k: (np.asarray(v, dtype=np.int64)-origin)*1e-9 for k,v in stamps.items()}
    if any(len(v) < 2 for v in t.values()):
        raise ValueError('Missing a measured-joints, post-IK or TCP stream')
    active = np.asarray(active, dtype=bool)
    changes = np.flatnonzero(np.any(np.diff(np.asarray(epochs),axis=0) != 0,axis=1))
    active[changes] = active[changes+1] = False
    return origin, t, np.asarray(positions)+quest_alignment(shoulders), np.asarray(quats), measured, commands, active


def write_overlay(source, output, dp, dr):
    with rosbag.Bag(str(source)) as old, rosbag.Bag(str(output),'w') as new:
        for i, (_, raw, stamp, header) in enumerate(old.read_messages([TCP], raw=True, return_connection_header=True)):
            if not (dp[i].any() or dr[i].any()):
                new.write(TCP, raw, stamp, raw=True, connection_header=header)
                continue
            msg = raw[4]().deserialize(raw[1])
            for j, pose in enumerate((msg.left_tcp_pose, msg.right_tcp_pose)):
                pose.position.x += dp[i,j,0]
                pose.position.y += dp[i,j,1]
                pose.position.z += dp[i,j,2]
                if dr[i,j].any():
                    rot = pose.orientation
                    original = [rot.x, rot.y, rot.z, rot.w]
                    adjusted = (Rotation.from_rotvec(dr[i,j])*Rotation.from_quat(original)).as_quat()
                    rot.x, rot.y, rot.z, rot.w = adjusted if adjusted @ original >= 0 else -adjusted
            new.write(TCP, msg, stamp, connection_header=header)


def fit_actions(source, overlay, dp, dr, *, track_measured_path=False, source_tcp=None,
                full_only=False, landing=(), contact_ik=False):
    """Choose a feasible, audited pair of Cartesian and native joint edits."""
    attempts = []
    if dp.any() or dr.any():
        for gain, shared_gain, try_dp, try_dr in trajectory_fit_candidates(dp, dr, uniform=source_tcp is not None, full_only=full_only):
            if not (try_dp.any() or try_dr.any()):
                continue
            attempt = dict(gain=gain)
            if shared_gain is not None:
                attempt['shared_gain'] = shared_gain
            write_overlay(source, overlay, try_dp, try_dr)
            try:
                arrays, scores = repair_joint_labels(source, overlay, track_measured_path=track_measured_path,
                                                     source_tcp=source_tcp, landing_windows=landing, contact_ik=contact_ik)
            except (ValueError, np.linalg.LinAlgError) as exc:
                attempts.append(dict(attempt, status='rejected', reason=str(exc)))
                continue
            attempts.append(dict(attempt, status='accepted'))
            return overlay, arrays, scores, attempts, (try_dp, try_dr)
    return None, None, None, attempts, (np.zeros_like(dp), np.zeros_like(dr))


def saved_actions(path, times, origin_ns, shoulder_offset):
    """Read the actual written action labels on their source clocks."""
    q, p, quat = [], [], []
    clocks = {IK: [], TCP: []}
    with rosbag.Bag(str(path)) as stream:
        for topic, m, _ in stream.read_messages([TCP, IK]):
            clocks[topic].append(m.header.stamp.to_nsec())
            if topic == IK:
                q.append(m.q[3:21])
            else:
                poses = (m.left_tcp_pose, m.right_tcp_pose)
                p.append([[s.position.x, s.position.y, s.position.z] for s in poses])
                quat.append([[s.orientation.x, s.orientation.y, s.orientation.z, s.orientation.w] for s in poses])
    for topic, ns in clocks.items():
        if not np.array_equal(ns, origin_ns + np.rint(times[topic] * 1e9).astype(np.int64)):
            raise ValueError(f'Output header clock differs from input on {topic}')
    return np.asarray(p) + shoulder_offset, np.asarray(quat), np.asarray(q)[:, 4:], np.asarray(q)[:, :4]


def command_residual(position, quaternion, target, mask):
    """RMS of right-in-left command errors against the same calibrated 6D target."""
    left, right = (Rotation.from_quat(quaternion[mask, i]) for i in (0, 1))
    offset = left.inv().apply(position[mask, 1] - position[mask, 0]) - target[:3, 3]
    angle = (Rotation.from_matrix(target[:3, :3]).inv() * left.inv() * right).magnitude()
    return dict(position_rms_mm=float(1000 * np.sqrt(np.mean(np.sum(offset * offset, axis=1)))),
                orientation_rms_deg=float(np.degrees(np.sqrt(np.mean(angle * angle)))))


def landing_drift(lower_q, positions, rotations):
    """Compare both wrists with their last sample in the observable reference frame."""
    xyz, wrists = positions, rotations
    if lower_q is not None:
        torso = torso_poses(lower_q)
        base_r = torso[:,None,:3,:3]
        xyz = (base_r @ positions[...,None])[...,0] + torso[:,None,:3,3]
        wrists = base_r @ rotations
    rotation_error = Rotation.from_matrix((wrists @ wrists[-1].transpose(0,2,1)).reshape(-1,3,3))
    displacement = xyz[:,:,:2] - xyz[-1,:,:2]
    return dict(frame='base_link' if lower_q is not None else TORSO, frames=len(xyz),
                midpoint_xy_peak_mm=float(1000*np.linalg.norm(displacement.mean(axis=1),axis=1).max()),
                wrist_xy_peak_mm=(1000*np.linalg.norm(displacement,axis=2).max(axis=0)).tolist(),
                wrist_rotation_peak_deg=np.degrees(rotation_error.magnitude().reshape(-1,2).max(axis=0)).tolist(),
                midpoint_descent_m=float((xyz[0,:,2]-xyz[-1,:,2]).mean()))


def audit_landing(times, feedback, positions, quaternions, q_arm, q_lower, segments, *, strict=True):
    results = []
    for span in segments:
        lock = span.get('landing_lock_s')
        if lock is None:
            continue
        end = span['end_s']
        mask = (times[TCP] >= lock) & (times[TCP] <= end)
        measured = None
        if np.shape(feedback)[1] == 18:
            measured, valid = interpolate(times[JOINTS], np.asarray(feedback)[:,:4], times[TCP][mask])
            if not valid.all():
                raise ValueError('Missing measured torso during vertical descent read-back')
        rotation = Rotation.from_quat(quaternions[mask].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
        tcp = landing_drift(measured, positions[mask], rotation)
        if strict and (max(tcp['wrist_xy_peak_mm']) > 1e-7 or max(tcp['wrist_rotation_peak_deg']) > 1e-7):
            raise ValueError('Written landing targets moved horizontally or rotated before release')
        native = (times[IK] >= lock) & (times[IK] <= end)
        if not native.any():
            raise ValueError('No native IK action during vertical descent read-back')
        wrists = arm_fk(q_arm[native])
        fk = landing_drift(q_lower[native], wrists[:,:,:3,3], wrists[:,:,:3,:3])
        results.append(dict(start_s=lock, end_s=end, tcp=tcp, post_ik_fk=fk))
    return results


def audit_actions(t, stages, before, after, audit, available, *, accepted_deltas=None):
    original_p, original_q = before
    saved_p, saved_q = after
    # Invalid source samples remain in the bag with their original payload;
    # two NaNs in the same component do not constitute a change.
    changed_p = ~np.isclose(saved_p, original_p, rtol=0, atol=0, equal_nan=True).all(axis=(1, 2))
    changed_q = ~np.isclose(saved_q, original_q, rtol=0, atol=0, equal_nan=True).all(axis=(1, 2))
    edited = changed_p | changed_q
    carry = np.isin(stages, TRANSPORT_STAGES)
    allowed = carry.copy()
    if audit.get('projection') == 'endpoint_fixed_grasp':
        for span in audit['command_segments']:
            start, end = span['join_interval_s']
            allowed |= np.isin(stages, ('grasp','release')) & (t > start) & (t < end)
    if np.any(edited & ~(allowed & available)):
        raise ValueError('A hand command changed at an unavailable timestamp or outside the permitted carry or join interval')
    if accepted_deltas is None:
        if np.any(np.abs(saved_p.mean(axis=1)[edited] - original_p.mean(axis=1)[edited]) > 1e-10):
            raise ValueError('Edited TCP positions changed the shared command midpoint')
    else:
        # Shared trajectory edits intentionally translate both hands. Validate
        # each written target against the Cartesian correction accepted by IK.
        dp, dr = accepted_deltas
        check = edited | np.any((dp != 0) | (dr != 0), axis=(1, 2))
        if check.any():
            goal = original_p[check] + dp[check]
            if not np.allclose(saved_p[check], goal, atol=1e-10, rtol=0.):
                raise ValueError('Written hand positions differ from the accepted trajectory')
            before_r = Rotation.from_quat(original_q[check].reshape(-1, 4))
            saved_r = Rotation.from_quat(saved_q[check].reshape(-1, 4))
            goal_r = Rotation.from_rotvec(dr[check].reshape(-1, 3)) * before_r
            if np.max((saved_r.inv() * goal_r).magnitude()) > 1e-9:
                raise ValueError('Written hand orientations differ from the accepted trajectory')
    raw_target = audit.get('command_reference_right_in_left')
    target = np.asarray(raw_target) if raw_target is not None else None
    regions = {'whole_carry': carry}
    regions.update((s, stages == s) for s in TRANSPORT_STAGES if np.any(stages == s))
    anchors = audit['prior'].get('anchors', [])
    between = np.zeros(len(t), dtype=bool)
    for a, b in zip(anchors, anchors[1:]):
        between |= (t > a['end_s']) & (t < b['start_s'])
    regions['between_stable_anchors'] = between & carry
    metrics = {}
    for key, mask in regions.items():
        counts = dict(frames=int(mask.sum()), changed_positions=int(np.sum(mask & changed_p)),
                      changed_orientations=int(np.sum(mask & changed_q)))
        eligible = mask & available & np.isfinite(original_p).all(axis=(1, 2))
        norms = np.linalg.norm(original_q, axis=2)
        eligible &= np.isfinite(norms).all(axis=1) & (np.abs(norms-1) < .02).all(axis=1)
        if eligible.any() and target is not None:
            counts.update(before=command_residual(*before, target, eligible),
                          after=command_residual(*after, target, eligible))
        metrics[key] = counts
    if audit.get('projection') == 'endpoint_fixed_grasp' and edited.any():
        fixed = np.zeros(len(t), bool)
        for span in audit['command_segments']:
            start, end = span['fixed_interval_s']
            fixed |= (t >= start) & (t <= end)
        left, right = [Rotation.from_quat(saved_q[fixed, hand]) for hand in (0, 1)]
        lever_error = left.inv().apply(saved_p[fixed, 1]-saved_p[fixed, 0])-target[:3, 3]
        angle_error = Rotation.from_matrix(target[:3, :3]).inv()*left.inv()*right
        if np.max(np.linalg.norm(lever_error, axis=1)) > 1e-9 or np.max(angle_error.magnitude()) > 1e-9:
            raise ValueError('Written carry commands violate the fixed bilateral grasp prior')
    return metrics


def original_execution_outcome(recorded_source, round_dir):
    """Use the original physical run only. A verified replay supersedes the collection verdict."""
    collection = round_dir / 'result.json'
    try:
        timestamp = collection_timestamp(recorded_source)
    except ValueError:
        timestamp = None
    group = recorded_source.parent.parent.name
    if timestamp and group in ('success', 'failure'):
        key = Path(group, recorded_source.parent.name)
        base = RESEARCH / 'results' / 'replay_results' / ('replay_after_repair__' + timestamp)
        current_hashes = None
        legacy = (base.with_name(base.name + '__aligned_v1'), base)
        named = sorted(base.parent.glob(base.name + '_[a-zA-Z0-9]*'))
        for batch in (*legacy, *named):
            replay = batch / key / 'original/results.json'
            if not replay.is_file():
                continue
            row = json.loads(replay.read_text())
            status = row.get('status')
            if (row.get('source') == 'collection' or row.get('variant') != 'original'
                    or row.get('episode') != str(key) or status not in ('success', 'task_failure')
                    or row.get('success') is not (status == 'success')):
                continue
            if current_hashes is None:
                if not all((round_dir / name).is_file() for name in ('episode.bag', 'episode_scene.xml', 'plan.json')):
                    break
                current_hashes = input_digest(round_dir / 'episode.bag', round_dir)
            if row.get('input_sha256') == current_hashes:
                return dict(outcome='success' if row['success'] else 'failure',
                            source='original_replay', file=str(host_path(replay)))
    if collection.is_file():
        row = json.loads(collection.read_text())
        success = row.get('physical_success')
        if type(success) is not bool:
            # Legacy collection may put recorder/launch failures in failure/.
            # Only a completed physical check or a known physical stop is evidence.
            physical_errors = ('No bilateral box contact', 'Lost box height',
                               'Box alignment/support did not become ready',
                               'Box did not settle released inside container')
            if row.get('success') is True and row.get('final_state'):
                success = True
            elif row.get('final_state') and str(row.get('error', '')).startswith(physical_errors):
                success = False
        if type(success) is bool:
            return dict(outcome='success' if success else 'failure', source='collection', file='result.json')
    return dict(outcome='unknown', source=None, file=None)


def process_episode(job):
    source, output, annotation, args = job
    origin, times, positions, quat, feedback, joints, valid = native_inputs(source, args.mapper_shoulder)
    t = times[TCP]
    cameras, camera_report = camera_coverage(source, t, origin)
    if annotation is None:
        stages = collector_stages(source, t, origin)
        visual = []
    else:
        annotation_copy = output / 'repair_annotations.json'
        annotation_copy.write_bytes(annotation.read_bytes())
        document = json.loads(annotation_copy.read_text())
        stages = annotated_stages(t, document)
        visual = load_visual_intervals(document, origin_ns=origin)
    execution = original_execution_outcome(source, source.parent)
    profile = getattr(args, 'command_profile', DEFAULT_PROFILE)
    trajectory = profile in GRASP_PROFILES
    contact_ik = profile == 'endpoint_preserve_pinch'
    available = valid if contact_ik and not args.require_visual else valid & cameras
    reference_arrays = {}
    dp, dr, audit = propose_episode(t, positions, quat, times[JOINTS], feedback, times[IK], joints,
                                              stages, visual, available, require_visual=args.require_visual,
                                              original_outcome=execution['outcome'], command_profile=profile,
                                              reference_output=reference_arrays)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        scratch = Path(scratch)
        overlay, arrays, ik_scores, attempts, accepted_deltas = fit_actions(
            source, scratch/'tcp.bag', dp, dr, track_measured_path=trajectory,
            source_tcp=(positions, quat) if trajectory else None, full_only=profile == 'endpoint_fixed_grasp',
            landing=landing_windows(t, audit['command_segments']) if profile == 'endpoint_fixed_grasp' else (),
            contact_ik=contact_ik)
        bag = output/'episode_repaired.bag'
        write_episode(source, bag, arrays, tcp_overlay=overlay)
        verification = verify_episode(source, bag, overlay, allow_waist=contact_ik)
        offset = quest_alignment(args.mapper_shoulder)
        new_p, new_rot, new_q, new_lower = saved_actions(bag, times, origin, offset)
        metrics = audit_actions(t, stages, (positions, quat), (new_p, new_rot), audit, available,
                                accepted_deltas=accepted_deltas if trajectory else None)
        if profile in ('endpoint_fixed_grasp','endpoint_preserve_pinch') and arrays is not None:
            metrics['vertical_landing'] = audit_landing(times, feedback, new_p, new_rot, new_q,
                                                       arrays['q'][:,3:7], audit['command_segments'], strict=profile == 'endpoint_fixed_grasp')
        if max(metrics['whole_carry']['changed_positions'], metrics['whole_carry']['changed_orientations']) > verification['tcp_changed']:
            raise ValueError('Read-back action counters disagree with byte verification')
        original_q = np.asarray(joints)
        valid_q = np.isfinite(original_q).all(axis=1)
        if not valid_q.all():
            # native_inputs masks inactive packets for inference. Archive their
            # recorded angles just as they appear on the source action topic.
            with rosbag.Bag(str(source)) as stream:
                original_q = np.asarray([m.q[7:21] for _, m, _ in stream.read_messages([IK])])
            if not np.array_equal(new_q[~valid_q], original_q[~valid_q]):
                raise ValueError('An inactive joint reference was edited')
        if contact_ik:
            with rosbag.Bag(str(source)) as stream:
                original_lower = np.asarray([m.q[3:7] for _, m, _ in stream.read_messages([IK])])
            expected_lower = original_lower if arrays is None else arrays['q'][:, 3:7]
            if not np.array_equal(new_lower, expected_lower) or not np.array_equal(new_lower[~valid_q], original_lower[~valid_q]):
                raise ValueError('Read-back waist commands differ from verified native references')
            reference_arrays.update(action_lower_q_original=original_lower, action_lower_q=new_lower)
            mask = reference_arrays['path_valid']
            reference_arrays['grasp_command_width_m'][mask] = np.linalg.norm(new_p[mask, 1] - new_p[mask, 0], axis=1)
        expected_q = arrays['q'][:, 7:21] if arrays is not None else original_q
        if not np.array_equal(new_q, expected_q):
            raise ValueError('Read-back joint labels differ from the selected IK solution')
        status = 'repaired' if verification['tcp_changed'] else ('ik_rejected' if attempts else 'no_edit')
        report = dict(method=REPAIR_METHODS[profile], original_execution=execution, source=str(host_path(source)), status=status, bag_start_ns=origin,
                      original_bag=source.name, repaired_bag=bag.name,
                      stage_source=annotation_copy.name if annotation else 'collector_stage_string_only',
                      mapper_shoulder=args.mapper_shoulder, visual_intervals=visual, camera_coverage=camera_report,
                      kinematics=audit, native_fit_attempts=attempts, joint_ik=ik_scores,
                      saved_command_metrics=metrics, verification=verification)
        (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        # These training actions are read from the committed ROS bag on the original clocks.
        np.savez_compressed(output/'train_actions.npz', bag_start_ns=origin, tcp_time_s=t,
                            measured_time_s=times[JOINTS], action_time_s=times[IK], stage=stages,
                            measured_q=feedback, action_q_original=original_q, action_q=new_q, action_valid=valid_q,
                            tcp_position_original=positions, tcp_position=new_p,
                            tcp_quaternion_xyzw_original=quat, tcp_quaternion_xyzw=new_rot,
                            native_tcp_to_torso_translation_m=offset, measured_joint_names=MODEL_JOINTS[:18],
                            action_joint_names=IK_NAMES[7:], tcp_valid=valid, camera_covered=cameras, **reference_arrays)
    return dict(episode=source.parent.name, source_group=source.parent.parent.name, status=status,
                original_execution=execution, prior_selection=audit['prior']['selection'], anchors=len(audit['prior'].get('anchors', [])),
                gain=attempts[-1]['gain'] if status=='repaired' else 0., tcp_edits=verification['tcp_changed'],
                ik_edits=verification['ik_q_changed'], original_packets_verified=verification['messages_verified'],
                command_metrics=metrics,
                **({'shared_gain': attempts[-1]['shared_gain'] if status == 'repaired' else 0.} if trajectory else {}))
