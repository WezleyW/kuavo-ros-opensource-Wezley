"""Compare executed bilateral grasp motion using only stage labels and measured joints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp

from .audit_measured_path import HZ, STAGES, IntegrityError, load_replay, on_action_clock, read_collection, runs
from .paths import LEGACY_METHODS, repair_source_digest
from .audit_trajectory import file_hash, torso_poses
from .joint_ik import arm_fk
from .observed_commands import interpolate


def wrist_fk(q):
    """Base frame poses of both controller TCPs from the recorded 4+14 joint angles."""
    return torso_poses(q[:, :4])[:, None] @ arm_fk(q[:, 4:])


def describe(poses, relative_anchor):
    """Use a shared quaternion hemisphere to keep the grasp orientation continuous around 180°."""
    left, right = (Rotation.from_matrix(poses[:, side, :3, :3]) for side in (0, 1))
    relative = left.inv() * right
    quat = relative.as_quat()
    sign = quat @ relative_anchor
    if np.min(np.abs(sign)) < 0.05:
        raise ValueError('Relative wrist rotation leaves the common grasp orientation chart')
    quat[sign < 0.] *= -1
    quat[:, 3] += 1.
    if np.min(np.linalg.norm(quat, axis=1)) < 0.05:
        raise ValueError('Singular relative rotation square root')
    grasp = left * Rotation.from_quat(quat)
    half = .5 * (poses[:, 1, :3, 3] - poses[:, 0, :3, 3])
    return dict(midpoint=poses[:, :, :3, 3].mean(axis=1), offset_base=half,
                offset_grasp=grasp.inv().apply(half), left=left, right=right,
                relative=relative, common=grasp)


def rms(v):
    return float(np.sqrt(np.mean(np.sum(v**2, axis=-1))))


def role_metrics(t, data, reference):
    """Fixed-shape measures include static dispersion and 3 Hz motion acceleration.

    Filter each uninterrupted block on its native uniform 50 Hz grid. Strip the
    six boundary samples on each side following the midpoint audit convention.
    """
    out = dict(samples=len(t),
               midpoint_reference_rms_mm=1000 * rms(data['midpoint'] - reference),
               offset_base_rms_about_mean_mm=1000*rms(data['offset_base'] - np.mean(data['offset_base'], axis=0)),
               offset_grasp_rms_about_mean_mm=1000*rms(data['offset_grasp'] - np.mean(data['offset_grasp'], axis=0)))
    width = 2*np.linalg.norm(data['offset_base'], axis=1)
    out['wrist_spacing_std_mm'] = float(1000*width.std())
    for key in ('left','right','relative','common'):
        ori = data[key]
        out[key+'_angular_rms_about_mean_deg'] = float(np.degrees(
            np.sqrt(np.mean((ori.mean().inv() * ori).magnitude()**2))))
    filt = butter(3, 3., fs=HZ, output='sos')
    pieces = {}
    for block in runs(np.ones(len(t), bool), t, max_gap=1.5/HZ):
        if len(block) < 31:
            continue
        for key in ('midpoint', 'offset_base', 'offset_grasp'):
            pos = sosfiltfilt(filt, data[key][block], axis=0)
            accel = np.diff(pos, n=2, axis=0)[6:-6] * HZ**2
            pieces.setdefault(key+'_accel_rms_m_s2', []).append(accel)
        for key in ('left', 'right', 'relative', 'common'):
            rot = data[key][block]
            # Spatial angular increments in base (wrists) or left TCP (R_left^-1 R_right).
            velocity = (rot[1:] * rot[:-1].inv()).as_rotvec() * HZ
            velocity = sosfiltfilt(filt, velocity, axis=0)
            accel = np.diff(velocity, axis=0)[6:-6] * HZ
            pieces.setdefault(key+'_angular_accel_rms_deg_s2', []).append(np.degrees(accel))
    for name, parts in pieces.items():
        out[name] = rms(np.concatenate(parts))
    if 'left_angular_accel_rms_deg_s2' in out:
        out['bilateral_wrist_angular_accel_rms_deg_s2'] = float(np.hypot(
            out['left_angular_accel_rms_deg_s2'],out['right_angular_accel_rms_deg_s2']) / np.sqrt(2))
    return out


def source_grid(case, obs):
    ros, sim = obs[:2]
    with np.load(case/'train_actions.npz', allow_pickle=False) as arr:
        header = arr['tcp_time_s']
        if not np.array_equal(header, arr['path_time_s']):
            raise IntegrityError('TCP and midpoint reference clocks differ')
        fit = arr['path_reference_xyz_m']
        label = arr['stage']
        valid = np.isin(label, STAGES) & arr['path_valid']
        mapped = np.interp(header + int(arr['bag_start_ns'])*1e-9, ros, sim, left=np.nan, right=np.nan)
        if not np.all(np.isfinite(mapped[valid])) or np.any(np.diff(mapped[valid]) <= 0):
            raise IntegrityError('Physical time unavailable or nonmonotone')
    grids, labels, refs = [], [], []
    for ids in runs(valid, header):
        tt = np.arange(mapped[ids[0]], mapped[ids[-1]], 1./HZ)
        if len(tt) >= 2:
            grids.append(tt)
            labels.append(label[ids[np.searchsorted(mapped[ids], tt, side='right')-1]])
            refs.append(np.column_stack([np.interp(tt,mapped[ids],col) for col in fit[ids].T]))
    if not grids:
        raise ValueError('No continuous transport stage')
    return np.concatenate(grids), np.concatenate(labels), np.concatenate(refs)


def read_grasp_target(case, obs, t):
    with np.load(case/'train_actions.npz', allow_pickle=False) as arr:
        mask = arr['path_valid']
        clock = arr['path_time_s']
        sim = np.interp(clock + int(arr['bag_start_ns'])*1e-9, obs[0], obs[1], left=np.nan, right=np.nan)
        p = np.full((len(t),2,3), np.nan)
        quat = np.full((len(t),2,4), np.nan)
        centre = np.full((len(t),3), np.nan)
        weight = np.zeros(len(t))
        for block in runs(mask, clock):
            stamp = sim[block]
            selected = (t >= stamp[0]) & (t <= stamp[-1])
            if not selected.any():
                continue
            weight[selected] = np.interp(t[selected],stamp,arr['path_tracking_weight'][block])
            centre[selected] = np.column_stack([np.interp(t[selected],stamp,col)
                                                for col in arr['path_reference_xyz_m'][block].T])
            for hand in (0,1):
                p[selected,hand] = np.column_stack([np.interp(t[selected], stamp,col)
                    for col in arr['grasp_reference_offset_xyz_m'][block,hand].T])
                rot = Rotation.from_quat(arr['grasp_reference_quaternion_xyzw'][block,hand])
                quat[selected,hand] = Slerp(stamp,rot)(t[selected]).as_quat()
    if not np.isfinite(p).all() or not np.isfinite(quat).all() or not np.isfinite(centre).all():
        return None
    desired = np.tile(np.eye(4), (len(t),2,1,1))
    desired[:,:,:3,3] = centre[:,None,:]+p
    desired[:,:,:3,:3] = Rotation.from_quat(quat.reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
    return desired,weight


def endpoint_command_residuals(case):
    """Check the written command in the same midpoint frame as the geometric reference."""
    with np.load(case/'train_actions.npz', allow_pickle=False) as a:
        t = a['tcp_time_s']
        measured, valid = interpolate(a['measured_time_s'], a['measured_q'], t)
        fixed = a['path_valid'] & (a['path_tracking_weight'] == 1.)
        if not fixed.any() or not valid[fixed].all():
            raise IntegrityError('No valid measured frame for the fixed command interval')
        peaks = np.zeros(3)
        for block in runs(fixed, t):
            base = torso_poses(measured[block,:4])
            axes = Rotation.from_matrix(base[:,:3,:3])
            common = Rotation.from_quat(a['grasp_common_quaternion_xyzw'][block])
            pos = a['tcp_position'][block]
            center = axes.apply(pos.mean(axis=1)) + base[:,:3,3]
            offset = common.inv().apply(axes.apply(.5*(pos[:,1]-pos[:,0])))
            angles = [common.inv()*axes*Rotation.from_quat(a['tcp_quaternion_xyzw'][block,h]) for h in (0,1)]
            peak = [np.linalg.norm(center-a['path_reference_xyz_m'][block],axis=1).max(),
                    np.linalg.norm(offset-offset[0],axis=1).max(),
                    max((r[0].inv()*r).magnitude().max() for r in angles)]
            peaks = np.maximum(peaks, peak)
        if np.any(peaks > 1e-9):
            raise IntegrityError('Endpoint command differs from its midpoint path or fixed grasp')
        return dict(frames=int(fixed.sum()), midpoint_peak_m=float(peaks[0]),
                    single_wrist_offset_drift_peak_m=float(peaks[1]), single_wrist_angle_drift_peak_rad=float(peaks[2]))


def read_round(key, base_ds, base_replay, new_ds, new_replay, origin=None):
    case = base_ds/key
    source_dir = origin/key if origin is not None else case
    original = source_dir/'episode.bag'
    hashes = repair_source_digest(original)
    source_sha = hashes['episode.bag']
    state = json.loads((source_dir/'initial_state.json').read_text())
    for dataset in (base_ds, new_ds):
        if dataset is None:
            continue
        folder = dataset/key
        manifest = json.loads((dataset/'manifest.json').read_text())
        if manifest.get('layout_version') == 3:
            row = next((r for r in manifest['episodes'] if r['directory'] == str(key)), {})
            if row.get('source_sha256') != hashes:
                raise IntegrityError(f'{folder} was repaired from different collection inputs')
        elif not folder.samefile(source_dir):
            archived = folder/'episode.bag'
            if not original.samefile(archived) and file_hash(archived) != source_sha:
                raise IntegrityError('Methods used different original bags')
            if json.loads((folder/'initial_state.json').read_text())['physics_sha256'] != state['physics_sha256']:
                raise IntegrityError('Methods used different recorded physics checkpoints')
    obs = read_collection(original)
    t, stages, reference = source_grid((new_ds/key) if new_ds else case, obs)
    paths = {'collection': on_action_clock(*obs, t, 0., project=wrist_fk)}
    verdicts = {}
    base_method = json.loads((case/'report.json').read_text())['method']
    base_method = LEGACY_METHODS.get(base_method, base_method)
    variants = [(base_method.rsplit('_v', 1)[0],case,base_replay)]
    if new_ds is not None:
        candidate = new_ds/key
        candidate_method = json.loads((candidate/'report.json').read_text())['method']
        candidate_method = LEGACY_METHODS.get(candidate_method, candidate_method)
        name = candidate_method.rsplit('_v', 1)[0]
        if name == variants[0][0]:
            if candidate_method == base_method:
                raise ValueError('Choose two distinct repair methods or versions for comparison')
            variants[0] = (base_method,case,base_replay)
            name = candidate_method
        variants.append((name,candidate,new_replay))
    for name, folder, replay in variants:
        trace, start, verdicts[name] = load_replay(replay/key/'repaired', source_sha, state,
                                                  file_hash(folder/'episode_repaired.bag'))
        paths[name] = on_action_clock(*trace, t, state['boundary_sim_s'] - start, project=wrist_fk)
    left, right = (Rotation.from_matrix(paths['collection'][:,side,:3,:3]) for side in (0,1))
    anchor = (left.inv()*right).mean().as_quat()
    if anchor[3] < 0.:
        anchor *= -1.
    data = {name: describe(p,anchor) for name,p in paths.items()}
    stages_to_score = {'all': np.ones(len(t),dtype=bool)}
    stages_to_score.update({phase: stages==phase for phase in STAGES if (stages==phase).any()})
    desired = None
    if new_ds is not None:
        target = read_grasp_target(new_ds/key, obs, t)
        if target is not None:
            desired = describe(target[0],anchor)
            if np.any(target[1] >= .95):
                stages_to_score['full_blend'] = target[1]>=.95
    scores = {key_stage:{name:role_metrics(t[mask],{k:v[mask] for k,v in desc.items()},reference[mask])
                          for name,desc in data.items()} for key_stage,mask in stages_to_score.items()}
    for ids in runs(stages=='lower', t, max_gap=1.5/HZ):
        if ids[0] and stages[ids[0]-1]=='transfer' and t[ids[0]]-t[ids[0]-1] <= 1.5/HZ:
            ids = np.r_[ids[0]-1, ids]
        for name,desc in data.items():
            midpoint = desc['midpoint'][ids,:2]
            heading = desc['common'][ids]
            fields = scores['lower'][name]
            for metric, peak in (
                ('midpoint_xy_from_release_peak_mm', 1000*np.linalg.norm(midpoint-midpoint[-1],axis=1).max()),
                ('common_from_release_peak_deg', np.degrees((heading[-1].inv()*heading).magnitude()).max())):
                fields[metric] = max(fields.get(metric, 0.), float(peak))
    if desired is not None:
        for key_stage,mask in stages_to_score.items():
            for name,desc in data.items():
                fields = scores[key_stage][name]
                fields['offset_to_ideal_rms_mm'] = 1000*rms((desc['offset_base']-desired['offset_base'])[mask])
                for hand in ('left','right','relative','common'):
                    delta = (desired[hand][mask].inv() * desc[hand][mask]).as_rotvec()
                    fields[hand+'_to_ideal_rms_deg'] = float(np.degrees(rms(delta)))
    result = dict(source_sha256=source_sha, physics_sha256=state['physics_sha256'], placement=verdicts, metrics=scores)
    if new_ds is not None and variants[-1][0].rsplit('_v',1)[0] == 'endpoint_fixed_grasp':
        result['command_readback'] = endpoint_command_residuals(new_ds/key)
    return result, (t, stages, data, reference, desired)


def plot(path, t, stages, methods, reference, desired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(11.,9.5), sharex=True, constrained_layout=True)
    clock = t-t[0]
    centre_rot = {key:methods['collection'][key].mean() for key in ('relative','left','right')}
    series = dict(methods)
    if desired is not None:
        series['target'] = desired
    for key, values in series.items():
        label, color = {'collection':('Collection | measured','#52565b'),
                        'measured_path':('Midpoint repair | replay','#c17626'),
                        'fitted_path_grasp':('Smooth grasp | replay','#0074a7'),
                        'endpoint_fixed_grasp':('Endpoint grasp | replay','#793bb0'),
                        'endpoint_preserve_pinch':('Contact-preserving endpoint | replay','#0074a7'),
                        'endpoint_fixed_grasp_v1':('Endpoint v1 | replay','#c17626'),
                        'endpoint_fixed_grasp_v2':('Vertical landing v2 | replay','#0074a7'),
                        'target':('Fitted ideal','#a92048')}.get(key, (key+' | replay', '#c17626'))
        plot_values = [1000*np.linalg.norm(values['midpoint']-reference,axis=1),
                       (centre_rot['relative'].inv()*values['relative']).magnitude()*180/np.pi]
        plot_values += [1000*values['offset_base'][:,axis] for axis in range(3)]
        plot_values += [2000*np.linalg.norm(values['offset_base'],axis=1)]
        plot_values += [np.degrees((centre_rot[hand].inv()*values[hand]).magnitude()) for hand in ('left','right')]
        for ax,v in zip(axes.flat, plot_values):
            ax.plot(clock,v,color=color,label=label,lw=1.15,ls='--' if key=='target' else '-')
    titles = [('Midpoint deviation from fitted path','3D error (mm)'),
              ('Wrist-to-wrist orientation','Angle to collection mean (deg)'),
              ('Right TCP minus midpoint | X','Base X (mm)'),
              ('Right TCP minus midpoint | Y','Base Y (mm)'),
              ('Right TCP minus midpoint | Z','Base Z (mm)'),
              ('Wrist separation','Distance (mm)'),
              ('Left wrist orientation','Angle to collection mean (deg)'),
              ('Right wrist orientation','Angle to collection mean (deg)')]
    for ax, (title, unit) in zip(axes.flat, titles):
        ax.set_title(title,fontsize=10);ax.set_ylabel(unit);ax.grid(alpha=.22)
        for phase,color in zip(('lift','transfer','lower'),('#e3f1f9','#f9efdc','#e9f3e6')):
            ids=np.flatnonzero(stages==phase)
            if len(ids):
                cuts=np.split(ids,np.flatnonzero(np.diff(ids)!=1)+1)
                for seg in cuts:
                    ax.axvspan(clock[seg[0]],clock[seg[-1]],color=color,alpha=.5,zorder=-2)
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('Time from lift (s)')
    fig.suptitle(path.stem.replace('_grasp_motion','')+' | actual TCPs during lift, transfer and lower')
    fig.savefig(path,dpi=150)
    plt.close(fig)


def plot_endpoint_motion(path, signals):
    """Show the two requested common trajectories and the relative-pose response."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t, _, methods, _, target = signals
    if target is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    clock = t-t[0]
    shape_anchor = target['relative'][0]
    offset_anchor = target['offset_grasp'][0]
    names = {'collection': 'Original | measured', 'fitted_path_grasp': 'Previous | measured',
             'endpoint_fixed_grasp': 'Endpoint grasp | measured', 'endpoint_preserve_pinch': 'Contact-preserving endpoint | measured', 'target': 'Endpoint reference'}
    for (key, data), colour in zip(dict(methods, target=target).items(), ['#555555','#bc7a27','#0077ad','#ad3550']):
        style = dict(color=colour, label=names.get(key, key), linewidth=1.3,
                     linestyle='--' if key=='target' else '-')
        center = data['midpoint']
        axes[0,0].plot(center[:,0], center[:,2], **style)
        axes[0,1].plot(clock, np.degrees((target['common'][0].inv()*data['common']).magnitude()), **style)
        axes[1,0].plot(clock, 1000*np.linalg.norm(data['offset_grasp']-offset_anchor, axis=1), **style)
        axes[1,1].plot(clock, np.degrees((shape_anchor.inv()*data['relative']).magnitude()), **style)
    axes[0,0].set(xlabel='Base X (m)', ylabel='Base Z (m)', title='Midpoint path | side view', aspect='equal')
    axes[0,1].set(ylabel='Angle from initial reference (deg)', title='Common wrist orientation')
    axes[1,0].set(ylabel='Distance from fixed reference (mm)', title='Right wrist offset in the grasp frame')
    axes[1,1].set(ylabel='Angle from fixed reference (deg)', title='Wrist-to-wrist rotation')
    for ax in (axes[0,1], *axes[1]):
        ax.set_xlabel('Time from lift (s)')
    for ax in axes.flat:
        ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--origin_data_path', type=Path, help='Original collection batch containing success/failure')
    parser.add_argument('--baseline-dataset',type=Path,required=True)
    parser.add_argument('--baseline-replay',type=Path,required=True)
    parser.add_argument('--candidate-dataset',type=Path)
    parser.add_argument('--candidate-replay',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--example',default='round_0066')
    args=parser.parse_args()
    if bool(args.candidate_dataset)!=bool(args.candidate_replay):
        parser.error('Supply both candidate paths')
    output=args.output or args.candidate_replay
    if not output or not output.is_dir():
        parser.error('Supply an existing output directory')
    parent=args.candidate_dataset or args.baseline_dataset
    manifest=json.loads((parent/'manifest.json').read_text())
    if args.origin_data_path is None:
        for dataset in (args.baseline_dataset, args.candidate_dataset):
            if dataset and json.loads((dataset/'manifest.json').read_text()).get('layout_version') == 3:
                parser.error('Supply --origin_data_path for this repair layout')
    episodes, unavailable, rejected={}, {}, {}
    for row in manifest['episodes']:
        key=row['directory']
        try:
            result, signals=read_round(Path(key),args.baseline_dataset,args.baseline_replay,args.candidate_dataset,args.candidate_replay,
                                       args.origin_data_path)
        except IntegrityError as exc:
            rejected[key]=str(exc);continue
        except (OSError, KeyError, ValueError) as exc:
            unavailable[key]=str(exc);continue
        episodes[key]=result
        if Path(key).name==args.example:
            plot(output/(args.example+'_grasp_motion.png'),*signals)
            if any(k.rsplit('_v',1)[0]=='endpoint_fixed_grasp' for k in signals[2]):
                plot_endpoint_motion(output/(args.example+'_endpoint_motion.png'), signals)
    medians={}
    for study in episodes.values():
        for phase, group in study['metrics'].items():
            for method, fields in group.items():
                for k,v in fields.items():
                    if k!='samples':
                        medians.setdefault(phase,{}).setdefault(method,{}).setdefault(k,[]).append(v)
    for study in medians.values():
        for fields in study.values():
            for k,v in fields.items():
                fields[k]=float(np.median(v))
    description = dict(clock='All methods sampled at 50 Hz on the original physical clock from lift through lower; includes placement successes and failures.',
                       frames='Base frame includes 4 measured waist plus 14 arm joints. The right TCP offset is (right-left)/2; the left offset is exactly its negative. Offset in grasp uses the orientation halfway between the wrists on a fixed hemisphere.',
                       landing='In each continuous lower phase, include the immediately preceding transfer sample if available. Peak horizontal midpoint displacement and peak common rotation are relative to the final measured pose of that descent. For multiple descents report the largest peak.',
                       derivation='Third-order zero-phase Butterworth 3 Hz. Linear acceleration is second difference of filtered positions. Angular acceleration is first difference of filtered spatial angular velocity from consecutive SO(3) increments. Excludes six derivative samples at each interval boundary. Bilateral angular acceleration is equal-weight RMS of the two wrists.',
                       dispersion='Vector RMS relative to the within-phase temporal mean; angular RMS is geodesic distance to chordal mean. Both distinguish shape changes from shaking. Lower values describe consistency, without enforcing absolute accuracy or grasp width.')
    rows = [dict(episode=key, stage=phase, method=method, **fields)
            for key, episode in episodes.items() for phase, group in episode['metrics'].items()
            for method, fields in group.items()]
    with (output/'grasp_motion_metrics.csv').open('w',newline='') as fp:
        columns = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(fp, fieldnames=list(columns))
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    (output/'grasp_motion_metrics.json').write_text(json.dumps(dict(method=description,medians=medians,episodes=episodes,
        unavailable=unavailable,rejected_integrity=rejected),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('Audited:',len(episodes),'unavailable:',len(unavailable),'integrity rejects:',len(rejected),flush=True)
    if rejected:
        raise SystemExit(2)


if __name__=='__main__':
    main()
