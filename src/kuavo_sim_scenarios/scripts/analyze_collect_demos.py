#!/usr/bin/env python3
"""Fit a pilot command-error profile from ORIGINAL bags, without changing them.

Target source clocks can differ from the host clock. Use recorder reception
time to align target packets; use high-rate measured/reference FK in base_link.
The two demos cannot identify sensor noise separately from deliberate correction
or slip. Statistics below describe command variation, not verified noise truth.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sort_box_planning import Planner, JOINTS


def quantiles(x):
    return {str(p):np.percentile(x,p,axis=0).tolist() for p in (5,25,50,75,95)}


def analyze(workspace, output):
    import rosbag
    output.mkdir(parents=True,exist_ok=True)
    planner=Planner(workspace)
    records={}; traces={};demonstrated_rotations=None;demonstrated_asymmetry=None
    for name,phase in [('almost_perfect',(2.1,7.15)),('inperfect',(4.15,13.4))]:
        path=workspace/'rosbag/2026-11-12'/(name+'.bag')
        sensors=[]; targets=[]; references=[]; ages=[]; frames=set()
        with rosbag.Bag(str(path)) as bag:
            epoch=bag.get_start_time()
            for topic,m,stamp in bag.read_messages(topics=['/sensors_data_raw','/mm/teleop_tcp_target',
                                                          '/whole_body_velocity_ik/reference/shm_mirror']):
                t=stamp.to_sec()-epoch
                if topic=='/sensors_data_raw': sensors.append([t]+list(m.joint_data.joint_q[:18]))
                elif topic.endswith('shm_mirror'):
                    order={n:i for i,n in enumerate(m.dof_names)}
                    if all(n in order for n in JOINTS):
                        references.append([t]+[m.q[order[n]] for n in JOINTS])
                elif m.left_valid and m.right_valid and m.control_state==m.CONTROL_ACTIVE:
                    poses=[]
                    for p in (m.left_tcp_pose,m.right_tcp_pose):
                        poses.append([p.position.x,p.position.y,p.position.z,
                                      p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w])
                    targets.append([t]+np.array(poses).ravel().tolist())
                    ages.append(m.header.stamp.to_sec()-stamp.to_sec());frames.add(m.header.frame_id)
        sensors=np.array(sensors);targets=np.array(targets);references=np.array(references)
        t=np.arange(phase[0],phase[1],.02)
        def sample(a):return np.array([np.interp(t,a[:,0],a[:,j]) for j in range(1,a.shape[1])]).T
        qa=sample(sensors);qr=sample(references)
        # Keep target quaternions on SO(3); nearest packets are only ~14ms apart.
        ids=np.searchsorted(targets[:,0],t).clip(0,len(targets)-1)
        commands=targets[ids,1:].reshape(-1,2,7)
        actual=[];reference=[]
        for a,r in zip(qa,qr):
            actual.append([h@x for h,x in zip(planner.fk(a),planner.hand_to_tcp)])
            reference.append([h@x for h,x in zip(planner.fk(r),planner.hand_to_tcp)])
        actual,reference=np.array(actual),np.array(reference)
        if name=='almost_perfect':
            # A stable, successful physical palm posture is a better nominal
            # grasp than invented parallel palms. Keep only orientation,
            # never replay this demonstration's joint/body trajectory.
            stable=(t>=2.4)&(t<=4.4)
            hand_poses=np.array([[pose@np.linalg.inv(offset) for pose,offset in zip(pair,planner.hand_to_tcp)]
                                 for pair in actual[stable]])
            relative=np.linalg.inv(hand_poses[:,0])@hand_poses[:,1]
            left_rotation=Rot.from_matrix(hand_poses[:,0,:3,:3]).mean().as_matrix()
            relative_rotation=Rot.from_matrix(relative[:,:3,:3]).mean().as_matrix()
            demonstrated_rotations=[left_rotation.tolist(),(left_rotation@relative_rotation).tolist()]
            delta=left_rotation@np.median(relative[:,:3,3],axis=0)
            delta[1]=0.  # Normal separation is controlled by hand_y/preload.
            demonstrated_asymmetry=np.array([-delta/2,delta/2]).tolist()
        def relative(pair):
            r=pair[:,0,:3,:3].transpose(0,2,1)
            dp=np.einsum('nij,nj->ni',r,pair[:,1,:3,3]-pair[:,0,:3,3])
            dr=Rot.from_matrix(r@pair[:,1,:3,:3]).as_rotvec()
            return dp,dr
        cp=commands[:,:,:3];cr=Rot.from_quat(commands[:,:,3:].reshape(-1,4)).as_matrix().reshape(-1,2,3,3)
        cmd=np.tile(np.eye(4),(len(t),2,1,1));cmd[:,:,:3,3]=cp;cmd[:,:,:3,:3]=cr
        ca,cra=relative(actual);cc,crc=relative(cmd)
        gap_actual=np.linalg.norm(ca,axis=1);gap_target=np.linalg.norm(cc,axis=1)
        gap_reference=np.linalg.norm(reference[:,0,:3,3]-reference[:,1,:3,3],axis=1)
        # Frame-invariant gaps survive historical source-frame convention changes.
        # Check against IK reference FK; do not invent absolute source calibration.
        inward=(gap_actual-gap_target)/2
        center=cp.mean(axis=1)
        center_res=center-gaussian_filter1d(center,25.,axis=0,mode='nearest')
        rel_res=cc-gaussian_filter1d(cc,25.,axis=0,mode='nearest')
        angle_res=crc-gaussian_filter1d(crc,25.,axis=0,mode='nearest')
        def mad(x):return (1.4826*np.median(np.abs(x-np.median(x,axis=0)),axis=0)).tolist()
        info=dict(bag=str(path.relative_to(workspace)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  interval_s=phase,phase_interpretation='visually reviewed carry' if name=='almost_perfect' else 'includes slip/reorientation; not stable truth',
                  target_frame_ids=sorted(frames),target_header_minus_bag_time_median_s=float(np.median(ages)),
                  actual_tcp_gap_m=quantiles(gap_actual),raw_target_tcp_gap_m=quantiles(gap_target),
                  reference_fk_tcp_gap_m=quantiles(gap_reference),effective_pinch_each_m=quantiles(inward),
                  target_reference_gap_median_disagreement_m=float(np.median(np.abs(gap_reference-gap_target))),
                  waist_yaw_rad=quantiles(qa[:,3]),target_relative_position_m=quantiles(cc),
                  target_relative_rotation_deg=quantiles(np.rad2deg(crc)),
                  common_highpass_position_robust_std_m=mad(center_res),relative_highpass_position_robust_std_m=mad(rel_res),
                  relative_highpass_rotation_robust_std_rad=mad(angle_res),
                  target_relative_position_span_p90_m=(np.percentile(cc,95,axis=0)-np.percentile(cc,5,axis=0)).tolist(),
                  target_relative_rotation_span_p90_rad=(np.percentile(crc,95,axis=0)-np.percentile(crc,5,axis=0)).tolist())
        records[name]=info
        traces[name]=dict(t=t,gap_actual=gap_actual,gap_target=gap_target,gap_reference=gap_reference,
                          relative_position=cc,relative_rotation=crc,yaw=qa[:,3])
    # Conservative, explicitly bounded pilot fit. Retain both good and imperfect
    # command variation, but never label the slipping interval as stable contact.
    gap_median=float(np.median([v['raw_target_tcp_gap_m']['50'] for v in records.values()]))
    nominal=planner.task_targets(np.eye(4),np.eye(4),offsets=np.array(demonstrated_asymmetry),rotations=demonstrated_rotations)[0]
    nominal_tcp=[h@offset for h,offset in zip(nominal,planner.hand_to_tcp)]
    nominal_gap=float(np.linalg.norm(nominal_tcp[0][:3,3]-nominal_tcp[1][:3,3]))
    fitted_pinch=float(np.clip((nominal_gap-gap_median)/2+.005,.065,.085))
    relative_std=np.max([v['relative_highpass_position_robust_std_m'] for v in records.values()],axis=0)
    angle_std=np.max([v['relative_highpass_rotation_robust_std_rad'] for v in records.values()],axis=0)
    # Keep the user's current sampling controls when refreshing demonstration
    # statistics. Estimated scales are research evidence, not an instruction to
    # silently overwrite the configured std/threshold settings.
    profile=json.loads((workspace/'src/kuavo_sim_scenarios/config/human_teleop_profile.json').read_text())
    profile.update(schema_version=3,source='two original Quest demonstrations, 2026-11-12',
                 caveat='pilot variation model; two demos do not identify a population distribution or separate intent, noise and slip',
                 raw_command_gap_median_m=gap_median,nominal_tcp_gap_m=nominal_gap,
                 demonstrated_hand_base_rotations=demonstrated_rotations,
                 demonstrated_hand_base_asymmetry_m=demonstrated_asymmetry,
                 nominal_orientation_source='almost_perfect actual FK, 2.4-4.4s; SO(3) means, no trajectory replay',
                 demonstration_estimates=dict(pinch_mean_m=fitted_pinch,
                     relative_position_std_m_sqrt_s=np.clip(relative_std*2.,.012,.025).tolist(),
                     relative_rotation_std_rad_sqrt_s=np.clip(angle_std*1.8,.035,.075).tolist()))
    (output/'human_demonstration_analysis.json').write_text(json.dumps(records,indent=2)+'\n')
    np.savez_compressed(output/'human_traces.npz',**{n+'_'+k:v for n,d in traces.items() for k,v in d.items()})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,3,figsize=(14,7))
    for row,(name,d) in enumerate(traces.items()):
        for key,label in [('gap_actual','actual FK'),('gap_target','raw teleop target'),('gap_reference','IK reference FK')]:
            axs[row,0].plot(d['t'],d[key]*100,label=label)
        axs[row,0].set_ylabel(name+'\nTCP separation / cm');axs[row,0].legend(fontsize=8)
        for j,axis in enumerate('xyz'):
            axs[row,1].plot(d['t'],d['relative_position'][:,j]*1000,label=axis)
            axs[row,2].plot(d['t'],np.rad2deg(d['relative_rotation'][:,j]),label='rotvec '+axis)
        axs[row,1].set_ylabel('target relative position in left TCP / mm');axs[row,1].legend(fontsize=8)
        axs[row,2].plot(d['t'],np.rad2deg(d['yaw']),label='actual waist yaw',ls='--');axs[row,2].set_ylabel('relative rotation / deg');axs[row,2].legend(fontsize=8)
        for ax in axs[row]:ax.set_xlabel('bag reception time / s');ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(output/'human_command_statistics.png',dpi=160);plt.close(fig)
    return profile


def default_output_directory(workspace, now=None):
    """Keep new analysis separate from archived recovery research (Beijing time)."""
    local=(now or datetime.now(timezone.utc)).astimezone(timezone(timedelta(hours=8)))
    return Path(workspace)/'rosbag/auto_sort_box/analysis'/local.strftime('%Y%m%d_%H%M%S')/'human_demonstrations'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--output',type=Path,help='Output directory; defaults to a new timestamped automatic-collection analysis directory')
    a=p.parse_args(argv);a.workspace=a.workspace.resolve()
    out=(a.output or default_output_directory(a.workspace)).resolve()
    profile=analyze(a.workspace,out)
    target=a.workspace/'src/kuavo_sim_scenarios/config/human_teleop_profile.json';target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(profile,indent=2)+'\n')
    print(json.dumps(profile,indent=2))
    return 0


if __name__=='__main__':
    sys.exit(main())
