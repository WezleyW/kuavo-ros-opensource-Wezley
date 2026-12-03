#!/usr/bin/env python3
"""Summarize recorded collection episodes, with an optional comparison baseline."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import label
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sort_box_planning import Planner


def pause_count(t,speed,mask):
    groups,n=label(mask & (speed<.008))
    return int(sum(t[groups==g][-1]-t[groups==g][0]>=.06 for g in range(1,n+1)))


def collection_configuration_path(directory):
    """Find run settings for classified episodes and the historical flat layout."""
    directory=Path(directory)
    root=directory.parent.parent if directory.parent.name in ('success','failure') else directory.parent
    return root/'config.json'


def summarize(directory,workspace,planner):
    result=json.loads((directory/'result.json').read_text())
    bags=sorted(p.name for p in directory.glob('*.bag'))
    unfinished_bags=sorted(p.name for p in directory.glob('*.bag.active'))
    try:
        recorded_path=str(directory.relative_to(workspace))
    except ValueError:
        recorded_path=str(directory)
    summary=dict(path=recorded_path,success=result['success'],seed=result['seed'],
                 error=result.get('error'),recorded_bag_files=bags,unfinished_bag_files=unfinished_bags,
                 failed_recording_retained=bool(bags or unfinished_bags) if not result['success'] else None)
    configuration_path=collection_configuration_path(directory)
    configuration=json.loads(configuration_path.read_text()) if configuration_path.exists() else {}
    summary.update(cumulative_noise_scale=configuration.get('cumulative_noise_scale',configuration.get('noise_scale',0.)),
                   grasp_std=configuration.get('grasp_std'),
                   grasp_randomness=configuration.get('grasp_randomness'),
                   seed_fixes_random_draws_not_closed_loop_physics=True)
    if not result['success']:return summary,None
    rows=[json.loads(s) for s in (directory/'commands.jsonl').read_text().splitlines()]
    # Compare task motion, excluding startup planning and recorder warm-up.
    rows=[r for r in rows if r['stage'] not in ('initialization','recording_warmup')]
    t=np.array([r['stamp'] for r in rows]);t-=t[0]
    nominal=np.array([r['nominal_hands'] for r in rows])[:,:,:3,3]
    measured=np.array([r['measured_hands'] for r in rows])[:,:,:3,3]
    commands=np.array([r['command_hands'] for r in rows])
    gaps=np.array([r['command_hand_gap_m'] for r in rows])
    stages=np.array([r['stage'] for r in rows])
    grid=np.arange(t[0],t[-1],.01)
    ids=np.searchsorted(t,grid).clip(0,len(t)-1)
    def interp(p):return np.array([np.interp(grid,t,p[:,i,j]) for i in range(2) for j in range(3)]).T.reshape(-1,2,3)
    positions=interp(measured);nominal_positions=interp(nominal)
    velocity=savgol_filter(positions,11,3,deriv=1,delta=.01,axis=0)
    nominal_velocity=np.gradient(nominal_positions,.01,axis=0)
    speed=np.linalg.norm(velocity,axis=2).mean(axis=1)
    nominal_speed=np.linalg.norm(nominal_velocity,axis=2).mean(axis=1)
    moving=np.zeros(len(grid),bool)
    for phase in ('lift','transfer'):
        times=t[stages==phase]
        if len(times):moving|=(grid>times[0]+.2)&(grid<times[-1]-.2)
    carry=np.isin(stages,['lift','transfer'])
    tcp_cmd=np.array([[h@o for h,o in zip(pair,planner.hand_to_tcp)] for pair in commands])
    gap_cmd=np.linalg.norm(tcp_cmd[:,0,:3,3]-tcp_cmd[:,1,:3,3],axis=1)
    measured_pair=np.array([r['measured_hands'] for r in rows])
    tcp_actual=np.array([[h@o for h,o in zip(pair,planner.hand_to_tcp)] for pair in measured_pair])
    gap_actual=np.linalg.norm(tcp_actual[:,0,:3,3]-tcp_actual[:,1,:3,3],axis=1)
    rel_rotation=Rot.from_matrix(tcp_cmd[:,0,:3,:3].transpose(0,2,1)@tcp_cmd[:,1,:3,:3]).magnitude()
    drift=np.array([r['drift'] for r in rows])
    summary.update(carry_command_tcp_gap_p5_p50_p95_m=np.percentile(gap_cmd[carry],[5,50,95]).tolist(),
                   carry_measured_tcp_gap_p5_p50_p95_m=np.percentile(gap_actual[carry],[5,50,95]).tolist(),
                   relative_command_rotation_p5_p50_p95_deg=np.rad2deg(np.percentile(rel_rotation[carry],[5,50,95])).tolist(),
                   per_hand_random_position_p95_norm_mm=float(np.percentile(np.linalg.norm(drift[carry,:,:3],axis=2),95)*1000),
                   per_hand_random_rotation_p95_norm_deg=float(np.rad2deg(np.percentile(np.linalg.norm(drift[carry,:,3:],axis=2),95))),
                   actual_waist_yaw_p5_p50_p95_deg=np.rad2deg(np.percentile(np.array([r['measured_q'][3] for r in rows])[carry],[5,50,95])).tolist(),
                   command_interior_low_speed_events=pause_count(grid,nominal_speed,moving),
                   actual_interior_low_speed_events=pause_count(grid,speed,moving),
                   motion_metric_definition='mean two-hand hand-base translation speed; <8mm/s for >=60ms inside named lift/transfer, excluding 0.2s phase edges; actual speed uses 110ms Savitzky-Golay filter',
                   alignment_wait_sim_s=result.get('alignment_wait_sim_s',0.),
                   pinch_each_m=result.get('pinch_each_m'),grasp_offsets_m=result.get('grasp_offsets_m'),
                   publication_interval_ms_percentiles=result.get('publication_interval_ms_percentiles'),
                   warmup_wait_wall_s=result.get('warmup_wait_wall_s'),
                   peak_box_z_m=result.get('peak_box_z'),
                   final_box_position_m=result['final_state']['bodies']['sort_box']['p'],
                   final_box_euler_deg=Rot.from_matrix(np.array(result['final_state']['bodies']['sort_box']['R']).reshape(3,3)).as_euler('xyz',degrees=True).tolist())
    import rosbag
    with rosbag.Bag(str(directory/'episode.bag')) as bag:
        topics=bag.get_type_and_topic_info().topics
        duration=bag.get_end_time()-bag.get_start_time()
        summary.update(recorded_duration_s=duration,camera_frames={k:v.message_count for k,v in topics.items() if k.startswith('/cam_')},
                       topics=list(topics),joint_feedback_mean_hz=topics['/sensors_data_raw'].message_count/duration,
                       target_mean_hz=topics['/mm/teleop_tcp_target'].message_count/duration)
        summary['recorded_initialization_messages']=sum(json.loads(m.data)['stage']=='initialization'
            for _,m,_ in bag.read_messages(topics=['/auto_collect/command']))
    trace=dict(t=grid,actual_speed=speed,nominal_speed=nominal_speed,mask=moving,
               metadata_t=t,tcp_gap_command=gap_cmd,tcp_gap_actual=gap_actual,
               yaw=np.rad2deg(np.array([r['measured_q'][3] for r in rows])))
    return summary,trace


def default_output_directory(workspace, now=None):
    local=(now or datetime.now(timezone.utc)).astimezone(timezone(timedelta(hours=8)))
    return Path(workspace)/'rosbag/auto_sort_box/analysis'/local.strftime('%Y%m%d_%H%M%S')/'quality'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--baseline',type=Path,help='Optional baseline episode directory; no historical run is assumed')
    p.add_argument('--output_dir',type=Path,help='Write a new report here instead of the default timestamped analysis directory')
    p.add_argument('runs',nargs='+',type=Path)
    a=p.parse_args(argv);workspace=a.workspace.resolve()
    generated_at=datetime.now(timezone(timedelta(hours=8)))
    output=(a.output_dir or default_output_directory(workspace,generated_at)).resolve()
    output.mkdir(parents=True,exist_ok=True)
    if (output/'report.json').exists():
        raise FileExistsError('Report already exists; choose a new --output_dir: %s'%output)
    planner=Planner(workspace)
    baseline=btrace=None
    if a.baseline is not None:
        baseline_directory=a.baseline if a.baseline.is_absolute() else workspace/a.baseline
        baseline,btrace=summarize(baseline_directory,workspace,planner)
    summaries=[];traces=[]
    for directory in a.runs:
        directory=directory if directory.is_absolute() else workspace/directory
        s,t=summarize(directory,workspace,planner);summaries.append(s)
        if t is not None:traces.append(('seed %d, noise=%g'%(s['seed'],s['cumulative_noise_scale']),s,t))
    report=dict(schema_version=3,date=generated_at.strftime('%Y-%m-%d'),generated_at=generated_at.isoformat(),
                timezone='Asia/Shanghai',scene='sort_box',mode='whole_body',waist_yaw_locked=False,
                baseline=baseline,runs=summaries,successful_episodes=sum(r['success'] for r in summaries),
                attempted_episodes=len(summaries),human_profile=json.loads((workspace/'src/kuavo_sim_scenarios/config/human_teleop_profile.json').read_text()),
                successful_noisy_episodes=sum(r['success'] and r['cumulative_noise_scale']>0 for r in summaries),
                attempted_noisy_episodes=sum(r['cumulative_noise_scale']>0 for r in summaries),
                code_sha256={str(f.relative_to(workspace)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [
                    workspace/'src/kuavo_sim_scenarios/scripts/collect_sort_box.py',workspace/'src/kuavo_sim_scenarios/scripts/sort_box_planning.py',
                    workspace/'src/kuavo_sim_scenarios/scripts/analyze_collect_demos.py',workspace/'src/kuavo_sim_scenarios/launch/collect_sort_box.launch']},
                notes=['Actual closed-loop execution; no qpos replay, weld, object relocation, scene or friction changes.',
                       'Only two original demonstrations were used; stochastic model is a pilot fit, not population identification.',
                       'A filtered shared virtual grasp frame follows box translation and task goals; relative command error and preload are not repaired.',
                       'Physical alignment waits are intentional and reported separately; no claim of zero controller-induced pauses.'])
    if btrace is not None:
        traces.insert(0,('baseline',baseline,btrace))
    report['plot_generated']=bool(traces)
    if traces:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(3,1,figsize=(12,10))
        for name,summary,trace in traces:
            color='0.3' if summary is baseline else None
            axs[0].plot(trace['t'],trace['nominal_speed']*100,label=name,color=color,alpha=.8)
            axs[1].plot(trace['t'],trace['actual_speed']*100,label=name,color=color,alpha=.8)
            axs[2].plot(trace['metadata_t'],trace['tcp_gap_command']*100,label=name+' command',color=color,alpha=.8)
        axs[0].set_ylabel('nominal mean hand-base speed / cm/s');axs[1].set_ylabel('actual mean hand-base speed / cm/s')
        axs[2].set_ylabel('commanded TCP separation / cm')
        for ax in axs:ax.grid(alpha=.25);ax.legend(fontsize=8);ax.set_xlabel('task execution time / s (includes physical alignment waits)')
        fig.tight_layout();fig.savefig(output/'motion_and_command_comparison.png',dpi=160);plt.close(fig)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['successful_episodes','attempted_episodes']},indent=2))
    for r in ([baseline] if baseline is not None else [])+summaries:
        print(r['path'],r['success'],r.get('command_interior_low_speed_events'),r.get('actual_interior_low_speed_events'),r.get('error'))
    print('Report saved to: %s'%(output/'report.json'))
    return 0


if __name__=='__main__':
    sys.exit(main())
