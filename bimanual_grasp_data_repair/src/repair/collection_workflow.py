"""Command-line entry points for the collected sort-box datasets."""
import argparse
import os
from pathlib import Path
import sys

from .paths import COMMAND_PROFILES, DEFAULT_PROFILE, REPAIRED_RESULTS, collection_timestamp, repair_output


def selected_group(success, failure):
    if success == 'true':
        return 'all' if failure == 'true' else 'success'
    return 'failure' if failure == 'true' else None


def workflow_parser():
    parser = argparse.ArgumentParser(prog=Path(sys.argv[0]).name)
    modes = parser.add_subparsers(dest='mode', required=True)
    for mode in ('repair', 'replay', 'repair_and_replay'):
        command = modes.add_parser(mode, allow_abbrev=False)
        command.prog = './' + {'repair': 'repair_data.sh', 'replay': 'replay_data.sh',
                               'repair_and_replay': 'repair_and_replay.sh'}[mode]
        command.add_argument('--origin_data_path', required=True, type=Path, help='原始采集批次目录')
        if mode == 'replay':
            command.add_argument('--repaired_data_path', required=True, type=Path, help='已修复的批次目录')
        else:
            command.add_argument('--command_profile', choices=COMMAND_PROFILES, default=DEFAULT_PROFILE,
                                 help='relative_pose_correction 修正双手相对位姿（默认），fitted_path_grasp 拟合搬运轨迹，'
                                      'endpoint_fixed_grasp 固定双腕构型，endpoint_preserve_pinch 保留夹紧趋势并联动腰臂')
        for stage, action in [('repair', '修复'), ('replay', '回放')]:
            if mode in (stage, 'repair_and_replay'):
                for group, label in [('success', '成功'), ('failure', '失败')]:
                    command.add_argument(f'--{stage}_{group}', type=str.lower, choices=('true', 'false'),
                                         default='true', help=f'是否{action}原始采集{label}的数据（默认 true）')
        if mode != 'repair':
            command.add_argument('--gui', type=str.lower, choices=('true', 'false'), default='false',
                                 help='回放时显示 MuJoCo 窗口（默认 false）')

    return parser


def main(argv=None):
    command = workflow_parser()
    args = command.parse_args(argv)
    repair_group = selected_group(args.repair_success, args.repair_failure) if args.mode != 'replay' else None
    replay_group = selected_group(args.replay_success, args.replay_failure) if args.mode != 'repair' else None
    if not repair_group and not replay_group:
        command.error('未选中任何数据，请至少为需要执行的阶段开启一个采集分组')
    if repair_group:
        from .observed_bags import main as repair
        dataset = repair([str(args.origin_data_path), '--collector-stages', '--workers', '8',
                          '--command_profile', args.command_profile, '--group', repair_group])
    elif args.mode == 'replay':
        dataset = args.repaired_data_path.resolve()
    else:
        # The combined entry takes an original path even when only replay is enabled.
        source = args.origin_data_path.resolve()
        if not source.exists():
            command.error(f'原始采集路径不存在：{source}')
        try:
            stamp = collection_timestamp(source)
        except ValueError as exc:
            command.error(str(exc))
        dataset = repair_output(REPAIRED_RESULTS, stamp, args.command_profile)

    if not replay_group:
        return
    if not (dataset / 'manifest.json').is_file():
        command.error(f'修复目录缺少 manifest.json：{dataset}')
    replay = Path(__file__).resolve().parents[1] / 'replay' / 'replay_repaired_batch.py'
    os.execv(sys.executable, [sys.executable, str(replay), '--dataset', str(dataset),
                              '--origin_data_path', str(args.origin_data_path.resolve()),
                              '--group', replay_group, '--gui', args.gui])


if __name__ == '__main__':
    main()
