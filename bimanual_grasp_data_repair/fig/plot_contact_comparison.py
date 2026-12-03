"""Plot paired MuJoCo observations and the pre-IK target poses saved by episode repair.

From the research directory: python3 fig/plot_contact_comparison.py
The replay archive carries both measured arm trajectories on the original bag clock.
The repair export supplies the original/repaired TCP commands in the common torso
frame. Its unchanged sensor stream is used by the repair to fit the contact prior.
"""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.repair.joint_ik import arm_fk
from src.repair.paths import DEFAULT_PROFILE, REPAIRED_RESULTS, repair_output


DEFAULT_ARCHIVE = repair_output(REPAIRED_RESULTS, "20261117_155536", DEFAULT_PROFILE)
LEGACY_ARCHIVE = REPAIRED_RESULTS / "auto_sort_box_20261117_155536_repaired"
if not DEFAULT_ARCHIVE.exists() and LEGACY_ARCHIVE.is_dir():
    DEFAULT_ARCHIVE = LEGACY_ARCHIVE
DEFAULT_ROUND = DEFAULT_ARCHIVE / "success/round_0012"
OUTPUT = ROOT / "results/figures"
VARIANTS = ("original", "repaired")
COLORS = {"original": "#414951", "repaired": "#0075b8"}
NAMES = {"original": "修复前", "repaired": "修复后"}
Y_LABELS = ("两末端相对距离 / mm", "两末端相对旋转角 / °")


def pose_metrics(position, rotation):
    """Inter-TCP separation and principal angle of R_left.T @ R_right."""
    delta = position[:, 1] - position[:, 0]
    relative = rotation[:, 0].transpose(0, 2, 1) @ rotation[:, 1]
    return np.column_stack((1000 * np.linalg.norm(delta, axis=1),
                            np.rad2deg(Rotation.from_matrix(relative).magnitude())))


def reference_metrics(matrix):
    pose = np.asarray(matrix)
    return (1000 * np.linalg.norm(pose[:3, 3]),
            np.rad2deg(Rotation.from_matrix(pose[:3, :3]).magnitude()))


def load_curves(directory, replay_path):
    episode_id = "/".join(directory.parts[-3:])
    report = json.loads((directory / "report.json").read_text())
    if report["status"] != "repaired":
        raise ValueError(f"{episode_id} 没有通过修复验收")
    kin = report["kinematics"]
    # For a gapped episode compare a single uninterrupted core on both zoom plots.
    spans = [(s["start_s"] + s["ramp_s"], s["end_s"] - s["ramp_s"])
             for s in kin["command_segments"] if s.get("core_frames", 0) > 0]
    if not spans:
        raise ValueError("本轮没有去除过渡段后的搬运核心区间")
    core = max(spans, key=lambda pair: pair[1] - pair[0])
    command = {}
    with np.load(directory / "train_actions.npz", allow_pickle=False) as data:
        time = data["tcp_time_s"]
        if int(data["bag_start_ns"]) != report["bag_start_ns"] or np.any(np.diff(time) <= 0):
            raise ValueError("TCP 指令时间与本轮报告不一致")
        for variant, suffix in zip(VARIANTS, ("_original", "")):
            pos = data["tcp_position" + suffix]
            quat = data["tcp_quaternion_xyzw" + suffix]
            valid = (data["tcp_valid"] & np.isfinite(pos).all(axis=(1, 2))
                     & np.isfinite(quat).all(axis=(1, 2)) & (np.linalg.norm(quat, axis=2) > 0).all(axis=1))
            values = np.full((len(time), 2), np.nan)
            matrices = Rotation.from_quat(quat[valid].reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
            values[valid] = pose_metrics(pos[valid], matrices)
            command[variant] = (time, values)
    observed = {}
    with np.load(replay_path, allow_pickle=False) as data:
        if data["episode_id"].item() != episode_id:
            raise ValueError("回放轨迹与指令目录属于不同轮次")
        for variant in VARIANTS:
            t = data[variant + "_time_s"]
            q = data[variant + "_q_rad"]
            if (q.shape != (len(t), 14) or not np.isfinite(t).all() or len(t) < 2
                    or np.any(np.diff(t) <= 0) or t[0] > core[0] or t[-1] < core[1]):
                raise ValueError(f"{variant} 回放时间或双臂关节数据无效")
            poses = arm_fk(q)
            observed[variant] = (t, pose_metrics(poses[:, :, :3, 3], poses[:, :, :3, :3]))
    return (observed, command, core, reference_metrics(kin["prior"]["reference_right_in_left"]),
            reference_metrics(kin["command_reference_right_in_left"]))


def plot_curve(axis, series, metric, variant, is_command, window):
    t, values = series
    keep = (t >= window[0]) & (t <= window[1])
    if not keep.any():
        raise ValueError("绘图时段内没有可用采样")
    # NaNs also interrupt the line at gaps in either the recorded or replayed stream.
    t, values = t[keep], values[keep, metric]
    gaps = np.flatnonzero(np.diff(t) > .1) + 1
    axis.plot(np.insert(t, gaps, np.nan), np.insert(values, gaps, np.nan),
              color=COLORS[variant], linewidth=1.75 if variant == "original" else 1.35,
              linestyle=(0, (5, 2.5)) if is_command else "-",
              label=f"{NAMES[variant]} · {'遥操命令' if is_command else '回放实测'}")


def style_axis(axis, metric, window):
    axis.set(xlim=window, ylabel=Y_LABELS[metric])
    axis.grid(True, color="#dce0e4", linewidth=.65)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)


def render(directory, replay_path, output):
    observed, command, core, prior, command_target = load_curves(directory, replay_path)
    name = directory.name
    episode = f"{directory.parents[1].name} / {directory.parent.name} / {name}"
    installed = {font.name for font in font_manager.fontManager.ttflist}
    families = ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "Microsoft YaHei", "PingFang SC")
    family = next((name for name in families if name in installed), None)
    if family is None:
        raise RuntimeError("请安装 Noto Sans CJK 字体后再运行绘图脚本")
    plt.rcParams["font.family"] = family
    plt.rcParams.update({"font.size": 10, "font.weight": "medium", "axes.titleweight": "medium",
                         "axes.labelweight": "medium", "axes.unicode_minus": False, "figure.facecolor": "white",
                         "axes.edgecolor": "#9098a2", "text.color": "#29313b",
                         "axes.labelcolor": "#38414c", "axes.labelpad": 6, "legend.frameon": False})
    output.mkdir(parents=True, exist_ok=True)
    t = command["original"][0]
    window = (0., t[-1])
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
    for metric, axis in enumerate(axes):
        axis.axvspan(*core, color="#eaf1f6", zorder=-1)
        for variant in VARIANTS:
            plot_curve(axis, observed[variant], metric, variant, False, window)
            plot_curve(axis, command[variant], metric, variant, True, window)
        style_axis(axis, metric, window)
    axes[-1].set_xlabel("相对原始 bag 起点时间 / s")
    fig.suptitle("全程双手末端相对位姿", x=.085, y=.985, ha="left", fontsize=16, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.975, .982), ncol=4, columnspacing=1.2)
    fig.subplots_adjust(left=.085, right=.972, top=.89, bottom=.145, hspace=.22)
    fig.text(.085, .028, f"{episode}     浅蓝底纹为搬运核心区间（{core[0]:.2f}–{core[1]:.2f} s）",
             fontsize=9, color="#52606d")
    save(fig, output / f"{name}_01_cmd_vs_real.png")

    for is_command, series, number, title, filename in (
        (False, observed, "02", "搬运核心区间的回放实测", "compare_real_spatial_relationship"),
        (True, command, "03", "搬运核心区间的遥操命令", "compare_spatial_relationship_cmd"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for metric, axis in enumerate(axes):
            for variant in VARIANTS:
                plot_curve(axis, series[variant], metric, variant, is_command, core)
            axis.axhline(prior[metric], color="#c74342", linestyle=(0, (6, 3)), linewidth=1.25,
                         label="实测拟合参考（非真值）")
            style_axis(axis, metric, core)
            axis.set_title(("相对距离", "相对朝向角度")[metric], fontsize=11)
            axis.set_xlabel("相对原始 bag 起点时间 / s")
        fig.suptitle(title, x=.075, y=.981, ha="left", fontsize=15, fontweight="bold")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
                   bbox_to_anchor=(.975, .985), ncol=3)
        fig.subplots_adjust(left=.075, right=.972, bottom=.22, top=.79, wspace=.22)
        note = (f"遥操夹紧目标 {command_target[0]:.1f} mm、{command_target[1]:.1f}°"
                if is_command else "实线由两次回放的实测双臂关节角经 FK 得到")
        fig.text(.075, .042, f"{episode}     {note}", fontsize=9, color="#52606d")
        save(fig, output / f"{name}_{number}_{filename}.png")


def save(fig, path):
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-dir", type=Path, default=DEFAULT_ROUND)
    parser.add_argument("--replay", type=Path, help="回放实测双臂关节轨迹 NPZ")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    trace = args.replay or OUTPUT / "data" / f"{args.round_dir.name}_replay.npz"
    render(args.round_dir.resolve(), trace, args.output)
