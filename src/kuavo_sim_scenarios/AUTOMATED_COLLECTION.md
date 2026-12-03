# sort_box 自动规划数采

## 一条命令运行

先退出手动仿真和 VR 节点。在宿主机新建终端：

```bash
cd /home/wezley/kuavo-ros-opensource/bimanual_grasp_data_repair
./collect_data.sh
```

默认配置位于 [collect_data.yaml](../../bimanual_grasp_data_repair/config/collect_data.yaml)，当前目标为整批 **50 条成功数据**。每次归档后统计通过任务判定和录包校验的成功条数。

- `resume: true` 且 `origin_data_path` 指向原始批次目录时，直接在该目录续采。路径可相对于仓库根目录，也可使用仓库内的宿主机绝对路径。例如 `bimanual_grasp_data_repair/results/rosbag/auto_sort_box/auto_sort_box_20261126_192857`。续采只使用 `origin_data_path`。
- 已有 47 条成功时再采到 50 条；已达标则直接退出。保留的失败轮占一个归档编号，丢弃的尝试只消耗 seed。中断时已经归档的轮次会被计入。
- 续采会复用原始 `config.json` 中的起始 seed、随机化参数、手势和发布频率。`rounds` 可改为新的总目标。已有数据继续沿用同一时间戳和目录。
- 将 `resume` 设为 `false`，即可用 YAML 里的采样参数在 `data_path` 下新建批次。`resume: true` 时必须填写原批次路径。下次要续采该批时，将其目录填回配置并启用续采。

临时覆盖配置也可以用命令行。例如 `./collect_data.sh --resume false --rounds 10 --seed 1` 新建一批，以 1 为起始 seed 收集 10 条成功数据。`--config 路径` 可指定另一份 YAML；此参数的相对路径从仓库根目录解析。

脚本复用 `kuavo_container_GPU_4be8c937`，容器停止时自动启动，随后在容器中加载工作空间。无需手动启动仿真、相机、Quest 或录制节点。已在 Docker 内时，也可以在 `/root/kuavo_ws/bimanual_grasp_data_repair` 运行 `./collect_data.sh`。

依赖当前已编译的工作空间、GPU/X11、Python `numpy`、`scipy`、`mujoco`、`yaml` 和 ROS。本机已经完成 `mujoco_cpp`、`kuavo_sim_scenarios` 的编译。以后修改了 C++ 观察接口，再在容器 bash 中执行：

```bash
cd /root/kuavo_ws
source installed/setup.bash
source devel/setup.bash
catkin build mujoco_cpp motion_capture_ik kuavo_sim_scenarios --no-deps -j2
```

新批次输出到 `<data_path>/auto_sort_box/auto_sort_box_YYYYMMDD_HHMMSS/`。`data_path` 相对于仓库根目录，当前为 `bimanual_grasp_data_repair/results/rosbag`。时间戳取自本批采集启动时刻，并保存在 `config.json` 的 `collection_timestamp`。成功轮整轮归入 `success/`。失败轮只有在箱子已放入目标盒、双手实际松开且 bag 正常封口时，才整轮归入 `failure/`。其余尝试在收尾时删除整个临时目录，包括 bag、视频、命令、日志和诊断文件。成功轮和保留的失败轮共用连续的归档轮号。一次尝试被丢弃后，下一次沿用该轮号并使用下一个 seed。

每次尝试结束时，终端显示一行。归档时显示轮号、成功或失败和从本次启动起的累计用时（时:分:秒）。丢弃时显示同一轮号的重采提示。例如：

```text
round_0010 箱子入盒失败且不满足录包条件，重新采集
round_0010 箱子入盒成功，当前用时00:18:42
```

文件归属宿主机工作空间用户，可直接编辑和删除。可用终端 Ctrl+C 提前停止采集；中断会通知容器中的采集器收尾，未完成的本轮按同一规则筛选并结束采集。容器本身会保留运行状态；每轮启动的仿真、IK、相机和本次 ROS master 会关闭。

```text
一次采集目录/
  config.json
  summary.json           # 每次尝试的轮号、seed、结果。丢弃时 directory 为 null
  master.log
  success/
    round_0000/
      task_result.txt     # success
      result.json         # 实测结局
      plan.json           # 几何规划、坐标契约、固定手姿
      randomization.json  # 随机化参数和实际采样
      episode_scene.xml   # 该轮独立场景副本
      initial_state.json  # 任务动作开始前的物理步快照、时刻和校验值
      commands.jsonl      # 命令、实际状态、接触力
      simulation.log
      recorder.log
      episode.bag
  failure/
    round_0001/
      task_result.txt     # failure
      result.json         # 失败原因及已有状态
      episode.bag         # 有实测入盒和松手证据且正常封口时保留
      ...                 # 本轮已生成的规划、场景、命令和日志
```

正在执行的本轮暂放在时间戳目录直属的 `round_XXXX/` 中，收尾后再整体移动，避免录制过程中改变文件路径。初始化或规划失败且没有合格录包时，直接删除临时目录。批次的 `summary.json` 记录每次尝试，丢弃轮的 `directory` 为 `null`、`bag_files` 为空，筛选原因见 `failure_bag_retention.reason`。归档轮的 ROS 节点日志在本轮 `ros_logs/`，批次共用的 `master.log` 位于根目录。筛选仅在新一轮收尾时执行。

## 每轮流程（当前）

1. 按 seed 采样左右手抓持位置和箱体桌面初始位置，在本轮目录生成独立场景 XML，再通过 `collect_sort_box.launch scene_file:=...` 启动。箱体位置在创建仿真前写入副本；原模型、桌子、壳体、碰撞和摩擦参数沿用原场景。使用独立 ROS master（默认端口 11361）。
2. 直接启动全身绝对式运控和 IK，固定底盘，腰部四个关节全部参与。没有仅双臂分支，也没有锁定腰部 yaw。初始化仍是四个腰部角度 0°，头部 yaw=0°、pitch=20°。
3. 采集入口的每臂出生姿态为 `[-0.6, 0, 0, -1, 0, 0, 0]` rad，手掌约在 z=0.97 m，避开桌面；按左右手势 YAML 初始化并保持 `open` 的 trigger=0 构型。
4. 等待 `/sim_start`、实际关节、SG100、三路相机出图及头部初始化。读取实际箱子/壳体位姿，对随机抓持点的连续路径进行全身 IK 可达性和碰桌检查，再完成 ARMED/ACTIVE 执行权握手。初始化不录包。
5. 调用 `/data_collector/start_recording` 启动录制，并继续发送准备姿态。等待录制器连上三路图像、关节与手部反馈、SG100 和 TCP 指令、全身 IK 镜像、`/joint_cmd` 与场景状态。所有连接就绪后，再保持至少 1 秒墙钟时间和 1 秒仿真时间。在任务动作开始前的物理步边界保存 `initial_state.json`。回放时用该文件中的 `boundary_ros_s` 定位动作起点，bag 开头的保持阶段用于准备。
6. **连续接近并夹紧 → 抬升 → 前送 → 下放 → 外撤释放 → 上撤 → 静置验证**。接近、下降、夹紧已合成一个弯曲的 reach-to-grasp 动作；内部路径点不触发停车。
7. 按实际跟踪误差平滑调节动作进度。下降前验证箱体旋转后顶点的水平投影进入壳口；释放前确认已经接近内底面（间隙不超过约 12 mm）或已有底部支撑，再逐渐卸载、撤手。必要的物理对齐等候仍会保留，单个门槛等待超过 10 秒判失败。
8. 以 SIGINT 正常封口 bag，再关闭本轮仿真。检查实际入盒、释放后静止、底部支撑和 bag 关键话题，为保留的轮次写入 `task_result.txt` 和 `result.json` 并整轮归档，丢弃其余轮次。每次尝试都更新批次的 `summary.json`。仅最终成功轮计入 `--rounds` 目标；未达标且未中断时继续下一次尝试，达标后退出。

新版自动采集将 `/whole_body_velocity_ik/reference/shm_mirror` 与全身 IK 求解器都设为 500 Hz，每个输出样本保留原始时间戳、序号和 21 维 `q/dq/ddq`。 自动采集的录包进程在收到每帧 IK 时，同时把双臂 `q[7:21]` 和腰腿 `q[3:7]` 转成度，以 `sensor_msgs/JointState` 写入 `/kuavo_arm_traj` 和 `/lb_leg_traj`。两者与该帧 IK 共用消息头和 bag 时间戳，仅写入文件。成功轮归档时校验两个话题的消息数均与 IK 一致。遥操意图 `/mm/teleop_tcp_target` 默认仍以 100 Hz 发布，三路相机按各自渲染频率录制。

封包时检查整个 IK 镜像是否为连续同一接管会话，序号是否逐帧递增、样本是否有效，以及首末样本时间是否覆盖快照与任务动作。实测平均频率须在 475–525 Hz。通过校验的归档轮在 `result.json.reference_recording` 中记录样本数、平均频率、首末序号和最大采样间隔。校验失败后按失败轮保留条件筛选，错误可在批次汇总中查看。旧包沿用当时的采样频率，已有原始记录不会补出缺失的 IK 帧。

## 减少运动卡顿

旧版把每个动作切成 5 段，每小段都使用起止速度为零的五次多项式，导致每个数值路径点反复停车。旧版还直接逐帧累积位置随机增量，并使用约 50 Hz 的物理观察时间驱动约 72 Hz 的目标发布，带来位置阶梯。

v2 使用全程连续的 C2 五次 Hermite 样条，内部路径点继承速度；接触高度和越过壳口的高度使用保形插值，避免全局样条向下过冲。发布默认 100 Hz，物理观察时钟做单调短时插值，重型 JSON 诊断降到约 25 Hz；三路相机在就绪后交给原生 rosbag 录制，目标发布进程不再持续接收图像。

v3 进一步处理前送和下放的协调：

- 胸高/pitch/yaw 意图在抬升末段平滑引入 1.4 秒轨迹前瞻，使腰部在双臂接近伸直之前参与；实际胸部坐标转换继续使用实时反馈。离线全身 IK 使用轻度弯肘偏好，首帧严格保留初始化姿态，偏好在接近阶段逐渐启用。
- 抬升末段重叠少量前移，前送末段在壳沿上方重叠少量下降，避免 X/Z 在两个转角同时归零。下放名义时间为 4.8 秒，兼顾速度和落箱平顺性；真实壳口、落底门控仍保留。
- 跟踪误差前 55 mm 不触发降速，超过后连续下降至最低 0.35 倍，避免原来 35 mm 全量误差减速把正常跟踪延迟放大成整段慢动作。
- 在求 IK 前合并浮点近重复时间点，消除 `4.8` 和 `4.800000000000001` 被重复求解导致的关节/胸部意图跳变。

随机误差也先做时间平滑，再以 C2 曲线采样，避免通过增大白噪声制造跳动。原有在线 IK、速度/力矩限制和 WBC 保持使用，因此实际运动仍受接触和控制约束影响；这里消除的是数值分段造成的反复停顿，不承诺实际机器人永远不减速。

## 执行接口与 SDK 的区别

比赛示例通过旧 SDK 的 `/kuavo_arm_traj` 等接口发送关节轨迹。这里按你的当前启动配置使用新版绝对式运控，它的有效执行入口是原子的 whole-body reference；旧 SDK 手臂话题无法替代这个入口。

因此本采集器的任务执行链为：

```text
箱体实际位姿 → 几何可行性 IK / 名义取放意图
→ 夹紧偏置 + 累积位置/朝向误差
→ /mm/teleop_tcp_target（与 VR 同一个消息和生命周期）
→ 原有 pinocchio_velocity_ik_node（在线 IK、速度/加速度约束、关节轨迹）
→ 原有 WholeBodyIkReference / SHM → 原有 WBC → MuJoCo
```

这一步复用的是现有绝对式遥操链路，**没有另外用旧 SDK 关节话题同时争夺执行权**。没有写入运行中机器人的 qpos、没有重置箱体、没有焊接或吸附箱子。离线求解得到的关节角用于可达性检查和腰部意图；实际执行的关节轨迹由现有在线 IK 生成，实际接触运动由原有动力学产生。

所有末端位置和朝向始终按同一刚体变换处理。规划的 `l_hand_base/r_hand_base` 会通过当前 URDF 的固定变换转换为原控制器 TCP。胸部坐标转换使用**实时实测胸部**，避免离线、在线冗余腰部解不同导致手掌目标偏移。

## 随机化接口（v4）

所有多词命令行参数统一使用下划线，例如 `--cumulative_noise_scale`、`--grasp_std`；开头的 `--` 仍是命令行选项前缀。旧的均值/方差接口和连字符写法不再使用。长度单位为 **m**，角度单位为 **rad**；`std` 表示标准差，`threshold` 填非负的幅度，表示正负对称阈值。

### 搬运过程中的累积漂移

| 噪声类型 | 噪声强度参数及默认值 | 阈值参数及默认值 |
|---|---|---|
| 双手共同位置，世界 XYZ | `--cumulative_common_position_std 0.005 0.005 0.005`，m/√s | `--cumulative_common_position_threshold 0.035 0.035 0.035`，m |
| 双手相对位置，左 TCP 坐标系 | `--cumulative_relative_position_std 0.020 0.020 0.020`，m/√s | `--cumulative_relative_position_threshold 0.100 0.100 0.100`，m |
| 双手共同朝向，世界旋转向量 | `--cumulative_common_rotation_std 0.01 0.01 0.01`，rad/√s | `--cumulative_common_rotation_threshold 0.08 0.08 0.08`，rad |
| 双手相对朝向，左 TCP 旋转向量 | `--cumulative_relative_rotation_std 0.05 0.05 0.05`，rad/√s | `--cumulative_relative_rotation_threshold 0.3 0.3 0.3`，rad |
| 腰部 yaw 意图 | `--cumulative_yaw_std 0.05`，rad/√s | `--cumulative_yaw_threshold 0.3`，rad |

`--cumulative_noise_scale` 默认 **1**，统一乘到这五组的噪声强度上，不改变阈值，也不缩放抓持、夹紧或箱体初始位置随机化。设为 0 关闭五组累积漂移。yaw 阈值按本次要求取 **±0.3 rad**，是目标漂移上限；它不代表实际腰部电机能够转过同样角度，执行仍受全身 IK 和原运控限制。

这里带 `cumulative_` 的 `std` 按给定的 `/√s` 单位表示噪声强度 σ，**不是每次抽样直接使用的标准差**。每 0.05 秒生成独立的零均值高斯增量：

```text
每步增量标准差 = cumulative_*_std × √0.05 × cumulative_noise_scale
累计值[k] = exp(-0.05 / 5) × 累计值[k-1] + 本步高斯增量
```

随后按 0.30 s 时间尺度平滑、按各分量阈值平滑饱和，并连续插值。默认每步增量标准差分别为：共同位置约 **1.118 mm**，相对位置约 **4.472 mm**，共同朝向约 **0.002236 rad**，相对朝向及 yaw 约 **0.011180 rad**。这些值都在平滑、限幅和阶段强度缩放之前。阈值为累积漂移各分量的范围，不是每步高斯增量的截断范围；增量仍服从高斯分布。

相对位置和相对旋转由两手反向各承担一半；共同旋转绕两手中点旋转整个构型。旋转分量是旋转向量，而非三个独立欧拉角。腰部噪声作用于身体朝向意图，与双臂目标一起由全身 IK 求解，没有直接给电机角度叠加扰动。

初始化及录制预热不添加噪声；接近夹紧阶段使用 35% 强度，计划夹紧阶段结束后随轨迹时间在 1.6 秒内平滑增加至完整强度。漂移按实际任务仿真时间持续演化，包含搬运中的对齐等候。5 秒衰减记忆保留了时间相关性，同时避免纯随机游走无约束积累；它是预设的人类操作误差模型，不是接触反馈纠错。

### 每轮固定的抓持、夹紧和箱体初始位置

| 参数 | 分量及单位 | 默认值 |
|---|---|---|
| `--grasp_std X Z` | 零均值抓持偏移的标准差，侧面切向 X 前后 / Z 上下，m | `0.015 0.015` |
| `--grasp_threshold X Z` | 抓持偏移裁剪阈值，各分量限制在 ±阈值内，m | `0.030 0.030` |
| `--pinch_mean` | 每只手向箱内的夹紧命令偏置均值，m | `0.08` |
| `--pinch_threshold` | 夹紧偏置均匀分布的半宽，m | `0.02` |
| `--box_position_std X Y YAW` | 箱体世界 X、Y（m）、绕世界 Z 轴的 yaw（rad）的零均值高斯标准差 | `0.025 0.025 0.05` |
| `--box_position_threshold X Y YAW` | 箱体对称裁剪上限，单位依次为 m、m、rad | `0.05 0.05 0.15` |
| `--target_position_std X Y` | 目标盒世界 XY 的零均值高斯标准差（m） | `0 0` |
| `--target_position_threshold X Y` | 目标盒 XY 对称裁剪上限（m） | `0 0` |

使用自定义 `--noise_profile` 时，当前配置用 `"box_position_yaw_unit": "rad"` 标记这两个三元组的角度单位。历史配置未带标记时按度读取并换算；显式命令行覆盖值始终按弧度读取。

采集时各项均以名义位置或朝向为中心独立抽取零均值偏差。长度标准差 15 mm 输入 `0.015`，箱子 yaw 标准差 3° 输入 `0.05235987756`，上限 9° 输入 `0.15707963268`。当前 YAML 会随机化箱子中心的 XY 和箱子 yaw，目标盒位置固定。

两手分别在箱体侧面中点 `[0,+0.15,0]` 和 `[0,-0.15,0]` 周围采样：左 X、左 Z、右 X、右 Z 均独立，左右手共享所配置的两个标准差及阈值。先抽取 `N(0, std²)`，再逐分量裁剪至 `[-threshold,+threshold]`。裁剪会把超界样本落在阈值端点，因此结果是**裁剪后的高斯样本**，不是重新抽样得到的纯截断正态分布。标准差或阈值为 0 时，该分量为 0。

X 正方向远离机器人，Z 正方向向上。固定的手掌基座标定偏移为 `[-0.065,+/-0.068,+0.045]` m：零随机偏移表示侧面中点的抓持基准，不是把手掌基座原点直接放到箱面中心。真实接触点仍由手掌形状和动力学决定；法向 Y 由名义接近距离和夹紧偏置控制。

每轮的左右夹紧偏置**分别独立**采样 `Uniform(pinch_mean - pinch_threshold, pinch_mean + pinch_threshold)`，随后沿任务阶段渐入和卸载。同一轮中不重新随机抽取；下一轮仍以配置的均值为中心，不能以上一轮为基线继续积累。默认约为每手 **60～100 mm**。`--pinch_mean 0.08 --pinch_threshold 0` 将两手都固定为 80 mm。该偏置是产生夹紧意图的命令偏移，不等于实际穿透距离或夹紧力。`plan.json`、`commands.jsonl` 中的 `pinch_each_m` 按 `[左手, 右手]` 保存。

1 kg 箱子以 `[0.65, 0, 0.752]` m 为中心采样 XY，并绕世界 Z 轴采样 yaw。目标盒以 `[1.05, 0, 0.60]` m 为中心采样 XY。各分量独立抽取零均值高斯后裁剪。旧命令只给箱体两个分量时该项 yaw 按零处理。箱底从桌面上方 2 mm 落稳。规划器沿箱子的实际局部侧面抓取，在搬运中将箱体转正并对准本轮的目标盒。

每次抽样都检查旋转后箱体与目标盒的水平包围范围，箱体须离桌边与壳体至少 5 mm，目标盒整个底面须在桌面上。桌面沿世界 +X 扩展 10 cm，近沿仍为 X=0.45 m，远沿为 X=1.35 m。几何不满足则重新抽样，最多 256 次。每轮的采样参数及实值记录在 `randomization.json`，回放直接使用同轮保存的 `episode_scene.xml`。读取历史归档时，`randomization.json` 中带 `_deg` 后缀的字段始终按度解释，例如 `box_yaw_deg`。


```bash
cd /home/wezley/kuavo-ros-opensource/bimanual_grasp_data_repair

# 默认抓持标准差15mm、阈值30mm；让箱体XY也随机，标准差10/15mm。
./collect_data.sh --resume false --rounds 10 --seed 7 \
  --grasp_std 0.015 0.015 \
  --grasp_threshold 0.030 0.030 \
  --box_position_std 0.010 0.015 0.05235987756 \
  --box_position_threshold 0.030 0.030 0.15707963268 \
  --target_position_std 0.01 0.01 \
  --target_position_threshold 0.03 0.03

# 对照：关闭所有随机项，两手夹紧固定80mm。
./collect_data.sh --resume false --rounds 1 \
  --cumulative_noise_scale 0 \
  --grasp_std 0 0 --box_position_std 0 0 0 --target_position_std 0 0 \
  --pinch_mean 0.08 --pinch_threshold 0

# 单独调整共同位置漂移：sigma=5mm/√s，累计各分量阈值35mm。
./collect_data.sh --resume false --rounds 10 \
  --cumulative_noise_scale 1 \
  --cumulative_common_position_std 0.005 0.005 0.005 \
  --cumulative_common_position_threshold 0.035 0.035 0.035
```

### 人工示范的使用范围

标定只读取原始 `rosbag/2026-11-12/almost_perfect.bag` 和 `inperfect.bag`，没有使用修复轨迹。分析代码为 `scripts/analyze_collect_demos.py`，运行参数为 `config/human_teleop_profile.json`，历史分析图和统计在 `Research-Data_Augmentation/automatic_collection_humanization_2026_11_16/`。

人工两条轨迹的核心搬运区间，实测 TCP 间距约 38 cm、原始末端命令间距中位数约 27 cm；每侧有效内压约 5–6 cm。自动程序结合名义手距、TCP 与手掌基座偏移以及 5 mm 工程余量，得到约 79 mm/手的夹紧中心。名义手掌朝向取自 `almost_perfect` 的 2.4–4.4 秒实际 FK 稳定片段。人工 TCP 源时间戳与录包时间约有 92 秒偏移，分析按接收时间对齐，并用正式关节参考 FK 交叉检查。

v4 的漂移标准差、阈值和抓持标准差按本次指定值设置，不能当作从两条示范精确识别出的统计分布。两条示范也不足以区分意图调整、接触滑移和测量噪声；`inperfect` 的滑移段只用于研究命令变化，没有当作稳定接触真值。

再次运行示范分析脚本时，会更新示范统计、手掌朝向和 `demonstration_estimates`，保留当前配置中的随机化参数，不会覆盖本次设定的标准差、阈值或夹紧均值。

新增的分析结果与恢复研究分开保存，默认位置为 `rosbag/auto_sort_box/analysis/北京时间戳/`：示范统计放在 `human_demonstrations/`，采集质量报告放在 `quality/`。示范脚本可用 `--output` 指定目录；质量报告可用 `--output_dir` 指定目录，`--baseline` 可选。质量报告不会覆盖包内两份历史验证 JSON，也不再假定已删除的旧实验目录存在。

例如，在已加载 ROS 工作空间的容器中分析一次成功或失败的采集（把时间戳和轮号换成实际值）：

```bash
cd /home/wezley/kuavo-ros-opensource
python3 src/kuavo_sim_scenarios/scripts/report_collection_quality.py \
  rosbag/auto_sort_box/auto_sort_box_20261117_160000/success/round_0000
```

### 箱体反馈与虚拟夹持参考

随机抓持及更大的命令误差会让箱子偏移或倾斜。建立双侧接触后，程序把**带夹紧偏置、尚未加随机误差的两手命令**转换到当时箱体的参考系，保存为虚拟夹持锚点。随后根据实际箱体位置及取放目标生成一个共同参考系，再将锚点变回世界系，最后继续加入随机误差。箱体状态只用于反馈，实际箱体运动仍完全由原动力学决定。

共同参考位置跟随箱体，并朝任务目标保持有限超前，补偿有限刚度和接触载荷下的跟踪偏差。超前目标的 XYZ 分量上限为 `[0.10,0.08,0.12]` m，姿态纠偏分量上限为 0.25 rad；带抗积分饱和。整个参考系经过阻尼二阶滤波，平移速度上限 0.15 m/s、加速度上限 0.30 m/s²。这里限制的是超前目标；受限速及滤波延迟影响，记录中的瞬时参考减实际位置可能超过上述目标边界。

不直接跟随箱体瞬时旋转，避免箱体倾斜带着一只手上移、另一只手下移。也不直接把箱体的接触抖动加到末端命令上。测试时发现，仅平滑超前量而直接反馈箱体瞬时平移会引起振荡，因此最终平滑的是**完整共同参考系**。

这个共同刚体变换不改变锚点之间的相对位姿；叠加的相对位置、相对朝向误差仍然保留，不将两手投射到完美接触关系。夹紧和释放时的相对距离变化另行保留。下放后半程将夹紧偏置渐变卸载至搬运值的 35%，落底后再外撤释放，减少大夹紧力将箱体卡在壳沿的问题。原始随机误差、实际共同参考偏移、接触力分别记录，便于研究时区分。

`--rounds N` 指最终成功数据的目标条数。其余多词参数也统一使用下划线：`--publish_hz` 默认 100，`--noise_profile` 可指定另一份配置，`--output_dir` 可显式指定新批次的完整目录，`--startup_timeout` 和 `--master_port` 分别设置启动超时和 ROS master 端口，`--hand_y` 设置名义侧向接近距离。宿主机包装脚本自动传递 `--host_uid`、`--host_gid`，用于文件归属。随机化参数优先使用命令行覆盖值，其余使用配置文件默认值；所有采集均使用全身控制。

`--seed` 设置第一次尝试的随机种子。每次尝试的 seed 等于起始 `--seed` 加之前已完成的尝试次数。归档轮号从 `round_0000` 开始，仅在成功样本或符合保留条件的失败样本写入归档后加一。例如 `round_0010` 使用 seed 898 被丢弃，下一次仍采 `round_0010`，seed 为 899。同一 seed 固定随机参数和噪声过程；闭环任务进度取决于实际接触状态，多线程仿真和控制调度仍存在非确定性，因此同一个 seed 不保证实际轨迹及结局完全相同。

## 录制与成功判定

录制 topic 的唯一配置仍为 `src/demo/examples_code/record_data/record_topics.json`。保留原有条目，新增 `/auto_collect/state`、`/auto_collect/command`、`/odom`。原有的三路 RGB、实际关节、SG100 状态/命令、TCP 目标、whole-body reference 和 `/joint_cmd` 均录入。有些旧接口或深度相机 topic 在此仿真中不发布，rosbag 不会自动为它们生成消息。

新增加的只读物理观察接口 `/auto_collect/state` 从**正在运行的 MuJoCo mjData**读取：箱体/壳体及相关机器人刚体世界位姿、箱体角/线速度、箱子两侧/手掌/桌面/壳体接触法向力，以及手臂碰桌状态。它没有改变模型、控制器或物理状态。

成功需同时满足：

- 旋转后箱子投影在内腔中，贴内壁也可通过。XY 检查给 MuJoCo 软接触留 1 mm 数值容差。
- 箱子最低的四个角都在盒底高度 ±5 mm 范围内，四角高差至多 5 mm。只有一条边落地、另一侧搭在盒沿，或整个箱子横跨盒沿，均判失败。
- 实际底部支撑法向力 >2 N，双手接触力合计 <0.25 N；
- 线速度 <0.025 m/s、角速度 <0.12 rad/s，连续稳定至少 1.5 秒；
- bag 正常封口、关键 topic 齐全。

**哪些失败轮保留 bag？** 下放和收尾时，箱子中心相对盒子中心在盒子局部 X、Y 方向上的偏差各允许到 50 mm。这个范围允许部分搭边的放置样本进入失败集。采集器核对以下证据：

1. 下放时，箱子中心在上述范围内，双手仍各有至少 0.5 N 的接触力。此时盒底已承重超过 2 N，或箱子最低点离盒底不足 80 mm。80 mm 用于事后筛选；规划器执行松手时仍采用 12 mm 的高度条件或盒底承重条件。
2. 轨迹真正越过允许释放的时间点后，在外撤阶段，指令手距和实测手距相对释放前都至少增大 10 mm。SG100 保持采集预设手型，此处用双臂向外张开判断松手。
3. 收尾时，箱子中心仍在上述范围内，盒底支撑力大于 2 N，两手对箱子的接触力合计小于 0.25 N。

若任务已通过完整的物理成功判定，随后因缺少录制话题等原因转为失败，也保留已封口的包，并在 `result.json` 记录对应错误。

例如，双手松开后，箱子一侧落底、另一侧仍搭在盒沿，满足上述条件的已封口 bag 会保留在 `failure/`，可用于研究放置失误。若抬升中掉箱、箱子落在盒外或双臂未能实际松开，该轮的 bag、视频、命令和诊断文件随整个临时目录一起删除。

`commands.jsonl` 使用世界坐标、米和弧度，记录名义手掌位姿、带夹紧/误差的命令、实际手掌位姿、箱体位姿、真实接触力、实际关节与正式参考关节，以及任务进度、共同纠偏和 yaw 漂移。`/mm/teleop_tcp_target` 则保留控制器要求的胸部/会话坐标契约。`source=synthetic_quest_style` 标明它是自动合成数据。`plan.json` 记录手掌基座到控制 TCP 的固定变换；两者不能混为同一个测量点。

## 改动与验证记录

版本演进、历史实验与本次整理统一见 [SCENE_COLLECTION_CHANGES.md](SCENE_COLLECTION_CHANGES.md)。运控迁移和当前校验差异见 [CONTROL_CHANGES.md](CONTROL_CHANGES.md)。

数值检查：

```bash
cd /root/kuavo_ws
python3 -m unittest discover -s src/kuavo_sim_scenarios/tests -p test_sort_box_planning.py
python3 -m unittest discover -s src/kuavo_sim_scenarios/tests -p test_collection_randomization.py
python3 -m unittest discover -s src/kuavo_sim_scenarios/tests -p test_collection_cli.py
python3 -m unittest discover -s src/kuavo_sim_scenarios/tests -p test_collection_archiving.py
python3 -m unittest discover -s src/kuavo_sim_scenarios/tests -p test_collection_report_paths.py
```

覆盖噪声采样频率独立性、C2 连续性、路径高度无过冲、非倒退观察时钟、共同视觉变换保持相对命令误差、真实入盒判定，以及 v3 的近重复时间点、转角非零速度、胸部前瞻、初始化保持、随机位置对准壳体、独立高斯流、参数校验、拒绝采样、源文件不变和场景副本实际 MuJoCo 加载。

归档与报告测试覆盖成功/失败分类、失败 bag 筛选、未封口文件清理、重名保护、逐轮汇总和历史目录兼容。归档测试需先加载 ROS Python 环境。
