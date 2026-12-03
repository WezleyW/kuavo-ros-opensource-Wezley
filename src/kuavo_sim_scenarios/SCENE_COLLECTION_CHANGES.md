# 数采场景使用说明与自动化数采改动记录

整理日期：2026-11-17。以下基于当前源码、启动文件、参数文件和已有验证记录盘点；不是本次重新执行全部仿真所得的成功率报告。`Research-Data_Augmentation/` 原有内容不在本次检查/修改范围内。

运控与遥操以本机 `kuavo-ros-control` 快照为基线，本包提供场景、启动参数、初始化工具和独立的自动数采入口。基线之后还有手势配置、MuJoCo 相机和任务观察等更新；当前对齐清单有 3 处哈希与源码不同，具体范围及核对结果见 [运控改动记录](CONTROL_CHANGES.md)。新绝对式流程见 [新版绝对式 IK 启动与操作](CONTROL_CHANGES.md#新版绝对式-ik-启动与操作)。

原 `README.md` 的场景和遥操说明、`CAMERAS.md` 的仿真相机说明已合并到本文。

## 启动与遥操

宿主机新建终端，进入 GPU 容器：

```bash
cd /home/wezley/kuavo-ros-opensource
./docker/run_with_gpu.sh
```

在容器的 zsh 中加载环境：

```zsh
cd /root/kuavo_ws
source devel/setup.zsh
export ROBOT_VERSION=400062
export KUAVO_RUNTIME_PARTITION=0  # 本机 Docker 使用原库的关闭 CPU 分区开关
```

### 单桌箱子入壳场景 sort_box

在已加载环境的容器终端启动，新版绝对式：

```zsh
roslaunch kuavo_sim_scenarios sort_box.launch \
  use_whole_body_ik_reference:=true \
  initial_knee:=0 initial_leg:=0 \
  initial_waist_pitch:=0 initial_waist_yaw:=0 \
  initial_head_yaw:=0 initial_head_pitch:=20
```

普通运控/增量式启动时省略 `use_whole_body_ik_reference:=true`，其余初始化参数可继续使用。遥操节点的启动命令与 `box_carry` 相同；三路相机及新版绝对式 grip 录包也沿用同一封装。上面的场景启动命令仅启动仿真；自动取放使用[自动采集脚本](../../bimanual_grasp_data_repair/collect_data.sh)。

### 普通运控与增量式遥操

终端 1：

```zsh
roslaunch kuavo_sim_scenarios box_carry.launch \
  initial_knee:=10 initial_leg:=-10 \
  initial_waist_pitch:=0 initial_waist_yaw:=0 \
  initial_head_yaw:=0 initial_head_pitch:=20
```

同一容器新终端：

```zsh
cd /root/kuavo_ws
source devel/setup.zsh
export ROBOT_VERSION=400062
export KUAVO_RUNTIME_PARTITION=0  # 本机 Docker 使用原库的关闭 CPU 分区开关
roslaunch noitom_hi5_hand_udp_python launch_quest3_ik.launch \
  ip_address:=10.42.0.132 robot_version:=400062 wheel_ik:=true \
  ctrl_arm_idx:=2 ee_type:=heiman control_torso:=true \
  enable_head_control:=false use_cpp_incremental_ik:=true \
  use_incremental_hand_orientation:=false lock_knee_leg:=true \
  reset_joint_to_default:=false
```

原库当前每次实际按下 X+A 都在准备 / 跟随间切换；进入跟随后，按住对应手的内侧 grip 移动手臂，食指扳机控制 SG100 构型插值。再次按 X+A 会返回准备状态。

启动时的位姿初始化由上述六个参数完成。普通 MPC 模式运行后若需重新调整四关节和头部，可使用现有工具 `rosrun kuavo_sim_scenarios set_robot_pose.py --joints 10 -10 0 0 --head 0 20`；工具使用命令行目标，不读取本次 launch 的初始化参数。根目录旧包装脚本 `set_robot.sh` 当前已不存在。

### 新整身绝对式遥操

先退出另一套仿真和 VR。终端 1：

```zsh
roslaunch kuavo_sim_scenarios box_carry.launch \
  use_whole_body_ik_reference:=true \
  initial_knee:=10 initial_leg:=-10 \
  initial_waist_pitch:=0 initial_waist_yaw:=0 \
  initial_head_yaw:=0 initial_head_pitch:=20
```

`absolute_ik:=true` 是同一选项的兼容写法。后续启动 `quest_velocity_ik.launch`，详见 [新版绝对式 IK 启动与操作](CONTROL_CHANGES.md#新版绝对式-ik-启动与操作)。

#### 右摇杆下拉：前三关节回到初始位置并锁定

新版绝对式进入跟随、腰部总开关开启后，单独长按右摇杆向下（超过 0.8、持续超过 100 次手柄回调）会停止 knee、leg、waist_pitch 的人体跟随，将它们平滑送回本次启动的 `initial_knee`、`initial_leg`、`initial_waist_pitch`。全部为 `0` 时即回到零位。waist_yaw 和双臂继续按原逻辑工作，头部不受此操作影响。

回位仍由同一套整身 IK 产生指令，使用现有位置、速度、加速度和制动约束；回位期目标速度上限为 0.15 rad/s（约 8.6°/s，已有更低限值优先）。参考角误差不超过 0.001 rad、实际角误差不超过 0.005 rad（约 0.29°）、参考及实际速度均不超过 0.01 rad/s（约 0.57°/s），连续稳定 0.2 秒后进入锁定。不会仅凭参考轨迹走完就宣布实际到位。

摇杆回中再向上长按可取消回位或解锁，重新以当前姿态建立前三关节跟随基准。腰部总开关关闭、跟随停止、输入超时、执行权丢失或故障时，不继续执行回位，沿用已有停止保护；重新获得有效跟随权限后，若位置锁仍被选中，会重新回到初始目标再锁定。X+A 的整身准备动作仍采用原逻辑。

可在另一容器终端查看阶段：

```zsh
rostopic echo /whole_body_velocity_ik/torso_lock_state
```

`returning` 表示回位或等待实际反馈稳定，`locked` 表示已到位锁定，`following` 表示未选择前三关节位置锁，`suspended` 表示选择了锁但当前无执行权限。此功能仅在本包新版绝对式且 `use_scene_initial_pose:=true` 时启用；普通 MPC/增量式及关闭初始姿态封装时保留原来的锁定逻辑。需要重启仿真和绝对式遥操节点加载本次参数与程序。

### 自动双臂抱箱入壳采集

在宿主机仓库根目录运行 `./bimanual_grasp_data_repair/collect_data.sh --resume false --rounds 10 --seed 1`，自动启动 `sort_box`、相机和全身绝对式 IK（腰部 yaw 开放），完成初始化后录制并执行任务，直到获得 10 条最终成功数据。失败轮按放置和松手情况整轮保留或丢弃，随后用下一 seed 继续尝试。抓持随机化、平滑累计误差、成功/失败归档见本文第 5–6 节，完整命令与参数见 [AUTOMATED_COLLECTION.md](AUTOMATED_COLLECTION.md)。

每轮的 `initial_state.json` 保存正式动作开始前的物理快照。`result.json` 中的 `reference_recording` 给出封包后实测的全身 IK 参考频率、首尾序号及帧数。原包与修复包回放共用该轮采集快照。不同模型之间的策略测评使用独立的测评初态库，以种子配对。核对物理起点时比较 `physics_sha256`，核对录制频率时查看 `measured_hz`。旧批次的处理方法见[研究目录回放说明](../../bimanual_grasp_data_repair/README.md)。

## 1. 当前代码入口及保留理由

| 文件/目录 | 当前用途 | 处理结论 |
|---|---|---|
| [collect_data.sh](../../bimanual_grasp_data_repair/collect_data.sh) | 宿主机进入 GPU Docker、加载 ROS 工作空间、传递采集参数与宿主机 UID/GID、转发中断 | 保留，自动数采总入口 |
| `src/kuavo_sim_scenarios/launch/` | 基础、SG100 基础、双桌搬箱、单桌装箱、自动数采及 VR 录制启动封装 | 保留，运行依赖 |
| `scripts/initialize_head_pose.py` | 等反馈与控制就绪后初始化头部角度，完成后退出 | 保留 |
| `scripts/set_robot_pose.py` | 普通 MPC 模式的四关节/头部命令工具 | 保留，不能因根目录旧包装脚本不在而删除 |
| `scripts/collect_sort_box.py` | 逐轮调度、模拟 Quest 命令、录制服务、任务筛选与成功/失败归档 | 保留 |
| `scripts/sort_box_planning.py` | 私有 MuJoCo FK、离线全身 IK、连续名义路径、累积噪声、物理成功判定 | 保留 |
| `scripts/collection_randomization.py` | 独立随机流、抓持/箱体采样、几何检查、每轮独立 XML | 保留 |
| `scripts/analyze_collect_demos.py` | 从两条原始人工数据提取自动数采的几何/命令统计 | 保留；它服务自动数采标定，不是修复原始数据 |
| `scripts/report_collection_quality.py` | 已完成采集的质量统计，支持成功/失败分类目录及历史平铺目录 | 保留；新增输出独立保存到自动数采 analysis 目录，保留旧证据 |
| `scripts/verify_alignment.py` 与两个模型/源码清单 | 核对源库对齐与保留模型 | 保留；属于运控可追溯性，不是普通运行日志 |
| `tests/` | 场景、相机、初始化、噪声、CLI、归档与报告路径回归 | 保留；手动测试不必由 CMake 调用才能有用 |
| `src/mujoco/utils/cpp_offscreen_camera/` | 实际 RGB 相机渲染 | 保留，CMake 正在编译 |
| `src/mujoco/src/TaskObserver.h` | 读取运行中 MuJoCo 状态/接触，供自动数采判定 | 保留，由 `mujoco_node.cc` 调用 |
| `src/demo/examples_code/record_data/vr_rosbag_recorder.py` | 中指 grip 手势、分段管理、ROS 录制节点的合并实现 | 保留 |
| `record_topics.json`、`rosbag_tool.py` | 唯一话题清单及现有手动录制/回放工具 | 保留，不能因自动录制另有进程管理而删除 |

## 2. 场景与机器人模型

`simulation.launch` 是轻量封装，根据 `scene` 选择模型 XML，再使用原运控启动入口。

| 入口 | 机器人/场景 | 当前实体布置 |
|---|---|---|
| `basic.launch` | S62 原 `scene.xml` | 原基础环境；默认关闭三路 RGB |
| `basic_heiman.launch` | 400062 SG100，`scene_heiman.xml` | 比赛碰撞模型基础环境；默认开启三路 RGB |
| `box_carry.launch` | 400062，`scene_box_carry.xml` | 两桌相互 90°，各长 1.60 m、宽 0.50 m、桌面高 0.60 m；近桌沿距底盘中心 0.45 m；远长边有高 0.20 m、厚 0.02 m 挡板；纸箱为 0.40 m 立方体、0.5 kg |
| `sort_box.launch` | 400062，`scene_sort_box.xml` | 单桌 X 深 0.90 m、Y 长 1.20 m、高 0.60 m；0.30 m 立方体箱、1 kg；目标敞口壳体外形 0.40×0.40×0.15 m，壁与底厚 0.02 m，内腔 0.36×0.36 m |
| `collect_sort_box.launch` | 自动数采专用封装 | 同一 sort_box，启用新绝对式全身 IK、相机与只读观察器，禁用 VR 录制手势节点以免双录制器竞争 |

SG100 场景包含 `biped_s400062_icra.xml`，保留比赛碰撞模型与 task2 的接触设置。场景物体 `contype=1`、`conaffinity=11`；桌/壳摩擦为 `1.2 0.01 0.001`，箱体为 `1.0 0.01 0.001`；`solref=0.01 1`、`solimp=0.95 0.99 0.001`；求解使用 `implicitfast`、`elliptic`、`impratio=10`、`noslip_iterations=10`。箱子使用三 slide 加一 ball 关节，避免原仿真零初始化额外 qpos 时把 freejoint 的箱子放到世界原点。

`models/biped_s62/xml/scene_box_carry.xml` 当前不由场景封装选用，但存在于 `PRESERVED_MODELS.json` 中，不能仅凭未被 launch 引用就当作临时产物删除。

### sort_box 布置与模型修改

机器人沿世界 +X 方向面对桌上的箱子和壳体，源 XML 的箱子与壳体均居中于 Y=0。纸箱名义中心为 `(0.65, 0, 0.752)` m，底面高于桌面 2 mm；壳体外轮廓中心 X=1.05、Y=0，固定在桌面。箱子近侧面距近桌沿 5 cm，远侧面与壳体近侧面间隔 5 cm；壳体名义远沿距新桌面远沿 10 cm。

壳体由底板、四块壁板构成，内部净开口 36×36 cm、内部深度 13 cm，可容纳 30×30 cm 的箱子底面；放到底后，箱子顶面会比壳口高 17 cm。壳体固定，箱子可自由平移与转动，支持真实碰撞搬放。

场景文件为 `src/kuavo_assets/models/biped_s400062/xml/scene_sort_box.xml`，入口为 `src/kuavo_sim_scenarios/launch/sort_box.launch`。仅修改场景 XML 和 launch 映射无需重新编译运控或 MuJoCo，重启仿真加载场景即可。

400062 的搬箱场景为 `src/kuavo_assets/models/biped_s400062/xml/scene_box_carry.xml`。桌箱布局和碰撞资产留在模型目录；控制器代码不包含场景专用处理。SG100 使用源库在 MuJoCo 内集成的桥接，以及 VR 端 `sg100_teleop`，无需再运行 `sg100_competition_bridge`。

## 3. 场景初始化与相机

### 两种模式共用的初始姿态参数

六个 `initial_*` 参数都是场景封装提供的 launch 参数，单位为度，默认均为 `0`。`basic.launch` 和 `basic_heiman.launch` 同样支持。

| 参数 | 含义 |
|---|---|
| `initial_knee` | knee 关节初始角度 |
| `initial_leg` | leg 关节初始角度 |
| `initial_waist_pitch` | 腰部 pitch 初始角度 |
| `initial_waist_yaw` | 腰部 yaw 初始角度 |
| `initial_head_yaw` | 头部 yaw 目标角度，范围 `[-30,30]` |
| `initial_head_pitch` | 头部 pitch 目标角度，范围 `[-25,25]` |

四关节通过原库已有的 `/simulation_initial_lower_arm_joint_state` 在仿真创建时直接设置；该数组的其余 14 个双臂初始角度沿用封装的零位设置。头部通过原库 `/robot_head_motion_data` 接口，在控制器完成启动后自动运动到目标，不改写运控或 IK。头部节点只发送头部指令，反馈在目标 3° 内、速度低于 5°/s 且稳定 0.5 秒后退出；启动后至少观察 1 秒，等待上限 120 秒。

看到“头部初始化完成”后再启动 VR；`rosparam get /scene_initial_head_pose/completed` 应为 `true`。遥操中保留 `enable_head_control:=false` 可避免 VR 头部跟随覆盖该目标。无需再运行位姿设置工具，新版整身绝对式也不使用 `/lb_leg_traj` 初始化。

如需使用原库的启动姿态，并跳过自动头部初始化：

```zsh
roslaunch kuavo_sim_scenarios box_carry.launch \
  use_scene_initial_pose:=false
```

新版绝对式可同时加 `use_whole_body_ik_reference:=true`。`use_scene_initial_pose:=false` 时，上述六个初始化参数都不应用。

### 自动采集初始姿态

自动数采初始化四个下肢/腰部关节均为 0°，头部 yaw=0°、pitch=20°。为避免手臂从零位向桌面内扫过，每臂使用 `[-0.6,0,0,-1,0,0,0]` rad 作为抬臂出生姿态。SG100 按左右 `sg100_*_gesture.yaml` 的 `open`、trigger=0 构型初始化并保持。

### 比赛分支三路 RGB 相机

来源：`LejuRobotics/kuavo-ros-opensource` 的
`opensource/openlet_embodied_ai_challenge_2026`，提交
`62de744c3de933ad269833a3d39545481e316ecf`。

最初从比赛分支迁入的是相机渲染与图像发布，没有直接迁入其任务规划、自动评分或批量采集程序。
`OffscreenCameraRenderer.cpp/.h` 仍与上述固定提交逐字节一致；`mujoco_node.cc`
在相机生命周期接入后，还增加了右腕 RGB 旋转和自动数采的只读任务状态观察。
当前自动数采是本仓库另行实现的入口，详见 [自动采集说明](AUTOMATED_COLLECTION.md)；
源码对齐记录见 [运控改动记录](CONTROL_CHANGES.md)，自动采集执行链与后续改动见本文第 5 节。

#### 启动

在 GPU 容器中沿用当前启动方式：

```zsh
cd /root/kuavo_ws
source devel/setup.zsh
export ROBOT_VERSION=400062
export KUAVO_RUNTIME_PARTITION=0

roslaunch kuavo_sim_scenarios box_carry.launch \
  use_whole_body_ik_reference:=true \
  initial_knee:=10 initial_leg:=-10 \
  initial_waist_pitch:=0 initial_waist_yaw:=0 \
  initial_head_yaw:=0 initial_head_pitch:=20
```

`box_carry.launch`、`basic_heiman.launch` 和 `sort_box.launch` 默认 `enable_cameras:=true`，
增量式/MPC 和新版绝对式共用这套相机功能。无需为相机再开一个节点。
`basic.launch` 使用原 S62 模型，该模型没有这三台命名相机，因此默认关闭。
在启动命令中加 `enable_cameras:=false` 可关闭相机渲染。
相机开关在仿真进程启动时读取，修改后需重启仿真。

迁入或修改相机 C++ 代码后需要重新编译，并重启仿真：

```zsh
catkin build mujoco_cpp kuavo_sim_scenarios --no-deps
```

运行环境沿用 `docker/run_with_gpu.sh` 的 GPU 与 X11 显示配置。这份比赛实现使用
GLX 离屏缓冲，仍需要可访问的 `DISPLAY`；它没有去掉原来的 MuJoCo 窗口。

#### 输出与录制

| 模型相机 | 原始 RGB | JPEG 压缩话题 |
|---|---|---|
| `cam_h` | `/cam_h/color/image_raw` | `/cam_h/color/image_raw/compressed` |
| `cam_l` | `/cam_l/color/image_raw` | `/cam_l/color/image_raw/compressed` |
| `cam_r` | `/cam_r/color/image_raw` | `/cam_r/color/image_raw/compressed` |

三路均为 640×480、目标 30 Hz。原始图像类型为 `sensor_msgs/Image`，编码 `rgb8`；
JPEG 由 `image_transport` 的 `compressed_image_transport` 插件按订阅需要生成，
类型为 `sensor_msgs/CompressedImage`。

右腕 `cam_r` 的 RGB 在发布前旋转 180°，修正原来的倒置画面；原始话题和
JPEG 压缩话题使用同一张已旋转图像，后续录制的 rosbag 也使用这个方向。
头部和左腕保持原来的方向。更新并编译 `mujoco_cpp` 后，重启仿真生效。

相机运行于独立渲染线程，使用私有 OpenGL 上下文。
同一轮的三张图使用同一份完整 `mjData` 快照和同一个 ROS 时间戳。
快照包括机器人、SG100 手指、箱子等动态物体；渲染与 JPEG 编码不持有物理步进锁。
相机附着位置和方向沿用比赛模型，随头部/手腕运动，初始手臂垂下时腕部画面可能包含本体。

`record_topics.json` 已包含这三路压缩话题。先启动仿真和绝对式遥操，再使用
原来的双中指 grip 启停录包即可。录制器不再需要额外的图像采集菜单。

```zsh
rostopic hz /cam_h/color/image_raw/compressed
rostopic hz /cam_l/color/image_raw/compressed
rostopic hz /cam_r/color/image_raw/compressed
rqt_image_view
```

启动日志应出现 `[TaskCamera] Configured 3 RGB cameras` 和
`[TaskCamera] Offscreen renderer ready`。视角预览可在 `rqt_image_view` 中选择
原始或压缩图像话题。

当前这套迁入的相机路径只发布三路 RGB；没有新增三路深度图、点云或 CameraInfo。
原有光线投射深度模块与这三路 RGB 分开；旧清单里的 `/camera/...` 名称不会因此自动产生数据。

#### 验证方法与迁入时的结果

在已加载工作空间的 GPU 容器中执行：

```zsh
python3 src/kuavo_sim_scenarios/tests/camera_runtime_check.py
python3 src/kuavo_sim_scenarios/tests/camera_runtime_check.py --mpc
```

测试使用独立 ROS Master、ROS 传输的测试参考接口和 `/tmp` 目录；不会连接默认 Master，
也不会操作或删除用户的 rosbag。检查三路图像解码、尺寸/编码、非空画面、共同时间戳、
录制期间的实际图像/关节消息频率、bag 索引、头部运动对应的视角变化。
绝对式用模拟 grip 验证已有录包管理节点，普通模式直接使用原生 `rosbag record`。

原始比赛快照、迁入前文件、代码差异与当时验证结果保存于本机
`/home/wezley/kuavo-alignment-backups/competition-rgb-cameras-y3ixxhaw`。

以下为迁入时的本机验证记录，本次文档合并未重新运行相机仿真：

两种模式均输出约 30 Hz 三路 JPEG，实际 bag 内关节反馈约 500 Hz，
图像可解码且随头部运动变化；绝对式模拟 grip 完成开始、保存暂停，三路时间戳匹配。
5 组 launch 参数和 12 项既有录包/手势回归通过，模型快照不变。
当时容器在 SIGINT 退出时仍会出现 nodelet-manager 包装进程超时警告；关闭相机的基线
也能复现，新增 RGB 线程已打印正常退出，没有为迁移修改原库运控关停逻辑。

## 4. 录制方式

唯一话题清单为 `src/demo/examples_code/record_data/record_topics.json`，供手动、VR 和自动采集使用。清单包含三路 RGB、`/sensors_data_raw`、SG100 状态/指令、`/mm/teleop_tcp_target`、新绝对式 SHM 镜像、`/joint_cmd`、自动采集状态/命令等；自动规划采集时，录包进程从每帧全身 IK 参考直接写入 `/kuavo_arm_traj` 和 `/lb_leg_traj` 两路训练动作。手动或 VR 录制仍取决于 ROS 上的实际发布者。清单里没有发布者的 topic 不会自动产生 bag 消息。

### 绝对式 VR 按键录包

新版绝对式场景默认启动 `vr_rosbag_recorder` 管理节点，等待手势后才真正开始录包；无需另外打开手动录制菜单。双手同时按中指内侧 grip 一次，切换“新建一段录制 / 保存暂停”；松开两侧后快速同步按两次，删除本次运行最近一段。录制中双击则关闭并删除当前段，保持暂停。食指扳机不触发录制。

新版绝对式的双 grip 停止跟随已移除，录包操作期间继续跟随；X+B 暂停/恢复及 X+Y 全局停止保留。修改后重启 `quest_velocity_ik.launch` 即可生效，无需重新编译或添加启动参数。该源码例外记录在 [运控改动记录](CONTROL_CHANGES.md)。

单击约延迟 0.45 秒以识别双击，长按只触发一次。手柄输入中断超过 1 秒会保存暂停。文件保存在宿主机 `rosbag/YYYY-MM-DD/`，只删除本节点本次运行创建的段；手动工具和其他历史文件不受影响。

可用 `enable_vr_bag_recording:=false` 关闭，`bag_output_dir` 修改输出目录。手动录制与 VR 录制均只读取 `src/demo/examples_code/record_data/record_topics.json`，不继承或追加其他话题；修改后重启录制节点生效。普通 MPC/增量式场景不启用。详细用法见 [录包说明](../demo/examples_code/record_data/README.md)。

`vr_rosbag_recorder.py` 已合并原 `vr_recording.py`。每段输出 `.bag` 与 `.recorder.log`，日志用于定位录制失败，不是重复录制数据。锁文件用于避免多个进程操作同一目录；不能在进程持锁时删除文件。

### 自动采集录制

自动采集：初始化、关键状态/服务、相机及 SG100 就绪后，调用 `/data_collector/start_recording` 并等待至少 1 秒，随后才执行任务。完成或失败均用 SIGINT 等待封口，再关闭本轮仿真。

## 5. 自动规划执行与模拟误差

执行链为：箱体实际位姿 → 私有离线全身 FK/IK 可行性规划 → 含夹紧意图和人为噪声的末端目标 → `/mm/teleop_tcp_target` → 生产 `pinocchio_velocity_ik_node` → whole-body reference/SHM → 原 WBC → MuJoCo。不是直接写入机器人或箱子的 qpos，不通过理想末端轨迹覆盖接触动力学。

全身 18 关节联合参与，腰部 yaw 不锁定。动作顺序为连续接近并夹紧、抬升、前送、下放、外撤、上撤及静置判定。路径用连续 C2 曲线，消除内部点反复停车；前送提前引入躯干意图，抬升/前送与前送/下降转角重叠；进度按实际跟踪误差平滑减速。入壳前检查旋转后角点投影，释放前检查近底面或底部支撑。虚拟夹持共同参考补偿负载跟踪延迟，但保留相对命令误差，未把手固定焊接到箱体。

| 当前参数 | 默认值 | 单位/作用 |
|---|---|---|
| `cumulative_noise_scale` | 1 | 统一缩放五组扩散强度，不改变阈值 |
| `cumulative_common_position_std/threshold` | `[.005,.005,.005]` / `[.035,.035,.035]` | m/√s / m |
| `cumulative_relative_position_std/threshold` | `[.020,.020,.020]` / `[.100,.100,.100]` | m/√s / m |
| `cumulative_common_rotation_std/threshold` | `[.01,.01,.01]` / `[.08,.08,.08]` | rad/√s / rad |
| `cumulative_relative_rotation_std/threshold` | `[.05,.05,.05]` / `[.3,.3,.3]` | rad/√s / rad |
| `cumulative_yaw_std/threshold` | `.05` / `3.0` | rad/√s / rad |
| `grasp_std/threshold` | `[.015,.015]` / `[.03,.03]` | m，零均值 X/Z、左右手独立 |
| `pinch_mean/threshold` | `.0790498543730706` / `.007` | m，左右手每轮独立均匀采样 |
| `box_position_std/threshold` | `[0,0,0.05235987756]` / `[.03,.03,0.15707963268]` | 箱体世界 X、Y（m）和绕 Z 的 yaw（rad） |
| `target_position_std/threshold` | `[.01,.01]` / `[.03,.03]` | 目标盒世界 X、Y（m） |

所有多词参数使用下划线；CLI 写为 `--参数名`。`--grasp_std X Z` / `--grasp_threshold X Z` 设置左右手独立的抓持偏移；`--box_position_std X Y YAW` / `--box_position_threshold X Y YAW` 设置箱体初始偏移，`--target_position_std X Y` / `--target_position_threshold X Y` 设置目标盒偏移。长度输入单位为 m，累计噪声 `std` 为 m/√s 或 rad/√s。`--pinch_mean` / `--pinch_threshold` 控制左右手独立的均匀夹紧采样；`--cumulative_noise_scale` 统一缩放五组漂移强度，各组也可用 `--cumulative_*_std` / `--cumulative_*_threshold` 单独设置。具体接口见 [随机化接口](AUTOMATED_COLLECTION.md#随机化接口v4)，每轮参数与实际采样写入 `randomization.json` / `plan.json`。

累计噪声每 0.05 秒的高斯增量标准差为 `std*sqrt(.05)*cumulative_noise_scale`，每步保留 `exp(-.05/5)` 倍前值，随后做 0.30 秒时间平滑、分量软限幅、连续插值。初始化/录制预热不加噪声；接近使用 35% 强度，计划抓持结束后 1.6 秒内平滑增大。抓持/箱体位置先高斯采样后裁剪，并进行几何可行性重采样。阈值输入为非负幅度。

用户最近命令显式设置 yaw 阈值 `.3`、pinch `.08±.02`、box std `.01 .01`，这些是命令行覆盖值，当前 JSON 默认值仍如上表，不能将两者混写。

### 比赛 Task 2 与本地 sort_box 的采集流程

本地双臂入壳采集参考了 OpenLET 比赛的 Task 2。比赛用 `./run-scene2.sh collect N` 进入共享脚本 `run-scene1.sh`，由 `helperfunc.py` 按轮生成带种子的场景 XML、启动 MuJoCo 和运控、等待状态及服务就绪，再运行任务脚本。比赛的一轮包含把两个箱子依次搬到输送带；本地一轮是把一个箱子放入桌面壳体。下述比赛行为对应分支 `opensource/openlet_embodied_ai_challenge_2026` 的固定提交 `62de744c`。[比赛入口](https://github.com/LejuRobotics/kuavo-ros-opensource/blob/62de744c3de933ad269833a3d39545481e316ecf/run-scene2.sh) · [逐轮调度与录制](https://github.com/LejuRobotics/kuavo-ros-opensource/blob/62de744c3de933ad269833a3d39545481e316ecf/src/data_challenge_simulator/examples/helperfunc.py)

**比赛如何让双手配合搬箱**

1. 底盘停稳后，任务脚本重新读取箱体、底盘和双臂的实际位姿。规划器在箱体坐标系确定两侧抓持点和朝向，利用模型中的腕部到抓持点变换，分别求两臂的接触姿态。
2. 从接触姿态向上生成抬升路径，默认取 9 个关键点。每一步给两只手相同的平移并保持各自朝向，用 SLSQP 在关节限位内联合求左右臂 14 个关节角，尽量接近上一个解。下降段把从接触位向上规划的路径倒序执行。关键点之间使用关节插值，实际手与箱子的相对运动还取决于跟踪误差和接触力。[Task 2 双臂规划器](https://github.com/LejuRobotics/kuavo-ros-opensource/blob/62de744c3de933ad269833a3d39545481e316ecf/src/data_challenge_simulator/utils/task2_pick_planner.py#L486)
3. 闭手后等待 `/mujoco/<box>/bimanual_grasped`。该信号来自左右手各自与目标箱的正法向接触力。抬升后再检查目标箱实际升高、另一箱留在原处及双手仍有接触；运送并张手后，检查脱手和输送带承托。这样可以分别识别夹住但没有抬起、抬错箱和释放后未落稳等情况。[Task 2 执行与放置检查](https://github.com/LejuRobotics/kuavo-ros-opensource/blob/62de744c3de933ad269833a3d39545481e316ecf/src/data_challenge_simulator/examples/task2_pick.py) · [MuJoCo 双手接触观测](https://github.com/LejuRobotics/kuavo-ros-opensource/blob/62de744c3de933ad269833a3d39545481e316ecf/src/mujoco/src/mujoco_node.cc#L2077)

| 环节 | 比赛 Task 2 | 本地 `sort_box` |
|---|---|---|
| 发送给运控的动作 | 规划出的双臂关节目标经 SDK 发布到 `/kuavo_arm_traj`，底盘通过 `/cmd_vel` 运输 | 发布含夹紧偏置和噪声的 `/mm/teleop_tcp_target`，由在线全身 IK 生成关节参考，录包时可从 `/whole_body_velocity_ik/reference/shm_mirror` 读取 |
| 录制边界 | 初始化后调用 `/data_collector/start_recording`，服务回调等待 1 秒并检查录制进程，随后任务启动评分计时；结束时用 SIGINT 封口 | 额外确认三路相机均收到新帧、SG100 姿态到位、IK 已取得执行权；调用同名服务后，由任务侧保持初始姿态预热至少 1 秒再开始运动 |
| 录制内容 | `helperfunc.py` 的 `ROS_TOPICS` 录制三路 RGB、关节与手指状态和命令等。物体真值和抓持状态只供任务与评分使用。`/kuavo_arm_traj_synced` 以 30 Hz 重发最近一条手臂命令，其时间戳表示重发时刻 | [话题清单](../demo/examples_code/record_data/record_topics.json) 还包含 `/auto_collect/state` 和 `/auto_collect/command`，用于核对物体、接触及注入噪声。训练时应单独选择策略可观测的输入 |
| 筛选与计数 | `collect N` 执行 N 次尝试。按 `task_result.txt` 的 `success` 保留 bag，失败则删包，比赛评分另存 | `--rounds N` 收满 N 条通过物理验收及 bag 校验的成功数据。成功轮整轮归档，失败轮满足放入盒中、松手和录包封口条件才整轮保留，其余整轮丢弃后补采 |

本地逐轮初始化、录制与归档见 [collect_sort_box.py](scripts/collect_sort_box.py)，抓持路径与物理判据见 [sort_box_planning.py](scripts/sort_box_planning.py)。比赛的评分计时和定频重发实现见 [scorer_clock.py](https://github.com/LejuRobotics/kuavo-ros-opensource/blob/62de744c3de933ad269833a3d39545481e316ecf/src/data_challenge_simulator/utils/scorer_clock.py) 和 [topic_repeater.py](https://github.com/LejuRobotics/kuavo-ros-opensource/blob/62de744c3de933ad269833a3d39545481e316ecf/src/data_challenge_simulator/utils/topic_repeater.py)。

## 6. 结果目录与成功判定

在仓库根目录运行 `./bimanual_grasp_data_repair/collect_data.sh --resume false --rounds 10 --seed 1` 后，采集器用本批启动时的时间戳命名目录，并将该时间戳写入 `config.json` 的 `collection_timestamp`。同一批次的所有轮次共用这个时间戳。

```text
<data_path>/auto_sort_box/auto_sort_box_YYYYMMDD_HHMMSS/
  config.json
  summary.json
  master.log
  success/round_0000/
    episode.bag
    cam_h.mp4
    cam_l.mp4
    cam_r.mp4
    third_person.mp4
    overview.mp4
    plan.json
    randomization.json
    episode_scene.xml
    commands.jsonl
    result.json
    task_result.txt
    simulation.log
    recorder.log
  failure/round_0001/
    result.json          # 失败原因、bag 保留判定和实际 bag 文件列表
    ...                  # 已生成的视频、命令、日志，以及符合保留条件的 episode.bag
```

四个视角在实际采集过程中同步录制，`overview.mp4` 从左到右排列头部、左腕、右腕和第三人称。视频按 MuJoCo 物理时间输出，bag 中相机消息的 header 仍与关节数据共用 ROS 时间。修复和回放复用这五个原片，详见[修复与视频对比](../../bimanual_grasp_data_repair/README.md)。

录制过程中本轮暂在根层 `round_NNNN/`，全部写入者关闭并做最终校验后整体重命名归档。失败轮通过保留条件后，bag、视频、命令和诊断文件才会一并归档。其余失败轮的临时目录会整轮删除。仅在放置阶段实测双臂已外撤、双手已与箱子脱离、箱子中心落在盒内允许范围且有盒底支撑时，才保留已封口的失败包。归档时清理未封口的 `episode.bag.active`。具体阈值见 [AUTOMATED_COLLECTION.md](AUTOMATED_COLLECTION.md#录制与成功判定)。`summary.json` 逐轮原子更新，记录尝试的轮号、seed 和相对归档路径，已丢弃尝试的路径为 `null`。已存在目标目录不会覆盖。宿主机权限在收尾时恢复到工作空间用户。

物理成功要求箱子完整进入内腔、一个面平放在盒底并获得底板支撑，双手已释放并稳定超过 1.5 秒。贴侧壁可通过，搭在壁顶会失败。归档为 success 还需通过录像和 bag 完整性检查。新成功/失败分层与旧平铺目录均被质量报告支持。

`--rounds N` 表示最终任务判定和 bag 校验均通过的成功数据目标条数。失败归档后继续尝试，不占成功配额；实际尝试次数可能大于 N，且没有隐式最大尝试次数。seed 为起始 `--seed` 加之前已完成的尝试次数。成功和保留的失败样本共用从 `round_0000` 开始的连续轮号。丢弃整轮后，使用下一 seed 重试同一轮号。达到目标即成功退出，此前失败不会使已达标的采集返回失败。Ctrl+C 可提前停止，并沿用录包封口、失败归档和节点关闭的收尾流程。

## 7. 历史验证的证据边界

- v2 历史摘要：共 5/5，其中 4 轮含噪声、1 轮对照；不能代表当前全部随机参数的成功率。
- v3 最终代码记录：3 轮中 2 轮成功，1 轮在壳沿倾斜卡住；此前更早调试轮未计入最终统计。
- 本文件后附历史记录包含 v4 的 30 项规划/随机化/CLI 测试，以及 seed1、箱体 std10mm 的一次成功仿真。
- 最近成功/失败归档变更记录 20 项相关测试，其中 8 项归档测试使用真实 rosbag，4 项报告路径兼容测试、8 项 CLI 回归；不是重新跑了 20 次机器人任务。
- 本次只读盘点发现当前 rosbag 目录只剩两条原始示范和两条问题反馈包。旧自动实验路径当前不存在；当时的主要结果保留在本文，不能声称现在能访问完整原始运行结果。两份无运行依赖的旧验证 JSON 已在包精简时删除。

## 8. 使用文档与历史证据

运行方法见 [AUTOMATED_COLLECTION.md](AUTOMATED_COLLECTION.md)，控制变更见 [CONTROL_CHANGES.md](CONTROL_CHANGES.md)。本文集中保存场景使用说明与数采开发历史，运控历史集中到 `CONTROL_CHANGES.md`；相机说明已归入本文第 3 节，新版绝对式 IK 的启动与按键说明已归入 `CONTROL_CHANGES.md`。`STRICT_ALIGNMENT.json`、`PRESERVED_MODELS.json` 保留作为校验器的输入，用于核对运控源码与保留模型；旧版采集验证摘要不再重复保存为包内 JSON。

以下是整理前保留的详细验证记录。部分实验运行目录已不在本机，不能把历史成功率当作当前参数的重新验收结果。

### 本次验证（v4，2026-11-17）

30 项测试通过：规划/噪声 12 项、场景随机化 10 项、命令行及配置集成 8 项。覆盖每步噪声单位、所有接口覆盖配置、零阈值、夹紧左右独立采样及释放、裁剪分布、几何重采样和真实 MuJoCo 场景加载。

另运行 1 轮完整仿真：新默认噪声/抓持/夹紧配置，`--seed 1 --box_position_std 0.01 0.01`。箱体 XY 实际采样偏移为 `[0.024857, 0.011059]` m，左右夹紧偏置分别为 `[0.079215, 0.085356]` m；抬升、前送、下放、释放及静置验证成功，保存 12 个有数据的 topic，包含三路 RGB。逐帧诊断中的累计漂移均在配置阈值内，初始化和预热噪声为零；释放后左右夹紧均为零。输出位于 `rosbag/auto_sort_box/v4_sampling_check_20261117/`，本轮进程已退出。这是单轮功能验证，不代表所有随机样本均能成功。

本次只修改 Python、JSON 和包装脚本，无需重新编译 C++，下次运行即加载新接口。

### 历史验证（v3，旧随机化接口）

以下记录来自 v3 的旧均值/方差参数和旧噪声默认值，不能作为 v4 新采样接口或默认值的成功率结论。v3 当时最终代码验证 3 轮：默认高斯抓持、箱位置固定的 seed1 成功；当时非零均值/方差配置的 seed7 成功，seed8 下放时倾斜卡住壳沿，等待落底超时后判失败并删除 bag。两轮成功 bag 各有三路 RGB，目标发布约 100 Hz。采样箱体 X/Y 与第一帧实际观察一致，抓持偏移与 plan 一致，源 XML 哈希不变。

与 v2 seed1 的记录对比，最终默认轮前送耗时 **11.88→5.88 秒**，下放 **5.35→5.18 秒**。前送完成 25% 时，左右肘伸展变化由约 **42°/49°** 减为 **14°/17°**，同期腰部总 pitch 变化由约 −1.86° 变为 +2.72°。主要改善是提前协调及避免转角完全停车；真实接触、噪声和限速仍会造成速度波动，不保证任意随机样本都成功。

当时 14 项规划/随机化测试和 catkin 包构建通过，主要结果已记录于本节；曲线和复现脚本的历史位置为 `Research-Data_Augmentation/automatic_collection_coordination_2026_11_16/`。旧策略调试轮不计入最终实现的成功数。

### 历史验证（v2）

旧版的 4 轮成功记录属于 v1，不能用来证明新版本的效果。v2 的实际运行结果、运动连续性和误差幅度对比摘要如下，原始标定与对比图的历史位置为 `Research-Data_Augmentation/automatic_collection_humanization_2026_11_16/`。

2026-11-16 v2 代码的历史验证：默认噪声、随机抓持的 seed 1/2/3/17 共 **4/4 成功**，另有关闭噪声及抓持随机化的对照 **1/1 成功**。全部 bag 均有三路 RGB、实际关节、原始 TCP 命令及执行参考，初始化消息数为 0。发布间隔中位数约 10 ms，P95 为 10.90–11.42 ms。四轮搬运段的每手随机位置扰动 P95 为 20.2–32.5 mm，朝向扰动 P95 为 3.74–4.47°；实际 waist yaw 随轮次变化，未被锁定。这些旧结果不作为当前版本的验证结论。

按报告中明确的低速事件定义，旧版无噪声记录在抬升/前送内部有名义 8 次、实际 5 次低速事件；新版无噪声对照为 1/1 次，四轮含噪声结果为名义 1–2、实际 1–3 次。真实接触、动作转向和执行器跟踪仍会减速；这是一组工程前后比较，涉及路径、抓持及反馈的多项改变，不能当作只改变样条的因果消融，也不能从五次成功推断总体成功率。


## 9. 2026-11-17 整理结果

- 本次日志、代码和缓存审计没有发现可以删除的现用场景/采集生产源码。清理了失效模块留下的缓存以及历史构建日志，汇总见 [运控改动记录第 8 节](CONTROL_CHANGES.md#8-2026-11-17-整理结果)。
- 根目录 `bimanual_grasp_data_repair.md` 已完整移动到 `Research-Data_Augmentation/bimanual_grasp_data_repair.md`；移动前后 SHA256 为 `059051b5ec2302d9a99737e89c5ec018930424d0286a5ddf957ed8f2f139d03c`。该文件夹原有内容未修改。
- 没有将运控的 `EXECUTION_REPAIR.md`、`execution_repair_entry.py` 或 `legacy_reconstruction_review.py` 错归为数据恢复研究；它们是上游控制连续性实现/验证。
- 两条原始示范和两条问题反馈 bag 仍在原位置，四个文件共 242,548,301 字节。它们是原始数据，自动数采标定也引用其中两条，不能按日志清理。
- `AUTOMATED_COLLECTION.md` 保留使用方法与参数；历史验证集中到本文。控制历史集中到 `CONTROL_CHANGES.md`。场景 README 与相机使用指南后续已合并到本文，绝对式 IK 使用指南已合并到 `CONTROL_CHANGES.md`。
- 更新旧 `Research/` 历史定位为 `Research-Data_Augmentation/`；仅修正文档和外部 JSON 定位字段，没有读取或改写该目录已有的研究结果。
- 自动数采的新分析输出改为 `rosbag/auto_sort_box/analysis/北京时间戳/human_demonstrations/` 或 `quality/`。质量报告支持 `--output_dir`、可选 `--baseline`，不再访问已不存在的默认历史轮，也不覆盖已有报告。没有重新运行数据恢复或示范标定。
- 修正已删除 `set_robot.sh` 的操作说明，使用现有 `rosrun kuavo_sim_scenarios set_robot_pose.py` 或场景六参数；同步说明 `record_topics.json` 已有 `/joint_cmd` 与新绝对式参考镜像。

本次分析输出整理新增 5 项测试、报告路径兼容 4 项回归通过；这些是路径/报告测试，不是新的机器人搬箱成功率实验。

本次最终检查：`kuavo_sim_scenarios` 在 `control-aligned` profile 下单包构建通过（无警告）；采集、示范分析、质量报告和普通姿态工具四个入口可在容器 ROS 环境加载；本包与录包手册的本地文件链接及 CMake 安装源文件检查通过。未重新执行全套 C++ 控制回归或机器人搬箱仿真。

## 10. 2026-11-17 场景包进一步精简

再次逐项检查本包新增内容后，删除以下不参与当前运行的产物，共 8 个文件、989,832 字节（约 0.94 MiB）：

| 删除内容 | 原因 |
|---|---|
| `images/box_carry.png`、`images/box_carry_top.png`、`images/sort_box_preview.png` | 旧场景预览图，没有启动、代码或文档引用 |
| `AUTOMATED_COLLECTION_VALIDATION.json`、`AUTOMATED_COLLECTION_V3_VALIDATION.json` | v2/v3 的旧验证产物，已无采集或报告生成代码依赖；主要结果已汇入本文第 7–8 节 |
| `scripts/`、`tests/` 中 3 个 `.pyc` | 可再生成的 Python 缓存 |

同步移除 CMake 对图片目录和旧验证 JSON 的安装项，修正文档引用。分析输出测试改为验证新报告不会覆盖已存在的报告，不再要求旧版实验 JSON 常驻源码包。

保留 `launch/`、`config/` 和当前生产脚本。`set_robot_pose.py` 用于普通 MPC 运行时重新调姿，与启动初始化不同；两个分析脚本用于自动数采标定和质量检查。`verify_alignment.py` 及两份源码/模型清单用于基线审计，虽不参与仿真启动，仍有维护用途。

保留回归测试：`competition_scene_check.cpp` 已针对当前双桌场景重新编译运行，双桌支撑、50 个外壳与 8 个指尖的接触、22 个 SG100 关节开闭检查均通过。这项物理验证没有被采集 Python 测试替代。此次清理没有修改运动、遥操、随机采样或录包行为，也没有重新执行完整搬箱任务。

清理后验证：单包 catkin 构建无警告通过；全部 47 项采集 Python 回归通过；四个场景各两种控制模式、自动采集入口共 9 种 launch 配置可解析；文档本地链接、安装源文件及 XML 检查通过。launch 检查仅解析配置，没有启动机器人任务。

## 11. 按成功条数结束自动采集

`./bimanual_grasp_data_repair/collect_data.sh --rounds N` 改为收集满 N 条最终成功数据后结束。计数发生在录包封口、节点收尾和必要话题校验之后；任务完成但录制或收尾失败的轮次不会占用成功配额。失败轮按第 6 节的条件整轮保留或丢弃，然后继续下一次尝试。随机种子每次尝试加一，轮号只在成功或失败样本整轮归档后加一。达到目标后返回成功状态。Ctrl+C 会按同样的规则收尾后停止。

终端在每次尝试结束时显示归档结果和本批累计用时，丢弃时显示同一轮号的重采提示。批次的 `summary.json` 按尝试顺序记录轮号、seed、判定和归档路径。`config.json` 的 `rounds_semantics: "successful_episodes"` 表示目标按成功条数计算。

新增 4 项调度回归：20 次交替成败获得 10 条成功、缺失相机话题及录制保存失败后补采、中断时清理未达标的临时目录、目标达成后不多跑一轮。测试调用真实采集主循环和 rosbag 文件校验，模拟外部 ROS 进程与机器人任务；没有启动完整搬箱仿真。含既有回归共 51 项通过，CLI 帮助说明同步更新。

## 12. 评估 LeTools 抱箱策略

在宿主机运行以下命令。脚本读取 `bimanual_grasp_data_repair/config/auto_eval.yaml`，依次调度每个 checkpoint。MuJoCo、运控与裁判在 `kuavo_container_GPU_4be8c937` 中运行，菜单 4 的策略推理客户端在 `LeTools` 容器的 `letools` Conda 环境中运行。两个容器使用 host 网络和同一个 ROS master。宿主机负责读取配置、管理轮次与续测，可以直接执行入口脚本。

```bash
cd /home/wezley/kuavo-ros-opensource/bimanual_grasp_data_repair
./evaluate_policy.sh
```

`rounds: 50`、`gui: true`、`seed: 1000` 分别指定每个模型的轮数、是否显示 MuJoCo 窗口和首轮场景种子。也可以用 `./evaluate_policy.sh --rounds 5 --gui false --seed 1000` 临时覆盖这三项。`pretrained_path` 接受单个路径或 YAML 列表，相对路径从 `LeTools-Learning` 根目录解析。例如比较两个模型的第 50000 步时，可配置为

```yaml
pretrained_path:
  - outputs/train/act_20261126_192857_original_20261127_181200/checkpoints/050000
  - outputs/train/act_20261126_192857_repaired_endpoint_preserve_pinch_20261129_011734/checkpoints/050000
```

客户端从 `LeTools-Learning/configs/deploy/deploy.yaml` 继承部署设置。每个模型独立使用一份临时配置，其中的 checkpoint、轮数、种子与本次测评一致。启动仿真前会核对列表内全部权重的 `config.json` 和部署配置的 `inference.policy_type`。例如 ACT 配置下加入 Diffusion Policy 权重，整批会在开跑前报错。

抱箱测评的 `inference.save_rollout_video` 设为 `false`。策略继续读取三路图像，跳过逐帧保存 PNG 和轮末合成视频。需要回看视频时，将该项改为 `true` 并重新启动测评。

| 参数 | 含义 |
| --- | --- |
| `--rounds 50` | 执行 50 轮有效测试。策略失败计入总数，最终成功率为成功轮数除以 50。 |
| `--gui false` | 隐藏 MuJoCo 窗口，头部和两腕相机继续渲染并向策略提供观测。设为 `true` 可观察动作。 |
| `--seed 1000` | 每个 checkpoint 都从 1000 开始，50 轮对应 1000 至 1049。LeTools 使用 1000 作为推理批次种子。 |
| `box_position_std`、`box_position_threshold` | 对箱子初始世界 X、Y 和 yaw 分别采样零均值高斯偏移。当前标准差为 2.5 cm、2.5 cm、0.05 rad，偏移分别裁剪至 ±5 cm、±5 cm、±0.15 rad。 |
| `target_position_std`、`target_position_threshold` | 目标盒世界 X、Y 偏移的标准差和裁剪上限，单位 m。当前两项均为 `[0, 0]`，目标盒固定在场景原位。 |

测评从 `auto_eval.yaml` 读取位置采样参数，同名命令行选项优先。每轮以 seed 独立生成箱子和目标盒位姿。测评场景使用和可见桌面等尺寸的凸网格计算桌面碰撞，避免 MuJoCo 3.0.1 在两个长方体平放接触时偶发的错误穿透。实际采样参数记录在各模型 `summary.json` 的 `placement` 字段。

确定性初始化协议 `sort_box_policy_reset_v2` 从当轮场景和声明的机器人准备姿态重建物理状态。节点就绪后，仿真用独立的 MuJoCo 数据区按固定物理步数预热（当前 500 Hz 下 200 步），保持机器人关节姿态、箱子的采样 XY 和直立朝向，让箱子沿 Z 在桌面就位。底盘在重力下落稳，正式动作开始时箱子恢复全部自由度。随后将校验过的状态应用到当前仿真并冻结。桥接器等待新的三路图像和关节反馈，核对机器人和 SG100 姿态以及运控对初始参考的连续输出。收到策略首步双臂和下肢动作及运控确认后，才放行物理步进。模型加载和首步推理耗时不计入搬运。

在各轮的 `round_XXXX/result.json` 中比较 `initial_state.protocol` 与 `initial_state.initial_state_hash`，可核对不同 checkpoint 或不同日期运行时同一 seed 的起点。该哈希覆盖 MuJoCo 模型、积分状态和执行器状态，独立于本次进程时钟。关节读数、三相机首帧 JPEG 和 WBC 保持指令的摘要分别记录在 `joint_observation_sha256`、`camera_jpeg_sha256` 和 `wbc_hold_sha256`。初始化直接使用本轮参数，独立运行无需以前的测评结果。旧快照协议和本协议产生的成功率应分开统计。动作发出后的轨迹仍受异步推理和 ROS 调度影响。

策略读取三路相机和 20 维关节、手部观测，输出训练时使用的 20 维动作。仿真按训练数据的布局接收双臂、下肢和 SG100 目标，箱体真值仅供裁判使用。每轮有 60 秒仿真时间。箱子释放后平放在盒底、连续停稳超过 1.5 秒，判为成功。到时未完成则判为失败。

自动测评冷启动最多等 90 秒让手臂运控服务上线。LeTools 加载好模型并完成首次复位握手后，桥接器才开始发送 500 Hz 参考。WBC 的参考有效期为 50 ms。若发生 WBC 超时、仿真节点退出或客户端断连，脚本会关闭本次仿真和客户端，用相同 seed 和初态重新测试当前轮次。LeTools 重启后会重新设置推理随机种子。带随机采样的策略仍可能给出不同动作。每个 seed 连续三次运行异常后先测试其他轮次和 checkpoint。开启续测时，脚本随后用原 seed 重新补测这些轮次，直到全部取得物理判定或用户中止。完整成功率只在全部轮次取得物理判定后给出。

测评结果保存在 `bimanual_grasp_data_repair/results/policy_evaluations/<策略>_<数采时间戳>_<数据版本>_<checkpoint编号>/`。上例对应 `act_20261126_192857_original_050000` 和 `act_20261126_192857_repaired_endpoint_preserve_pinch_050000`。可在 `auto_eval.yaml` 中通过 `output_dir` 指定其他根目录，支持绝对路径和相对仓库根目录的路径，也可用 `--output_dir` 临时覆盖。

`resume: true` 时，按完整 checkpoint 路径和起始 seed 查找已有测评（包括 `run_002/` 等独立运行）。逐轮读取 `round_XXXX/result.json`，成功和任务失败均计为完成。缺失、中断和运行错误的轮次按原轮号和 seed 补测，增大 `rounds` 可继续扩测，已完成的模型直接跳过。若该 checkpoint 只有其他起始 seed 的记录，会清理其最近一次运行的旧测评结果并从新 seed 重新开始。多个 checkpoint 各自补到 `rounds`，不会把不同运行的成绩拼在一起。

`resume: false` 时保留历史结果，重复测评相同组合会依次写入其下的 `run_002/`、`run_003/`。可用 `--resume true|false` 临时覆盖配置；若改变场景采样参数并准备独立比较，请开启一组新的测评。目录名取自训练路径。若其数据版本和训练元数据冲突，终端和 `summary.json` 都会记录两者。旧版训练目录缺少时间戳时，脚本会读取 checkpoint 训练配置的数据集名，也可以通过 `--dataset-name` 提供。

终端逐轮打印轮次、种子、成败原因和累计成功率。`summary.json` 中的 `training_dataset` 记录名称、原始训练路径、repo_id 和所选 checkpoint。各轮的 `round_XXXX/result.json` 记录最终判定，`previous_attempts` 列出历次异常和日志目录。首次尝试的仿真日志在该轮的 `ros.log`，自动重试的在 `retry_02/ros.log`、`retry_03/ros.log`。LeTools 的输出追加到同一个 `letools.log`。启动前需等同一容器中的采集或回放任务结束。
