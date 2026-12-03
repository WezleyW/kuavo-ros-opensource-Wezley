# kuavo-ros-opensource 运控与遥操使用说明及改动整理

整理日期：2026-11-17。本文件区分“原始 dev 提交的差异”“从本机 kuavo-ros-control 迁入的基线”和“迁入后继续增加的功能”。历史验证记录不等于今天重新执行了全部控制测试。

原 `ABSOLUTE_IK.md` 的启动与操作说明已合并到本文。

## 新版绝对式 IK 启动与操作

本包不维护独立绝对式控制器。`use_whole_body_ik_reference:=true` 包含源库 `load_kuavo_mujoco_velocity_ik.launch`，与源库 `quest_velocity_ik.launch` 配套使用。

宿主机终端 1：

```bash
cd /home/wezley/kuavo-ros-opensource
./docker/run_with_gpu.sh
```

容器内：

```zsh
cd /root/kuavo_ws
source devel/setup.zsh
export ROBOT_VERSION=400062
export KUAVO_RUNTIME_PARTITION=0  # 本机 Docker 使用原库的关闭 CPU 分区开关
roslaunch kuavo_sim_scenarios box_carry.launch \
  use_whole_body_ik_reference:=true \
  initial_knee:=10 initial_leg:=-10 \
  initial_waist_pitch:=0 initial_waist_yaw:=0 \
  initial_head_yaw:=0 initial_head_pitch:=20
```

等待仿真稳定、显示“头部初始化完成”、关节反馈和 `/wheel_arm_change_arm_ctrl_mode` 服务就绪，再开另一个容器终端：

```bash
docker exec -it kuavo_container_GPU_4be8c937 zsh
```

```zsh
cd /root/kuavo_ws
source devel/setup.zsh
export ROBOT_VERSION=400062
export KUAVO_RUNTIME_PARTITION=0  # 本机 Docker 使用原库的关闭 CPU 分区开关
roslaunch noitom_hi5_hand_udp_python quest_velocity_ik.launch \
  ip_address:=10.42.0.132 robot_version:=400062 wheel_ik:=true \
  ctrl_arm_idx:=2 ee_type:=heiman machine_end_effector:=false \
  control_torso:=true enable_head_control:=false \
  use_cpp_incremental_ik:=false use_incremental_hand_orientation:=false \
  reset_joint_to_default:=false reference_transport:=shm
```

两端传输均默认 `shm`。原库参数与节点全部保留，包括输入接收器、整身求解器、Quest FSM、SG100 桥接和调度配置。场景包不接管或改写遥操输入。

### 初始姿态

普通 MPC 和新版绝对式共用六个初始姿态参数，默认都为 `0` 度。四关节通过 `initial_knee`、`initial_leg`、`initial_waist_pitch`、`initial_waist_yaw` 设置仿真起始位置；`initial_head_yaw`、`initial_head_pitch` 通过独立头部初始化节点，在运控完成启动后自动运动到目标。该节点只使用原库头部话题，不参与整身 IK 的控制权交接。看到“头部初始化完成”后即可开始遥操。

`use_scene_initial_pose:=false` 使用源库专用入口原始姿态，并跳过头部初始化。这六个参数属于场景封装，原库控制器和 VR launch 不接受这些同名参数。

先前新增的 `/absolute_ik/initialization_available` 通道已移除。新版整身模式不采用 `/lb_leg_traj` 初始化，应使用上述六个 launch 参数。普通 MPC 模式运行后可通过 `rosrun kuavo_sim_scenarios set_robot_pose.py --joints 10 -10 0 0 --head 0 20` 重新设定位姿；此工具会拒绝新版整身模式。根目录旧包装脚本 `set_robot.sh` 当前已不存在。

### 遥操按键

在 Quest 应用中完成标定，双手放到准备位置、摇杆回中，再同时扣动两个食指扳机超过半程，等待实际接管完成后移动手臂。

| 操作 | 当前功能 |
|---|---|
| 实际按下 X+A | 整身准备 / 跟随切换；准备动作可能移动腰部 |
| 实际按下 X+B | 暂停 / 恢复双臂，保留腰部模式 |
| 单独右摇杆下拉 | 停止前三关节人体跟随，平滑回到场景 `initial_knee/initial_leg/initial_waist_pitch`，实际到位并低速稳定后锁定；waist_yaw 仍跟随 |
| 单独右摇杆上推 | 恢复前三关节跟随，需要腰部总开关已开启 |
| 按住 X，右摇杆下拉 / 上推 | 关闭 / 开启腰部总开关；开启保留之前的位置模式 |
| 触摸 X/Y，再按 B | 切换腰部总开关 |
| 轻触 X+A / X+B 至少 0.3 秒 | SG100 下一组 / 上一组构型 |
| 左右食指扳机 | 分别控制对应灵巧手构型插值 |
| 双手中指内侧 grip 同步按下一次 | 开始新一段 rosbag / 保存并暂停 |
| 松开两侧后，双手 grip 快速同步按两次 | 删除本次运行最近一段；录制中则关闭并删除当前段，保持暂停 |
| 实际按下 X+Y | 终止机器人控制 |

腰部摇杆需超过 0.8 并持续超过 100 次手柄回调，每次操作之间先回中。从四关节全锁恢复全部跟随时，先 X+上推、回中，再单独上推。

上表的回初始位置功能要求场景使用默认 `use_scene_initial_pose:=true`；关闭该参数或使用原库场景入口时，仍为原来的当前位置减速锁定。新版回位可在 `/whole_body_velocity_ik/torso_lock_state` 观察 `returning → locked`，判定包含真实传感器角度和速度，详见 [场景使用说明](SCENE_COLLECTION_CHANGES.md#右摇杆下拉前三关节回到初始位置并锁定)。头部与 waist_yaw 不参与该回位。

录包是场景封装额外启动的独立订阅节点。按用户要求，新版绝对式已禁用原来的双 grip 停止跟随，双 grip 仅操作录包；X+B 暂停/恢复、X+Y 全局停止和其他保护保持原逻辑。这一源码例外见本文第 3 节和第 7 节。单击有约 0.45 秒的识别延迟；日期目录下每段单独保存，双击不会执行两次启停。重启 `quest_velocity_ik.launch` 加载修改，无需重新编译。详见[录包说明](../demo/examples_code/record_data/README.md)。

普通 `launch_quest3_ik.launch use_cpp_incremental_ik:=false` 在当前源库不能代替本入口：Python 主程序会要求整身 Pinocchio 管线，普通 launch 未配置该管线。

## 1. 当前控制架构

- 仿真运控使用 `humanoid_controllers/HumanoidControllerNodelet`，复用原库的 MPC/WBC 与执行权机制。
- 增量式使用 `noitom_hi5_hand_udp_python/launch/launch_quest3_ik.launch` 配合 `use_cpp_incremental_ik:=true`。
- 新版绝对式使用 `noitom_hi5_hand_udp_python/launch/quest_velocity_ik.launch`，mapper 生成 `/mm/teleop_tcp_target`，`pinocchio_velocity_ik_node` 联合求解腰部四关节与双臂，再经 whole-body reference/SHM 交给运控。它不是旧 `/kuavo_arm_traj`、`/lb_leg_traj` 两个指令话题的直接替换名称。
- 场景封装负责选择 MuJoCo XML、设置初始姿态、开启相机/录包，不维护另一个分叉的绝对式控制器。
- 保留比赛模型的碰撞资产，所以“控制源码按源库对齐”不代表机器人模型、接触效果也等于原库模型。

## 2. Git 改动为什么很多

本次只读核对 `STRICT_ALIGNMENT.json`：记录了 7304 个源库快照文件、791 个归档候选、6 个明确源码例外和 2 个恢复的相机源码。参考目录是 `/home/wezley/kuavo-ros-control` 的本机文件快照，清单明确没有源库 Git 提交号。

当前 Git 的 **732 个已跟踪文件删除全部存在于 `archived_target_only` 清单中**，没有发现清单外的已跟踪删除。这包含独立 `src/wheel_arm_abs_vel` 的 504 项，以及源库没有的 RL 配置、实现和其他分叉。它们属于此前严格对齐的结果，不能为“消除 Git 红色删除”而恢复。

`src/kuavo-ros-control-lejulib`、新 IK/消息、控制配套头文件和第三方库的大量未跟踪文件属于迁入的有效依赖；未跟踪不等于无用代码。新增或修改的每个文件仍需随项目正式版本管理。

## 3. 功能与主要文件

| 改动 | 入口与关键文件 | 作用 / 保留原因 |
|---|---|---|
| 运控、轮臂 WBC、执行权与全身参考 | `src/humanoid-control/humanoid_controllers`、`src/humanoid-wheel-control` | 支持原库全身绝对式执行及现有 MPC；不是编译产物 |
| 新绝对式 IK 与 VR 状态机 | `src/manipulation_nodes/motion_capture_ik/src/pinocchio_velocity_ik_node.cpp`、`scripts/ik_ros_uni.py`、`scripts/tools/quest3_utils.py`、`src/manipulation_nodes/noitom_hi5_hand_udp_python/launch/quest_velocity_ik.launch` | 输入转换、控制权交接、全身求解和手柄功能 |
| 增量式链路 | `WheelQuest3IkIncrementalROS.cpp`、`WheelIncrementalControlModule.h`、`launch_quest3_ik.launch` | 保留用户仍使用的增量式入口 |
| 前三腰部关节回初始位再锁定 | `pinocchio_velocity_ik_node.cpp`、`velocity_ik/torso_prepare_permission_test.cpp` | 右摇杆下拉后，停止 knee/leg/waist_pitch 跟随，经原 QP 平滑回位；实际位置与速度连续达标后锁定，yaw/双臂仍可运动 |
| 双 grip 与录包冲突修复 | `scripts/tools/quest3_utils.py` | 新绝对式下双中指 grip 不再停止跟随，留给独立录包节点；保留 X+B、X+Y 和失联保护 |
| SG100 控制 | `motion_capture_ik/src/SG100HandBridge.cpp`、`SG100GestureLibrary.cpp`、`SG100JointLimits.cpp` 及对应头文件 | MuJoCo CMake 直接复用这些源文件，不应另拷一套桥接实现，也不能删除它们 |
| SG100 构型 | `motion_capture_ik/config/sg100_left_gesture.yaml`、`sg100_right_gesture.yaml` | 当前两份文件只定义 `open`；这是实际当前用户配置，不能按旧文档恢复成多套构型 |
| ROS 消息与硬件/公共依赖 | `src/kuavo_msgs`、`src/kuavo_common`、`src/kuavo-ros-control-lejulib`、`src/sg100_teleop` | 构建依赖、状态/指令与底层接口，仿真配置仍可能链接相关库 |
| 构建适配 | `cmake/catkin`、`third_party_libs/proxsuite`、`deployment/p1_snapshot/tools/real_wiring/quest_pinocchio_62.launch` | 本机迁入的构建与部署配套文件；ProxSuite 为 IK 的本地头文件依赖 |
| MuJoCo 相机与任务观察 | `src/mujoco/src/mujoco_node.cc`、`utils/cpp_offscreen_camera`、`src/TaskObserver.h` | 三路图像与物理任务状态被自动采集依赖；细节归入“场景及自动化数采”文档 |

`E2eTrace.h` / `E2eDeadline.h` 虽有诊断用途，但它们是源库快照内容，并被 MuJoCo、WBC、硬件、IK 等源文件直接 include。`KUAVO_E2E_TRACE_DIR` 控制是否写出跟踪数据；不能把这些头文件当作无用日志删除。

## 4. 构建与运行环境必须保留的内容

- 当前 catkin 活动 profile 为 `control-aligned`；构建空间 `build/control-aligned`，结果空间 `build/control-aligned-devel`，日志空间 `logs/control-aligned`。
- 根目录 `devel` 是指向 `build/control-aligned-devel` 的符号链接，`source devel/setup.zsh` 依赖它。不能仅因其未跟踪而删除。
- `installed/bin`、`include`、`lib`、`share`、`tests` 是到 `installed/x86_64/...` 的链接。`installed` 内是预装依赖，不是无用构建日志；不能全部清理。
- 编译 profile 使用 `-O3 -DNDEBUG -g0`、`/opt/drake/lib/cmake/drake` 和 `/usr/lib/cmake/openvino2025.2.0`；本机 Docker 使用 `KUAVO_RUNTIME_PARTITION=0`。
- Python SDK 的 10 项 Git 修改经核对为 `100644 → 100755` 的权限变化，文件内容没有变化。没有依据把它们解释为 SDK 算法修改。

## 5. 历史验证与本次核对的边界

`STRICT_ALIGNMENT.json` 及下方迁移历史记录 保存了此前构建、回归与模拟 Quest 端到端测试记录：主构建 63 个包及 SG100 补编；35 项 motion_capture_ik、12 项控制器回归；六参数初始化；双 grip 分段录包；前三关节回位锁定。记录同时指出保留比赛模型的几何差异和部分可选回放断言未通过，因此不能写成全部 CTest 或真实 Quest 硬件验收通过。

本次重新执行的只读校验命令为：

```bash
python3 src/kuavo_sim_scenarios/scripts/verify_alignment.py
```

当前校验列出 **3 项与旧记录哈希不同**：

1. `src/manipulation_nodes/motion_capture_ik/config/sg100_left_gesture.yaml`
2. `src/manipulation_nodes/motion_capture_ik/config/sg100_right_gesture.yaml`
3. `src/mujoco/src/mujoco_node.cc`

这两份构型 YAML 已改为当前 `open` 配置；MuJoCo 后续又增加了任务状态观察、右腕图像翻转等。记录摘要比当前源码旧，不能把不一致简单当作损坏而恢复覆盖，也不能仅更新哈希来宣称与原库完全一致。当前未重新执行整套 C++ 编译或真实硬件遥操。

## 6. 本次整理的处理原则

- 保留当前控制实现、桥接、模型、依赖、测试、活动结果空间，以及用于追溯的机器可读对齐清单。
- 只清理已关闭进程产生、可重建、且不属于原始 rosbag/实验唯一证据的缓存和重复日志；`.lock` 文件需避免删除运行中的锁 inode。
- 根目录 `set_robot.sh` 当前已不存在，`src/kuavo_sim_scenarios/scripts/set_robot_pose.py` 仍存在并在 CMake 中安装。使用手册已同步为实际工具入口；启动初始化推荐继续使用 launch 的六个 `initial_*` 参数。
- `COMPETITION_MIGRATION.md` 当前也不存在；不要在新整理文档中链接此旧文件。
- 数据恢复研究另归 `Research-Data_Augmentation`；本次按用户要求不读取或改动该目录已有内容。

## 7. 迁移历史原文

以下保留原 `STRICT_ALIGNMENT.md` 的迁移与验证记录，便于追溯；**描述的是迁移当时的状态**，不是本次重新执行的结论。当前的三个哈希差异、已移除的 `set_robot.sh`、现有手势配置以本文前半部分和当前使用手册为准。备份路径是当时记录，本次没有清理这些迁移备份。


源为本机 `/home/wezley/kuavo-ros-control` 的文件快照；该目录没有 Git 元数据，不声明分支或提交号。

运控、WBC、MPC 接口、Drake/Pinocchio IK、VR 输入、Quest FSM、SG100、ROS 消息，以及构建和运行依赖包最初按源文件逐字节同步。具体文件与原始 SHA256 见 `STRICT_ALIGNMENT.json`。后续用户明确要求的源码例外单独记录在 `authorized_source_overrides`，校验器同时验证原始基线和修改后的哈希，不把源码例外计为与原库一致。
源库不存在的独立 `wheel_arm_abs_vel` 包也整体归档。此前增加的 `Absolute*` 控制器、独立绝对式 nodelet、`ik_ros_uni_velocity.py`、`velocity_tools`、`monitor_quest3_velocity.py` 和场景专用 SG100 桥接已归档移除。
所有模式使用源库的 `HumanoidControllerNodelet`；没有新增运行时模式切换机制。

按用户要求保留 `kuavo_assets/models` 中现有比赛碰撞模型及桌箱场景，不用源库本体覆盖。`kuavo_assets/config` 中控制配置与 SG100 手势 YAML 则使用源库版本。保留本体模型意味着碰撞/接触效果不等同于源库默认模型。

唯一的场景兼容调整是搬运箱子：原库 `InitRobotState` 会把非机器人 qpos 清零，世界坐标 free joint 因而把箱子放到原点。现改为以桌面初始位置为原点的三个无约束 slide joint 和一个 ball joint，仍有 6 个物理自由度、7 个 qpos，保留任意平移和旋转。箱子尺寸、质量、几何、摩擦、接触参数、桌子及机器人资产未改。修改前 XML 和资产哈希表另存于备份目录 `scene-compatibility/`。

`kuavo_sim_scenarios` 是唯一的场景/用户工具封装：

- 包含原库的仿真运控 launch，最后覆盖 `/legged_robot_scene_param` 来选择自定义 XML；不修改原库 launch。
- `use_whole_body_ik_reference:=true` 选择源库的新绝对式入口，`absolute_ik` 仅保留为兼容别名。
- 默认 `use_scene_initial_pose:=true` 为普通 MPC 与新绝对式场景统一提供初始姿态；`initial_knee/initial_leg/initial_waist_pitch/initial_waist_yaw` 单位为度，转换为原库已有的 18 关节初始配置，双臂 14 关节仍为零。`initial_head_yaw/initial_head_pitch` 由本包的一次性头部初始化节点处理：等待原库正常 `update()` 发出末端 FK 且传感器/使能反馈就绪，再经 `/robot_head_motion_data` 设置目标、等待实际反馈到位后退出。传 `use_scene_initial_pose:=false` 使用源库的原始启动姿态，并跳过头部初始化。所有六个参数默认均为零度。
- 根目录 `set_robot.sh` 调用本包的四关节初始化工具，仅用于普通 MPC 模式运行后重新设置位姿；使用 launch 六个参数完成启动初始化时无需再执行。源库整身绝对式不使用 `/lb_leg_traj` 作为初始化入口，因此脚本会在该模式明确退出；没有保留额外的控制器兼容通道。
- 新版绝对式场景额外启动独立录包管理节点：被动订阅 `/quest_joystick_data` 的中指 `left_grip/right_grip`，单击切换分段录制，双击删除本次运行最近一段。实现位于用户指定的 `src/demo/examples_code/record_data`，不发布机器人控制指令。手动录制与 VR 按键录制共用唯一的 `record_topics.json`，已移除另一份配置、继承和 launch 配置文件覆盖入口；话题由用户维护。
- 按用户后续要求，`quest3_utils.py` 在新版绝对式（`~enable_velocity_ik_takeover=true`）禁用手柄双 grip 停止跟随，避免与录包启停冲突。这是一个明确的源码例外；真实手部追踪的停止手势、增量式原有操作、X+B 暂停/恢复、X+Y 全局停止和断连/超时保护保持原逻辑。无需添加启动参数，重启绝对式遥操节点即可加载。
- 按用户要求迁回比赛分支的三路 RGB 渲染和发布：`mujoco_node.cc`、MuJoCo CMake/包依赖为三个源码例外；`OffscreenCameraRenderer.cpp/.h` 为两个明确恢复的源码文件，原始归档记录保留，新增文件按比赛提交哈希校验。来源提交 `62de744c3de933ad269833a3d39545481e316ecf`。仅增加相机生命周期，不迁入任务规划、评分或物理改造；模型和场景文件不变。`box_carry`/`basic_heiman` 默认开启，`enable_cameras:=false` 可关闭；原 S62 `basic` 默认关闭。详见 [仿真相机说明](SCENE_COLLECTION_CHANGES.md#比赛分支三路-rgb-相机)。
- 按用户后续要求，`pinocchio_velocity_ik_node.cpp` 增加新版绝对式前三关节“回初始位再锁定”，以及 `torso_prepare_permission_test.cpp` 的可选专项回归，作为两个源码例外记录。仅场景封装开启新版绝对式且提供初始姿态时生效：独立右摇杆下拉停止前三关节人体跟随，经同一 QP、约束与积分器回到 `/simulation_initial_lower_arm_joint_state` 前三项；参考/实际角度和速度连续满足阈值 0.2 秒才锁定。waist_yaw、双臂与头部接口保持原逻辑，停止/超时/失去执行权时不执行回位。普通 MPC、增量式和关闭场景初始化时仍用原锁定行为。阶段见 `/whole_body_velocity_ik/torso_lock_state`，操作与阈值见 [场景使用说明](SCENE_COLLECTION_CHANGES.md#右摇杆下拉前三关节回到初始位置并锁定)。

注意：源库 `ik_ros_uni.py` 的主程序显式要求 `~enable_velocity_ik_takeover=true`。普通 `launch_quest3_ik.launch use_cpp_incremental_ik:=false` 没有设置这个参数，也不启动新的 C++ 求解器，冷启动不能作为旧位置 IK 入口使用。该行为按源库原样保留。

同步前文件及已移除的分叉实现保存在：

`/home/wezley/kuavo-alignment-backups/strict-control-6guz5zzt`

检查当前文件与同步快照是否一致：

```bash
python3 src/kuavo_sim_scenarios/scripts/verify_alignment.py
```

编译采用独立 `control-aligned` profile；仅通过编译配置去掉 Release 的调试信息，保留 `-O3 -DNDEBUG`，不修改源库 CMake 或控制逻辑。当前 `devel` 已指向 `build/control-aligned-devel`，活动 profile 为 `control-aligned`，旧结果空间保存在 `build/devel-before-control-aligned`。

本机旧 Docker 暴露混合 cgroup v1/v2，但没有可解析的 v2 挂载，原库 `runtime_partition.py` 默认会拒绝启动。容器终端使用原库已有 `export KUAVO_RUNTIME_PARTITION=0` 跳过 CPU 分区；没有修改该脚本或绑定一套猜测的 CPU 编号。

原库可选 `kuavo_scheduler_flight_observer` 在当前 Docker 中无法访问 kernel tracefs，进入跟随后会退出；该节点原本就是 `required=false`，不影响控制与 IK。按严格对齐要求保留这一行为。

验证记录：主构建 63 个包全部成功，随后原库 `sg100_teleop` 补编成功；35 项 motion_capture_ik 回归、12 项 humanoid_controllers 回归通过。源库两项 S62 固定几何测试使用单独复制的源库 URDF fixture 通过（4 个 Python 用例、128 组 FK/Jacobian 样本），没有用源库 URDF 覆盖保留的运行模型。默认 CTest 的 S62 几何期望与保留资产有差异，不能把 fixture 结果解释为默认完整 CTest 全通过。

400062/SG100 搬箱场景端到端检查使用模拟 Quest 骨骼和手柄消息：原库 mapper → Pinocchio IK → SHM → 原库运控 → MuJoCo 双臂关节实际移动；验证腰部前三关节锁定/四关节锁定和恢复、X+B 双臂暂停/恢复、X+A 准备/跟随、SG100 构型和扳机插值。箱子关节兼容调整后，本次运行未出现 MuJoCo QACC 不稳定告警。该检查不代替真实 Quest UDP 联机或搬箱任务验证。

普通 MPC + 原库 C++ 增量式链路也使用模拟输入通过：`set_robot.sh --joints 10 -10 0 0` 四关节和头部实际到位，进入跟随后输出 14 关节指令，仿真双臂运动及 SG100 链路正常。模拟输入过程中可能有原库求解不可行警告，没有为此改动求解器或限值。完整构建/运行日志及测试输入位于备份的 `validation/`，摘要为 `validation/RESULTS.json`。

六参数初始化更新：普通 MPC 和新版绝对式已分别在真实 MuJoCo 仿真进程中通过，无需 `set_robot.sh` 或 VR 节点；四关节目标 `[10,-10,0,0]°`、头部目标 `[5,20]°` 均完成初始化。头部反馈约 `[5,22]°`，按封装明确的 3° 容差判定；没有修改原库头部增益。两种模式及关闭封装、基础场景转发等 6 组参数解析检查通过；头部等待就绪、反馈判定、自动退出及越界拒绝检查通过。此次修改前文件和验证日志位于 `/home/wezley/kuavo-alignment-backups/scene-initial-pose-7_c9ham7`。

绝对式中指 grip 录包更新验证：独立节点构建通过，8 个手势/配置测试通过；MPC 不接入、新绝对式接入和显式关闭等 3 组 launch 检查通过。模拟手柄消息配合真实 `rosbag record` 验证了分段录制、正常保存索引、单击/长按/双击、当前段丢弃、历史文件保护、断连暂停、模式限制及退出保存，保留的 bag 可读取且含关节反馈与 SG100 状态。未使用真实 Quest 头显。此任务备份及验证结果位于 `/home/wezley/kuavo-alignment-backups/vr-grip-rosbag-c0k1xrn4`。

录制清单统一更新：已移除额外配置、继承及配置文件覆盖入口，手动和 VR 录制只使用 `record_topics.json`；原文件 10 项列表未修改。8 个配置/手势测试、3 组 launch 检查及真实 rosbag 录制测试通过，验证实际清单与 JSON 一致，未列出但正在发布的传感器/SG100 话题不被追加录制。运行中的用户进程未中断，重启录包节点后生效。备份与验证记录：`/home/wezley/kuavo-alignment-backups/rosbag-single-config-ez142maf`。

双 grip 停止跟随冲突修复：12 项模式/手势/配置回归通过；独立 ROS Master 中的实际 rosbag 分段录制、索引保存、长按、双击删除、断连和退出保存检查通过。源码校验为 7303 项原库一致、1 项明确授权例外，保留模型校验通过。未中断现有用户仿真，也未执行真实 Quest 联机回放。备份和验证记录：`/home/wezley/kuavo-alignment-backups/absolute-grip-recording-m3e2qwh2`。

前三关节回初始位锁定更新：在现有 GPU 容器编译完成。11 项相关 CTest、零位与非零位两组实际求解器回归、4 组 launch 参数解析通过；反馈延迟、反馈仍有速度时不误报锁定，重复锁定、回位中解锁、总开关关闭、输入超时和停止均通过。独立 ROS Master 的原始 Quest 模拟输入经生产 mapper → IK → 原库运控 → MuJoCo，验证从非零姿态回零、实际到位并减速后锁定，解锁后再次回零；锁定时人体高度不驱动前三关节，双臂仍能运动。未使用真实 Quest 硬件。可选原始 `torso_prepare_permission_test` 的 400062 `normal` 用例在当前保留模型上不满足 0.8 秒 yaw 位移大于 0.01 rad 的断言；使用修改前原始节点和原始测试重新编译后复现相同失败，未降低该原始断言，也不宣称可选回放套件全部通过。专项回归另外验证了 yaw 独立运动。备份及全部验证记录：`/home/wezley/kuavo-alignment-backups/torso-return-lock-5mdyg103/validation/RESULTS.json`。

## 8. 2026-11-17 整理结果

检查范围为本机 `kuavo-ros-opensource` 的 Git 改动、新增文件、被忽略的构建日志/缓存，以及相关 `LeTools` 工作区状态；未把系统配置或其他项目当作本仓库的临时文件。`LeTools` Git 状态干净，其少量独立日志未改动。

| 实际清理项 | 文件数 | 逻辑字节数 | 保留边界 |
|---|---:|---:|---|
| 历史 catkin 构建日志 | 4618 | 9187148 | 保留 build/devel/installed 及构建配置 |
| 生成的 CMake 诊断日志 | 256 | 8349360 | 保留 build/devel/installed 及构建配置 |
| 可由现有源码再生的 Python 缓存 | 780 | 6351906 | 保留版本库原有的独立 .pyc 模块 |
| 已移除模块的孤立缓存 | 10 | 74855 | 保留版本库原有的独立 .pyc 模块 |

共清理 **5664 个日志/缓存文件、23963269 字节（约 23.96 MB）**。两个在盘点后被本次测试更新的缓存因哈希变化而跳过；保留本次包构建产生的最新验证日志。历史编译日志不是原始实验数据，已有功能/验证结论集中记入这两份改动记录；原始 bag、控制实现、测试、模型与第三方依赖均保留。

原 `STRICT_ALIGNMENT.md` 已在本文第 7 节完整保留历史正文后移除，所有现行手册链接和 CMake 安装项转向 `CONTROL_CHANGES.md` / `SCENE_COLLECTION_CHANGES.md`。原有 JSON 清单不改写哈希，避免把新修改伪装为源库一致。

`verify_alignment.py --models` 在清理后仍仅报告前述 3 处源码差异，没有新增模型或文件缺失差异。当前活动的 `devel` 链接与 `installed` 依赖链接均保留。

本次最终检查：`kuavo_sim_scenarios` 在 `control-aligned` profile 下单包构建通过（无警告）；采集、示范分析、质量报告和普通姿态工具四个入口可在容器 ROS 环境加载；本包与录包手册的本地文件链接及 CMake 安装源文件检查通过。未重新执行全套 C++ 控制回归或机器人搬箱仿真。
