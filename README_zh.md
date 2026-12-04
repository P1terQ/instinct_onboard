# Instinct Onboard 中文运行说明

## 整理版说明

GitHub 仓库：[P1terQ/instinct_onboard](https://github.com/P1terQ/instinct_onboard)

本目录来自官方提交 `083c0e9`，仅保留官方部署代码和文档。没有加入本地后期的 sim2real 实验代码、日志或导出模型。部署使用的 ONNX 文件需要根据官方训练仓库和本 README 的目录说明单独准备。

对应的自训练 G1 depth parkour checkpoint 位于 `InstinctMJ` 仓库的
`checkpoints/g1_parkour_no_shoe_edge_curriculum_model_52000.pt`。本仓库不直接读取
`.pt`，需要先用匹配的 `InstinctMJ` 任务导出 `actor.onnx`、`0-depth_encoder.onnx`
和 `policy_normalizer.npz`。来源和 SHA-256 记录见
[`docs/pretrained_checkpoint.md`](docs/pretrained_checkpoint.md)。

本文档是 Unitree G1 29DoF 实机部署清单。入口 `scripts/g1_parkour.py` 包含 cold start、stand agent、parkour agent、RealSense 深度相机和手柄速度命令。

## 1. 适用环境

- Ubuntu 22.04
- ROS2 Humble
- Unitree G1 29DoF
- Jetson Orin NX 或带 NVIDIA GPU 的主机（CPU 也可运行，但实时性需要现场确认）
- RealSense 深度相机

代码默认 dry-run，不会向真实电机 topic 发控制。只有显式添加 `--nodryrun` 才会向 `/lowcmd` 发布真实控制命令。Unitree 手柄的 `L2` 或 `R2` 会立即关闭电机并退出进程。

## 2. 基础依赖

以下命令在机器人上的运行主机执行：

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip git usbutils v4l-utils
sudo apt install -y ros-humble-ros-base ros-humble-rosbag2-storage-mcap
sudo apt install -y librealsense2-utils librealsense2-dev
sudo udevadm control --reload-rules
sudo udevadm trigger
```

还需要准备：

- `crc_module.so`：按 `g1_crc` 项目编译，并放到本仓库根目录。
- `unitree_hg`、`unitree_go` 和 `ros2_numpy`：必须在已 source 的 ROS2 工作空间中可见。
- `motion_target_msgs`：本仓库内的 ROS2 interface package，需要先用 colcon 构建。
- `pyrealsense2`：RealSense Python 接口，版本应与系统 librealsense 匹配。

`scripts/g1_parkour.py` 会把 `instinct_onboard` 仓库根目录加入 Python 搜索路径，因此 `crc_module.so` 可以直接放在仓库根目录：

```bash
cp /path/to/crc_module.so ~/robot/humanoid/instinct_onboard/
python -c "from crc_module import get_crc; print(get_crc)"
```

## 3. 构建 ROS 工作空间

先 source ROS，再构建本仓库的消息包和外部 Unitree 消息包。将 `unitree_hg`、`unitree_go`、`ros2_numpy` 源码放入同一个工作空间的 `src`：

```bash
source /opt/ros/humble/setup.bash
export ROS_WS=$HOME/robot/ros_ws
mkdir -p "$ROS_WS/src"
ln -sfn "$PWD/motion_target_msgs" "$ROS_WS/src/motion_target_msgs"
cd "$ROS_WS"
rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source "$ROS_WS/install/setup.bash"
```

每个新 shell 都要执行：

```bash
source /opt/ros/humble/setup.bash
source "$HOME/robot/ros_ws/install/setup.bash"
```

验证消息包：

```bash
ros2 interface show unitree_hg/msg/LowState
ros2 interface show unitree_hg/msg/LowCmd
ros2 interface show unitree_go/msg/WirelessController
ros2 interface show motion_target_msgs/msg/MotionFrame
```

## 4. Python 环境安装

在仓库根目录创建虚拟环境并安装：

```bash
cd ~/robot/humanoid/instinct_onboard

source /opt/ros/humble/setup.bash
source "$HOME/robot/ros_ws/install/setup.bash"
python3 -m venv instinct_venv
source instinct_venv/bin/activate

pip install -U pip setuptools wheel
pip install -e .[all]
pip install pyrealsense2
```

安装完成后验证 Python 依赖、ONNX Runtime、RealSense 和 CRC：

```bash
python - <<'PY'
import cv2, numpy, onnxruntime, pyrealsense2, rclpy, yaml
from crc_module import get_crc
print('python dependencies: OK')
print('onnx providers:', onnxruntime.get_available_providers())
print('realsense devices:', len(pyrealsense2.context().query_devices()))
print('crc:', get_crc)
PY
```

GPU 机器至少应看到 `CUDAExecutionProvider`；如果只有 CPU provider，先确认 50 Hz 主循环不会超时。

CPU 机器或需要强制 CPU 版 ONNX Runtime：

```bash
FORCE_CPU=1 pip install -e .[all]
```

如果希望强制安装 GPU 版 ONNX Runtime：

```bash
FORCE_GPU=1 pip install -e .[all]
```

如果系统 OpenCV 已经单独安装，不想让 pip 安装 OpenCV：

```bash
pip install -e .[noopencv]
```

## 5. ROS2 运行环境

每次运行前先 source ROS2 和相关工作空间：

```bash
source /opt/ros/humble/setup.bash
```

如果 `unitree_hg`、`unitree_go`、`ros2_numpy`、`motion_target_msgs` 等包在独立工作空间中，还需要继续 source 对应 install：

```bash
source "$HOME/robot/ros_ws/install/setup.bash"
```

可以先检查 topic 和消息包是否可见：

```bash
ros2 topic list
ros2 interface show unitree_hg/msg/LowState
ros2 interface show unitree_hg/msg/LowCmd
```

## 6. 实机硬件检查

启动控制程序前，先单独确认机器人输入和相机：

```bash
ros2 topic list | grep -E '^/(lowstate|secondary_imu|wirelesscontroller)$'
ros2 topic echo /lowstate --once
ros2 topic echo /secondary_imu --once
ros2 topic echo /wirelesscontroller --once
ros2 topic hz /lowstate
ros2 topic hz /secondary_imu
ros2 topic hz /wirelesscontroller
rs-enumerate-devices
```

RealSense 深度流需要能以 480×270、60 Hz 读取，程序会再缩放到训练输入。确认相机安装角度和训练配置一致，并确认 `/lowcmd` 没有其他控制程序占用。首次实机测试前把机器人架起，确认手柄 `L2/R2` 急停可用。

## 7. 模型目录结构

`ParkourAgent` 和 `ParkourStandAgent` 不直接读取 `.pt` checkpoint，而是读取导出的 ONNX 和配置文件。每个 agent 目录必须包含：

```text
params/env.yaml
params/agent.yaml
exported/0-depth_encoder.onnx
exported/actor.onnx
```

当前可用的示例目录：

```text
logs/parkour_hybrid_teacher_encoder_2026-10-25_model_20000
logs/stand_onboard
```

其中 parkour 和 stand 的 ONNX 输入输出应大致为：

```text
0-depth_encoder.onnx: input [1, 8, 18, 32] -> output [1, 128]
actor.onnx:           input [1, 896]       -> output [1, 29]
```

## 8. G1 Parkour dry-run

建议所有新模型或新机器配置先 dry-run。默认不加 `--nodryrun` 就是 dry-run，程序会把低层控制发布到随机后缀的 dryrun topic，而不是 `/lowcmd`。

```bash
cd ~/robot/humanoid/instinct_onboard
source instinct_venv/bin/activate
source /opt/ros/humble/setup.bash
source "$HOME/robot/ros_ws/install/setup.bash"

python scripts/g1_parkour.py \
  --depth_vis \
  --pointcloud_vis
```

`g1_parkour.py` 默认会从当前仓库的 `logs/parkour_hybrid_teacher_encoder_2026-10-25_model_20000` 和 `logs/stand_onboard` 加载模型。如果要临时使用其他模型目录，可以显式传入 `--logdir` 和 `--standdir`；相对路径会按 `instinct_onboard` 仓库根目录解析。

dry-run 时重点检查：

- 能收到 `/lowstate`。
- 能收到 `/secondary_imu`。
- 能收到 `/wirelesscontroller`。
- RealSense 能正常返回 depth frame。
- ONNX Runtime 能加载 `0-depth_encoder.onnx` 和 `actor.onnx`。
- 日志中显示 cold start、stand、parkour agent 都初始化成功。
- `/debug/depth_image` 和 `/debug/pointcloud` 能正常发布。

常用检查命令：

```bash
ros2 topic list
ros2 topic echo /lowstate --once
ros2 topic echo /secondary_imu --once
ros2 topic echo /wirelesscontroller --once
ros2 topic hz /lowstate
ros2 topic hz /secondary_imu
```

## 9. 实机运行

确认 dry-run 完整跑通后，实机运行才添加 `--nodryrun`：

```bash
python scripts/g1_parkour.py \
  --nodryrun
```

建议首次实机运行显式写出模型路径，避免工作目录错误：

```bash
python scripts/g1_parkour.py \
  --logdir "$PWD/logs/parkour_hybrid_teacher_encoder_2026-10-25_model_20000" \
  --standdir "$PWD/logs/stand_onboard" \
  --nodryrun
```

启动日志必须显示发布到 `/lowcmd`，而不是带 `_dryrun_` 后缀的 topic。首次只在架空状态运行 cold start，确认关节目标、深度输入和急停后再让脚接触地面。

实机前必须确认：

- 机器人被可靠支撑或处在可安全测试环境中。
- 急停手段可用。
- 手柄 `/wirelesscontroller` 正常。
- 关节当前位置接近 policy 默认站姿，cold start 不会产生大幅突变。
- `joint_pos_protect_ratio` 没有被随意放大。
- depth 相机安装角度和训练配置一致或已经重新标定。

### InstinctMJ parkour 权重

当前默认 parkour 权重来自 `g1_parkour_hybrid_student_teacher_encoder` 的
`2026-10-28_15-22-32_10-28-tunecurriculum/model_50000.pt`，已导出为 ONNX。
直接运行 `python scripts/g1_parkour.py` 即使用该模型并保持 dry-run。
模型目录中的 `policy_joint_order: instinct_mj` 会自动启用关节顺序转换。

该模型按以下顺序输入观测，每个本体观测项先独立堆叠 8 帧（由旧到新）：
`base_ang_vel`（scale 0.25）、`projected_gravity`、`velocity_commands`、
`joint_pos - default_joint_pos`、`joint_vel`（scale 0.05）、前一次原始 action。
本体观测共 768 维；深度图先缩放到 64×36，再裁掉上方 18 行、左右各 16 列，
做 3×3、sigma=1 高斯模糊，将 0–2.5 米映射到 0–1，最终输入 8×18×32。
策略运行频率为 50 Hz，深度历史每隔 5 个策略步取一帧，覆盖最近 0.7 秒。
完整 5376 维观测使用 checkpoint 的 mean/std 和 epsilon=0.01 归一化。
action scale、默认姿态和 PD 均由该次训练配置生成，输出为
`default_joint_pos + scale * action`。

在安装了 InstinctMJ 和 instinct_rl 的训练环境中重新导出（输出目录应为新目录）：

```bash
python scripts/export_parkour_hybrid.py \
  /path/to/2026-10-28_15-22-32_10-28-tunecurriculum/model_50000.pt \
  logs/parkour_hybrid_teacher_encoder_2026-10-25_model_20000
```

导出脚本严格加载训练模型，生成 onboard 配置，并用 32 组输入验证 PyTorch 与
ONNX 的端到端输出。来源、SHA256 和误差保存在 `exported/metadata.json`。
可在安装了 onboard Python 依赖的环境中运行无需 ROS 和硬件的部署检查：

```bash
python tests/test_parkour_hybrid.py
```

离线检查无法确认实机相机的安装角度、视场、深度质量及 torso IMU 数据是否符合训练条件。

InstinctMJ 导出的 G1 parkour actor 使用 MuJoCo 关节顺序，而本仓库的
`stand_onboard` 和 ROS 节点仍使用旧的 shoulder-first 顺序。部署 InstinctMJ
权重时，不要直接修改全局 `robot_cfgs.py`，也不要直接复制 InstinctMJ 的原始
`params/env.yaml`；后者的配置格式与 onboard 解析器不同。

将导出的 `actor.onnx` 和 `0-depth_encoder.onnx` 放入 onboard 模型目录，并保留
生成的 `params/env.yaml`。该配置中的 `policy_joint_order: instinct_mj` 会自动启用
MuJoCo 与 ROS 关节顺序转换，启动时不需要额外参数：

```bash
python scripts/g1_parkour.py \
  --logdir logs/parkour_hybrid_teacher_encoder_2026-10-25_model_20000
```

如果导出目录同时包含 `policy_normalizer.npz`，`ParkourAgent` 会自动按完整的
proprioception + depth observation 进行标准化，再分别送入 depth encoder 和 actor。

该转换只对 parkour agent 生效，现有 `--standdir logs/stand_onboard` 不受影响。首次部署仍应保持默认 dry-run，确认
ONNX 输入输出、深度图和 cold-start 正常后再使用 `--nodryrun`。

## 10. 手柄和状态机

`scripts/g1_parkour.py` 的状态机：

1. 启动后自动进入 `cold_start`。
2. cold start 完成后，按 `R1` 进入 `stand`。
3. 在 `stand` 状态按 `L1` 进入 `parkour`。
4. 在 `parkour` 状态按 `R1` 回到 `stand`。

速度命令来自无线手柄：

- 左摇杆 y：前后速度 `vx`。
- 左摇杆 x：侧向速度 `vy`，当前默认范围为 0。
- 右摇杆 x：yaw 角速度。

可用参数：

```bash
--lin_vel_deadband 0.5
--lin_vel_range 0.5 0.5
--ang_vel_deadband 0.5
--ang_vel_range 0.0 1.0
```

示例：

```bash
python scripts/g1_parkour.py \
  --lin_vel_deadband 0.3 \
  --lin_vel_range 0.3 0.6 \
  --ang_vel_deadband 0.3 \
  --ang_vel_range 0.0 0.8
```

## 11. Depth 输入处理

onboard 端会根据 `params/env.yaml` 复现训练时的深度输入流程：

1. 从 RealSense 读取深度图。
2. resize 到训练相机分辨率 `64 x 36`。
3. crop：通常裁成 `18 x 32`。
4. 对小于阈值的区域做 inpaint。
5. Gaussian blur。
6. clip 到 depth range。
7. normalize 到 policy 输入范围。
8. 从 depth history 中按配置取 8 帧，送入 `0-depth_encoder.onnx`。

如果 depth 行为异常，优先打开：

```bash
--depth_vis --pointcloud_vis
```

并检查：

```bash
ros2 topic echo /debug/depth_image --once
ros2 topic echo /debug/pointcloud --once
```

## 12. 常见问题

### 找不到 `crc_module`

确认 `crc_module.so` 在当前工作目录或 `PYTHONPATH`/动态库搜索路径中。

### 找不到 `unitree_hg`

确认已经 source 包含 Unitree message 的 ROS2 工作空间：

```bash
source "$HOME/robot/ros_ws/install/setup.bash"
```

### 找不到 `ros2_numpy`

确认 `ros2_numpy` 已经作为 ROS2 package 构建并 source：

```bash
source "$HOME/robot/ros_ws/install/setup.bash"
```

### 找不到 RealSense

检查设备和 Python 包：

```bash
python -c "import pyrealsense2 as rs; print(rs.context().query_devices())"
```

### ONNX 加载失败

检查模型目录是否完整：

```bash
find logs/parkour_hybrid_teacher_encoder_2026-10-25_model_20000 -maxdepth 3 -type f
find logs/stand_onboard -maxdepth 3 -type f
```

### 程序卡在等待 buffer

通常是缺少必要 topic。检查：

```bash
ros2 topic hz /lowstate
ros2 topic hz /secondary_imu
ros2 topic hz /wirelesscontroller
```

## 13. 推荐上线顺序

1. 只检查 Python import。
2. 检查 ROS topic 和 RealSense。
3. 运行 dry-run，不加 `--nodryrun`。
4. 打开 `--depth_vis --pointcloud_vis` 检查感知输入。
5. 手柄切换 cold start、stand、parkour 状态，但仍保持 dry-run。
6. 架起机器人或进入安全测试条件。
7. 添加 `--nodryrun` 做短时低速测试。
8. 逐步扩大速度命令和地形难度。

不要跳过 dry-run。对于任何新模型、新相机安装角度、新关节映射或新 ROS topic 配置，都应重新从第 1 步开始验证。
