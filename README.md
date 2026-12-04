# instinct_onboard

`instinct_onboard` 是 G1 depth parkour 的 ROS2、RealSense、Unitree 实机部署仓库。

GitHub：[P1terQ/instinct_onboard](https://github.com/P1terQ/instinct_onboard)

中文详细说明见 [README_zh.md](README_zh.md)。

## 运行环境

- Ubuntu 22.04
- ROS2 Humble
- Unitree G1 29DoF
- Jetson Orin NX 或 NVIDIA GPU 主机
- RealSense 深度相机

## 主要入口

```text
scripts/g1_parkour.py             G1 parkour dry-run 和实机入口
scripts/g1_parkour_switch.py      多 policy 切换入口
scripts/g1_perceptive_track.py    感知 tracking 入口
scripts/g1_track.py               tracking 入口
instinct_onboard/ros_nodes/        ROS2、Unitree、RealSense 节点
instinct_onboard/agents/           stand、parkour、tracking agent
```

## 模型格式

部署端读取导出的 ONNX 文件：

```text
0-depth_encoder.onnx
actor.onnx
policy_normalizer.npz
```

`.pt` checkpoint 需要先在 [InstinctMJ](https://github.com/P1terQ/InstinctMJ) 中导出 ONNX。首次使用建议保持 dry-run，确认 ROS、相机、低状态和急停流程后再启用真实控制。
