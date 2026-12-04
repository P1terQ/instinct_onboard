"""Offline deployment checks; ROS transport and hardware are replaced with inert objects."""

import contextlib
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def load_agent_without_ros():
    """Import the real agent with only ROS message/transport imports stubbed out."""
    modules = {}
    for name, attributes in {
        "instinct_onboard.ros_nodes.base": ["RealNode"],
        "ros2_numpy": [],
        "geometry_msgs.msg": ["TransformStamped"],
        "sensor_msgs.msg": ["CameraInfo", "Image", "PointCloud2", "PointField"],
        "tf2_ros": ["StaticTransformBroadcaster"],
        "builtin_interfaces.msg": ["Time"],
    }.items():
        module = types.ModuleType(name)
        for attribute in attributes:
            setattr(module, attribute, type(attribute, (), {}))
        modules[name] = module
    with patch.dict(sys.modules, modules):
        from instinct_onboard.agents.parkour_agent import (
            ParkourAgent,
            ParkourStandAgent,
        )

    return ParkourAgent, ParkourStandAgent, modules["instinct_onboard.ros_nodes.base"].RealNode


ParkourAgent, ParkourStandAgent, RealNode = load_agent_without_ros()
from instinct_onboard.robot_cfgs import G1_29Dof_TorsoBase


class FakeNode(RealNode):
    NUM_JOINTS = 29
    sim_joint_names = G1_29Dof_TorsoBase.sim_joint_names
    depth_resolution = (480, 270)
    depth_fps = 60

    def __init__(self):
        self.base_velocity_cmd = np.zeros(3, dtype=np.float32)
        self.joint_pos_ = np.zeros(29, dtype=np.float32)
        self.joint_vel_ = np.zeros(29, dtype=np.float32)
        self.depth = 1.25

    def _get_base_ang_vel_obs(self):
        return np.array([4.0, 8.0, 12.0], dtype=np.float32)

    def get_logger(self):
        return Mock()

    def _get_projected_gravity_obs(self):
        return np.array([0.0, 0.0, -1.0], dtype=np.float32)

    def refresh_camera_data(self):
        return True

    def get_depth_image(self):
        return np.full((270, 480), self.depth, dtype=np.float32)


class ParkourHybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = FakeNode()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.agent = ParkourAgent(
                str(REPO_ROOT / "logs/parkour_hybrid_teacher_encoder_2026-10-25_model_20000"),
                cls.node,
                depth_vis=False,
                pointcloud_vis=False,
            )

    def setUp(self):
        self.agent.reset()
        self.node.joint_pos_ = self.agent.default_joint_pos.copy()
        self.node.joint_vel_.fill(0.0)
        self.node.base_velocity_cmd.fill(0.0)
        self.node.depth = 1.25

    def test_history_timing_and_depth_scale(self):
        np.testing.assert_array_equal(self.agent.depth_obs_indices, [-36, -31, -26, -21, -16, -11, -6, -1])
        for step in range(36):
            self.node.depth = 0.25 + 0.05 * step
            depth = self.agent._get_depth_image_downsample_obs()
        self.assertEqual(depth.shape, (8, 18, 32))
        np.testing.assert_allclose(depth[:, 0, 0], np.arange(0.25, 2.01, 0.25) / 2.5, atol=1e-6)

    def test_joint_mapping_action_scale_and_pd(self):
        self.assertEqual(self.agent.policy_joint_order, "instinct_mj")
        raw = np.arange(29, dtype=np.float32) / 100
        command = self.agent.pack_policy_action_to_target_joint_state(raw)
        policy_names = (
            ["waist_pitch", "waist_roll", "waist_yaw"]
            + [
                f"{side}_{joint}"
                for side in ("left", "right")
                for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
            ]
            + [
                f"{side}_{joint}"
                for side in ("left", "right")
                for joint in (
                    "shoulder_pitch",
                    "shoulder_roll",
                    "shoulder_yaw",
                    "elbow",
                    "wrist_roll",
                    "wrist_pitch",
                    "wrist_yaw",
                )
            ]
        )
        for index, name in enumerate(policy_names):
            onboard_index = self.node.sim_joint_names.index(name + "_joint")
            if "wrist_pitch" in name or "wrist_yaw" in name:
                scale, kp, kd = 0.07450087032950714, 16.77832748089279, 1.06814150219
            elif "hip_pitch" in name or "hip_yaw" in name or name == "waist_yaw":
                scale, kp, kd = 0.5475464652142303, 40.17923847137318, 2.5578897650279457
            elif "hip_roll" in name or "knee" in name:
                scale, kp, kd = 0.3506614663788243, 99.09842777666113, 6.3088018534966395
            elif "ankle" in name or name in ("waist_pitch", "waist_roll"):
                scale, kp, kd = 0.43857731392336724, 28.50124619574858, 1.814445686584846
            else:
                scale, kp, kd = 0.43857731392336724, 14.25062309787429, 0.907222843292423
            self.assertAlmostEqual(
                command.position[onboard_index],
                self.agent.default_joint_pos[onboard_index] + raw[index] * scale,
                places=6,
            )
            self.assertAlmostEqual(command.kp[onboard_index], kp, places=5)
            self.assertAlmostEqual(command.kd[onboard_index], kd, places=6)
        np.testing.assert_array_equal(
            self.agent._reorder_joint_vector_to_policy(self.agent._reorder_joint_vector_to_onboard(raw)), raw
        )

    def test_observations_and_real_onnx_step(self):
        self.node.joint_vel_.fill(20.0)
        angular = self.agent._get_single_obs_term("base_ang_vel")
        np.testing.assert_array_equal(angular, np.tile([1.0, 2.0, 3.0], (8, 1)))
        np.testing.assert_array_equal(self.agent._get_single_obs_term("joint_vel"), np.ones((8, 29)))
        self.node.base_velocity_cmd[:] = [0.6, 0.0, 0.2]
        np.testing.assert_allclose(
            self.agent._get_single_obs_term("velocity_commands"), np.tile([0.6, 0.0, 0.2], (8, 1))
        )
        target, _ = self.agent.step()
        self.assertFalse(target.isnan_any)
        self.assertEqual(target.position.shape, (29,))
        previous_action = self.agent._last_policy_action.copy()
        np.testing.assert_array_equal(self.agent._get_last_action_obs(), previous_action)
        self.agent.step()
        np.testing.assert_array_equal(self.agent.obs_history_buffers["actions"].buffer[-1], previous_action)
        self.agent.reset()
        np.testing.assert_array_equal(self.agent._get_last_action_obs(), np.zeros(29))

    def test_legacy_stand_loads_with_onboard_order(self):
        with contextlib.redirect_stdout(io.StringIO()):
            stand = ParkourStandAgent(str(REPO_ROOT / "logs/stand_onboard"), self.node)
        self.assertEqual(stand.policy_joint_order, "onboard")
        target, _ = stand.step()
        self.assertFalse(target.isnan_any)


if __name__ == "__main__":
    unittest.main()
