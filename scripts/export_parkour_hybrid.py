"""Export a teacher-CNN HybridDepthStudent checkpoint in the InstinctMJ Python environment."""

import argparse
import copy
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from instinct_mj.rl.hybrid_student import HybridDepthStudent
from instinct_rl.modules.normalizer import EmpiricalNormalization


def build_onboard_config(env):
    """Translate training observations, actuator gains and camera settings into onboard config."""
    robot = env["scene"]["entities"]["robot"]
    camera = next(sensor for sensor in env["scene"]["sensors"] if sensor["name"] == "camera")
    control_period = env["sim"]["mujoco"]["timestep"] * env["decimation"]
    if not np.isclose(control_period, 0.02):
        raise ValueError("g1_parkour.py requires a 50 Hz policy")
    actuators = {}
    for index, actuator in enumerate(robot["articulation"]["actuators"]):
        actuators[str(index)] = {
            "class_type": "JointPositionActuator",
            "joint_names_expr": actuator["target_names_expr"],
            "stiffness": actuator["stiffness"],
            "damping": actuator["damping"],
        }
    functions = {
        "base_ang_vel": "base_ang_vel",
        "projected_gravity": "projected_gravity",
        "velocity_commands": "generated_commands",
        "joint_pos": "joint_pos_rel",
        "joint_vel": "joint_vel_rel",
        "actions": "last_action",
        "depth_image": "delayed_visualizable_image",
    }
    terms = env["observations"]["policy"]["terms"]
    if list(terms) != list(functions):
        raise ValueError(f"Unsupported policy observation order: {list(terms)}")
    policy = {"history_length": None}
    for name, term in terms.items():
        source_function = term["func"]
        if functions[name] not in source_function:
            raise ValueError(f"Unexpected observation function: {source_function}")
        params = {}
        if name == "velocity_commands":
            params = {"command_name": term["params"]["command_name"]}
        elif name == "depth_image":
            params = {
                key: term["params"][key] for key in ("history_skip_frames", "num_output_frames", "delayed_frame_ranges")
            }
        policy[name] = {
            "func": functions[name],
            "params": params,
            "clip": term["clip"],
            "scale": term["scale"],
            "history_length": term["history_length"],
        }
    action = copy.deepcopy(env["actions"]["joint_pos"])
    if action["actuator_names"] != [".*"] or action["clip"] is not None:
        raise ValueError("Export requires unclipped full-joint position actions")
    action = {
        "class_type": "JointPositionAction",
        "joint_names": [".*"],
        **{key: action[key] for key in ("scale", "offset", "use_default_offset")},
    }
    pipeline = {
        name: {key: value for key, value in camera["noise_pipeline"][name].items() if key not in {"func", "device"}}
        for name in ("crop_and_resize", "gaussian_blur", "depth_normalization")
    }
    camera_period = camera["update_period"] or control_period
    return {
        "policy_joint_order": "instinct_mj",
        "scene": {
            "robot": {"init_state": robot["init_state"], "actuators": actuators},
            "camera": {
                "pattern_cfg": camera["pattern"],
                "offset": camera["offset"],
                "update_period": camera_period,
                "data_histories": camera["data_histories"],
                "noise_pipeline": pipeline,
            },
        },
        "observations": {"policy": policy},
        "actions": {"joint_pos": action},
    }


def export(checkpoint: Path, output: Path):
    """Export the exact training modules and verify normalized end-to-end ONNX inference."""
    with (checkpoint.parent / "params/env.yaml").open() as file:
        env = yaml.unsafe_load(file)
    with (checkpoint.parent / "params/agent.yaml").open() as file:
        agent = yaml.safe_load(file)
    config = build_onboard_config(env)
    camera = config["scene"]["camera"]
    crop = camera["noise_pipeline"]["crop_and_resize"]["crop_region"]
    depth_shape = (
        config["observations"]["policy"]["depth_image"]["params"]["num_output_frames"],
        camera["pattern_cfg"]["height"] - crop[0] - crop[1],
        camera["pattern_cfg"]["width"] - crop[2] - crop[3],
    )
    if depth_shape != (8, 18, 32):
        raise ValueError(f"Unsupported depth shape: {depth_shape}")
    sizes = {
        "base_ang_vel": 3,
        "projected_gravity": 3,
        "velocity_commands": 3,
        "joint_pos": 29,
        "joint_vel": 29,
        "actions": 29,
    }
    segments = OrderedDict(
        (name, (size * config["observations"]["policy"][name]["history_length"],)) for name, size in sizes.items()
    )
    segments["depth_image"] = depth_shape
    critic_segments = OrderedDict([("base_lin_vel", (24,)), *segments.items()])
    policy_config = copy.deepcopy(agent["policy"])
    policy_config.pop("class_name")
    if not policy_config["teacher_depth_encoder"] or policy_config["recurrent_depth"]:
        raise ValueError("Only teacher CNN HybridDepthStudent checkpoints are supported")
    policy = HybridDepthStudent({"policy": segments, "critic": critic_segments}, 29, **policy_config).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy.load_state_dict(state["model_state_dict"], strict=True)
    normalizer_config = copy.deepcopy(agent["normalizers"]["policy"])
    if normalizer_config.pop("class_name") != "EmpiricalNormalization":
        raise ValueError("Unsupported policy normalizer")
    normalizer = EmpiricalNormalization(5376, **normalizer_config).eval()
    normalizer.load_state_dict(state["policy_normalizer_state_dict"], strict=True)

    exported = output / "exported"
    params = output / "params"
    exported.mkdir(parents=True, exist_ok=True)
    params.mkdir(parents=True, exist_ok=True)
    (params / "env.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (params / "agent.yaml").write_text(yaml.safe_dump(agent, sort_keys=False))
    normalizer.export(str(exported / "policy_normalizer.npz"))
    for name, module, shape in (
        ("0-depth_encoder", policy.depth_encoder, (1, *depth_shape)),
        ("actor", policy.actor, (1, 896)),
    ):
        path = exported / f"{name}.onnx"
        torch.onnx.export(
            module,
            torch.zeros(shape),
            str(path),
            input_names=["obs"],
            output_names=["output"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(path))

    depth_session = ort.InferenceSession(str(exported / "0-depth_encoder.onnx"), providers=["CPUExecutionProvider"])
    actor_session = ort.InferenceSession(str(exported / "actor.onnx"), providers=["CPUExecutionProvider"])
    torch.manual_seed(42)
    max_error = 0.0
    for index in range(32):
        raw = torch.randn(1, 5376) if index else torch.zeros(1, 5376)
        raw[:, 768:] = torch.rand(1, 4608)
        with torch.no_grad():
            reference = policy.act_inference(normalizer(raw)).numpy()
        normalized = (raw.numpy() - normalizer.mean.numpy()) / (normalizer.std.numpy() + normalizer.eps)
        latent = depth_session.run(None, {"obs": normalized[:, 768:].reshape(1, *depth_shape)})[0]
        actual = actor_session.run(None, {"obs": np.concatenate([normalized[:, :768], latent], axis=1)})[0]
        np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-5)
        max_error = max(max_error, float(np.max(np.abs(actual - reference))))
    metadata = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "iteration": state["iter"],
        "policy_joint_order": "instinct_mj",
        "obs_format": dict(segments),
        "control_period": 0.02,
        "depth_frame_period": camera["update_period"],
        "normalizer_eps": normalizer.eps,
        "validation_samples": 32,
        "onnx_max_abs_action_error": max_error,
    }
    (exported / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.checkpoint.resolve(), args.output.resolve())
