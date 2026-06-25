# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a checkpoint with optional push tests and CSV export."""

"""Launch Isaac Sim Simulator first."""

import argparse
import csv
import math
import os
import random
import time
from datetime import datetime

import torch
from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RSL-RL policy with push tests and CSV export.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during playback.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--csv_output", type=str, default=None, help="Output CSV path. Defaults under the checkpoint run.")
parser.add_argument("--max_steps", type=int, default=2000, help="Maximum number of simulation steps to run.")
parser.add_argument("--warmup_steps", type=int, default=0, help="Number of initial steps to skip before writing CSV.")
parser.add_argument("--log_env_id", type=int, default=0, help="Which environment index to export to CSV.")
parser.add_argument("--push_env_id", type=int, default=0, help="Which environment index receives the push test.")
parser.add_argument("--disable_push", action="store_true", default=False, help="Disable push disturbance injection.")
parser.add_argument("--push_start_step", type=int, default=100, help="Step index where push testing starts.")
parser.add_argument("--push_interval_steps", type=int, default=250, help="Step interval between push events.")
parser.add_argument("--push_duration_steps", type=int, default=1, help="How many steps each push is applied for.")
parser.add_argument(
    "--push_magnitude_range",
    type=float,
    nargs=2,
    default=(0.3, 0.8),
    metavar=("MIN", "MAX"),
    help="Velocity kick magnitude range in m/s for each push event.",
)
parser.add_argument(
    "--push_z_range",
    type=float,
    nargs=2,
    default=(0.0, 0.0),
    metavar=("MIN", "MAX"),
    help="Optional vertical push range in m/s.",
)
parser.add_argument("--push_seed", type=int, default=0, help="Random seed used to sample push directions and magnitudes.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

try:
    from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
except ImportError:

    def get_published_pretrained_checkpoint(*args, **kwargs):
        return None


def _sanitize_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)


def _unwrap_obs(obs):
    if isinstance(obs, tuple):
        return obs[0]
    return obs


def _default_csv_path(log_dir: str, resume_path: str) -> str:
    export_dir = os.path.join(log_dir, "push_eval")
    os.makedirs(export_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    checkpoint_name = os.path.splitext(os.path.basename(resume_path))[0]
    return os.path.join(export_dir, f"{checkpoint_name}_{timestamp}.csv")


def _build_csv_header(joint_names: list[str], foot_names: list[str]) -> list[str]:
    header = [
        "step",
        "time_sec",
        "env_id",
        "push_target_env_id",
        "push_applied",
        "push_started",
        "push_event_id",
        "push_delta_v_x",
        "push_delta_v_y",
        "push_delta_v_z",
        "command_lin_vel_x",
        "command_lin_vel_y",
        "command_ang_vel_z",
        "base_pos_w_x",
        "base_pos_w_y",
        "base_pos_w_z",
        "base_quat_w",
        "base_quat_x",
        "base_quat_y",
        "base_quat_z",
        "base_lin_vel_b_x",
        "base_lin_vel_b_y",
        "base_lin_vel_b_z",
        "base_ang_vel_b_x",
        "base_ang_vel_b_y",
        "base_ang_vel_b_z",
    ]
    header.extend(f"joint_pos_{_sanitize_name(name)}" for name in joint_names)
    header.extend(f"joint_vel_{_sanitize_name(name)}" for name in joint_names)
    header.extend(f"joint_torque_{_sanitize_name(name)}" for name in joint_names)
    header.extend(f"action_{_sanitize_name(name)}" for name in joint_names)
    for foot_name in foot_names:
        safe_name = _sanitize_name(foot_name)
        header.extend(
            [
                f"foot_force_{safe_name}_x",
                f"foot_force_{safe_name}_y",
                f"foot_force_{safe_name}_z",
            ]
        )
    return header


def _apply_velocity_push(robot, scene, env_id: int, push_delta_v: torch.Tensor) -> None:
    device = robot.data.root_pos_w.device
    env_ids = torch.tensor([env_id], device=device, dtype=torch.long)
    root_pos_w = robot.data.root_pos_w.clone()
    root_quat_w = robot.data.root_quat_w.clone()
    root_lin_vel_w = robot.data.root_lin_vel_w.clone()
    if hasattr(robot.data, "root_ang_vel_w"):
        root_ang_vel_w = robot.data.root_ang_vel_w.clone()
    else:
        # Fallback for versions exposing only body-frame angular velocity.
        root_ang_vel_w = robot.data.root_ang_vel_b.clone()
    root_lin_vel_w[env_id] += push_delta_v
    root_state = torch.cat(
        [root_pos_w[env_ids], root_quat_w[env_ids], root_lin_vel_w[env_ids], root_ang_vel_w[env_ids]],
        dim=-1,
    )
    robot.write_root_state_to_sim(root_state, env_ids=env_ids)
    scene.write_data_to_sim()


def main():
    """Play with RSL-RL agent and export push-test traces to CSV."""
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    if not resume_path:
        raise FileNotFoundError("Could not resolve a policy checkpoint path.")

    log_dir = os.path.dirname(resume_path)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play_push"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during push evaluation.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    if not hasattr(agent_cfg, "class_name") or agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        from rsl_rl.runners import DistillationRunner

        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    policy = runner.get_inference_policy(device=env.unwrapped.device)
    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic

    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    robot = env.unwrapped.scene["robot"]
    contact_sensor = env.unwrapped.scene.sensors["contact_forces"]
    num_envs = env.unwrapped.num_envs
    if not (0 <= args_cli.log_env_id < num_envs):
        raise ValueError(f"--log_env_id must be in [0, {num_envs - 1}], got {args_cli.log_env_id}")
    if not (0 <= args_cli.push_env_id < num_envs):
        raise ValueError(f"--push_env_id must be in [0, {num_envs - 1}], got {args_cli.push_env_id}")

    joint_names = list(robot.data.joint_names)
    foot_body_ids = robot.find_bodies(".*_foot", preserve_order=True)[0]
    foot_body_ids = torch.as_tensor(foot_body_ids, device=env.unwrapped.device, dtype=torch.long)
    foot_names = [robot.data.body_names[int(body_id)] for body_id in foot_body_ids.detach().cpu().tolist()]

    csv_path = args_cli.csv_output if args_cli.csv_output else _default_csv_path(log_dir, resume_path)
    csv_dir = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(_build_csv_header(joint_names, foot_names))

    dt = env.unwrapped.step_dt
    obs = _unwrap_obs(env.get_observations())

    push_rng = random.Random(args_cli.push_seed)
    push_event_id = 0
    push_remaining_steps = 0
    next_push_step = max(args_cli.push_start_step, 0)
    push_delta_v = torch.zeros(3, device=env.unwrapped.device)
    push_interval_steps = max(args_cli.push_interval_steps, 1)
    push_duration_steps = max(args_cli.push_duration_steps, 1)

    print("\n" + "=" * 50)
    print("神经网络实际使用的关节顺序:", joint_names)
    print("CSV 导出路径:", csv_path)
    print("=" * 50 + "\n")

    timestep = 0
    try:
        while simulation_app.is_running() and timestep < args_cli.max_steps:
            start_time = time.time()
            push_started = 0
            push_applied = 0
            applied_push_delta_v = torch.zeros(3, device=env.unwrapped.device)

            if not args_cli.disable_push and push_remaining_steps == 0 and timestep >= next_push_step:
                push_event_id += 1
                magnitude = push_rng.uniform(*args_cli.push_magnitude_range)
                angle = push_rng.uniform(-math.pi, math.pi)
                delta_v_z = push_rng.uniform(*args_cli.push_z_range)
                push_delta_v = torch.tensor(
                    [magnitude * math.cos(angle), magnitude * math.sin(angle), delta_v_z],
                    dtype=robot.data.root_lin_vel_w.dtype,
                    device=env.unwrapped.device,
                )
                push_remaining_steps = push_duration_steps
                next_push_step += push_interval_steps
                push_started = 1
                print(
                    f"[INFO] Push event {push_event_id}: step={timestep}, "
                    f"delta_v={[round(v, 4) for v in push_delta_v.detach().cpu().tolist()]}"
                )

            with torch.inference_mode():
                actions = policy(obs)
                if push_remaining_steps > 0:
                    _apply_velocity_push(robot, env.unwrapped.scene, args_cli.push_env_id, push_delta_v)
                    push_applied = 1
                    applied_push_delta_v = push_delta_v.clone()
                    push_remaining_steps -= 1
                obs, _, _, _ = env.step(actions)
                obs = _unwrap_obs(obs)

            if timestep >= args_cli.warmup_steps:
                env_id = args_cli.log_env_id
                if hasattr(env.unwrapped, "command_manager"):
                    command = env.unwrapped.command_manager.get_command("base_velocity")[env_id].detach().cpu().tolist()
                else:
                    command = [0.0, 0.0, 0.0]

                row = [
                    timestep,
                    timestep * dt,
                    env_id,
                    args_cli.push_env_id,
                    push_applied,
                    push_started,
                    push_event_id,
                    *applied_push_delta_v.detach().cpu().tolist(),
                    *command,
                    *robot.data.root_pos_w[env_id].detach().cpu().tolist(),
                    *robot.data.root_quat_w[env_id].detach().cpu().tolist(),
                    *robot.data.root_lin_vel_b[env_id].detach().cpu().tolist(),
                    *robot.data.root_ang_vel_b[env_id].detach().cpu().tolist(),
                    *robot.data.joint_pos[env_id].detach().cpu().tolist(),
                    *robot.data.joint_vel[env_id].detach().cpu().tolist(),
                    *robot.data.applied_torque[env_id].detach().cpu().tolist(),
                    *actions[env_id].detach().cpu().tolist(),
                    *contact_sensor.data.net_forces_w[env_id, foot_body_ids, :].reshape(-1).detach().cpu().tolist(),
                ]
                csv_writer.writerow(row)

            timestep += 1
            if timestep % 100 == 0:
                csv_file.flush()

            if args_cli.video and timestep >= args_cli.video_length:
                break

            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        csv_file.flush()
        csv_file.close()
        env.close()
        print(f"[INFO] CSV saved to: {csv_path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
