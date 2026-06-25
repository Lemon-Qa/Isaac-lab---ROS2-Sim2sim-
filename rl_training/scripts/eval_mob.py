"""Force-sweep evaluation script for MOB disturbance study.

For each force magnitude in --eval_forces, runs the trained policy in simulation,
applies a constant horizontal external force to the robot base, and records:
  - Survival rate  (timeout = survived, base_contact/bad_orientation = fell)
  - Mean episode length
  - Fall count

Usage examples:
  # Evaluate Baseline model
  python eval_mob.py \
      --task Unitree-Go2-MOB-Baseline \
      --checkpoint /path/to/logs/.../model_3000.pt \
      --headless

  # Evaluate MOB Proposed model with same checkpoint directory
  python eval_mob.py \
      --task Unitree-Go2-MOB-Proposed \
      --checkpoint /path/to/logs/.../model_3000.pt \
      --eval_forces 0,20,40,50,60,80,100,120,150 \
      --episodes_per_force 200 \
      --num_envs 64 \
      --headless
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import os

from isaaclab.app import AppLauncher

# local imports
sys.path.insert(0, os.path.dirname(__file__))
import cli_args  # isort: skip

# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #
parser = argparse.ArgumentParser(description="Evaluate MOB vs Baseline under external push forces.")
parser.add_argument("--task", type=str, required=True,
                    help="Registered task name, e.g. 'Unitree-Go2-MOB-Baseline' or 'Unitree-Go2-MOB-Proposed'.")
parser.add_argument("--ckpt_path", type=str, required=True,
                    help="Absolute path to the model .pt checkpoint file.")
parser.add_argument("--eval_forces", type=str, default="0,20,40,50,60,80,100,120,150",
                    help="Comma-separated list of force magnitudes in Newtons to evaluate.")
parser.add_argument("--num_envs", type=int, default=64,
                    help="Number of parallel simulation environments.")
parser.add_argument("--episodes_per_force", type=int, default=200,
                    help="Number of complete episodes to collect per force level.")
parser.add_argument("--force_dir", type=str, default="random",
                    choices=["x", "y", "random"],
                    help="Direction of the constant push force. 'random' re-randomizes each episode.")
parser.add_argument("--output_csv", type=str, default=None,
                    help="Path to save the result CSV. Defaults to checkpoint directory.")

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# Force headless for non-interactive evaluation
if not hasattr(args_cli, "headless"):
    args_cli.headless = True

# Launch simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Post-launch imports (Isaac Sim must be running first)."""

import csv
import math
from importlib.metadata import version

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


# --------------------------------------------------------------------------- #
# Force application helpers
# --------------------------------------------------------------------------- #

def _build_force_tensor(num_envs: int, num_bodies: int, force_magnitude: float,
                        force_dir: str, env_ids=None, device="cuda"):
    """Build (N, num_bodies, 3) force tensor.

    Args:
        num_envs: Total parallel environments.
        num_bodies: Number of body targets (usually 1 for base).
        force_magnitude: Force in Newtons.
        force_dir: 'x', 'y', or 'random' (random horizontal direction).
        env_ids: If provided, only build for these env indices (shape [K]).
        device: Torch device string.

    Returns:
        forces tensor of shape (N_or_K, num_bodies, 3)
    """
    n = len(env_ids) if env_ids is not None else num_envs
    forces = torch.zeros(n, num_bodies, 3, device=device)

    if force_magnitude <= 0.0:
        return forces

    if force_dir == "x":
        forces[:, :, 0] = force_magnitude
    elif force_dir == "y":
        forces[:, :, 1] = force_magnitude
    else:  # random horizontal direction
        angles = torch.rand(n, num_bodies, device=device) * 2 * math.pi
        forces[:, :, 0] = force_magnitude * torch.cos(angles)
        forces[:, :, 1] = force_magnitude * torch.sin(angles)

    return forces


def apply_constant_force(robot, force_magnitude: float, num_envs: int,
                         base_body_ids: list, force_dir: str,
                         env_ids=None):
    """Apply (or clear) a constant force to the robot base via permanent wrench composer.

    Args:
        robot: Isaac Lab Articulation object.
        force_magnitude: Force magnitude in Newtons. 0 clears forces.
        num_envs: Total parallel environments.
        base_body_ids: List of body IDs for the robot base.
        force_dir: 'x', 'y', or 'random'.
        env_ids: Tensor of environment indices. If None, applies to all envs.
    """
    if env_ids is None:
        env_ids = torch.arange(num_envs, device=robot.device)

    forces = _build_force_tensor(
        num_envs=num_envs,
        num_bodies=len(base_body_ids),
        force_magnitude=force_magnitude,
        force_dir=force_dir,
        env_ids=env_ids,
        device=robot.device,
    )
    torques = torch.zeros_like(forces)

    robot.permanent_wrench_composer.set_forces_and_torques(
        forces=forces,
        torques=torques,
        body_ids=base_body_ids,
        env_ids=env_ids,
    )


# --------------------------------------------------------------------------- #
# Per-force-level evaluation
# --------------------------------------------------------------------------- #

def evaluate_one_force(env, policy, robot, base_body_ids: list,
                       force_magnitude: float, force_dir: str,
                       episodes_per_force: int):
    """Evaluate the policy under a constant push force.

    Episode detection strategy: directly read env.unwrapped.episode_length_buf.
    When episode_length_buf[i] is smaller than in the previous step, env i just
    reset (episode ended). This is more reliable than relying on the 'dones' signal
    returned by the RSL-RL VecEnvWrapper, whose format varies across versions.

    Timeout (survived)  : episode length == max_steps - 1
    Early termination (fell): episode length < max_steps - 1

    Returns:
        dict with keys: survived, fell, total_episodes, survival_rate, mean_ep_len
    """
    num_envs = env.num_envs
    device = robot.device
    base_env = env.unwrapped  # Isaac Lab ManagerBasedRLEnv

    # Max episode length in policy steps (episode_length_s / step_dt)
    max_steps = int(base_env.max_episode_length)

    # Get initial observations
    if version("rsl-rl-lib").startswith("2.3."):
        obs, _ = env.get_observations()
    else:
        obs = env.get_observations()

    # Apply initial forces to all environments
    all_env_ids = torch.arange(num_envs, device=device)
    apply_constant_force(robot, force_magnitude, num_envs, base_body_ids, force_dir,
                         env_ids=all_env_ids)

    # Snapshot of episode_length_buf before the first step
    prev_ep_len = base_env.episode_length_buf.clone()

    survived = 0
    fell = 0
    total_ep_len = 0
    last_print = 0

    while (survived + fell) < episodes_per_force:
        with torch.inference_mode():
            actions = policy(obs)
            obs, _rewards, _dones, _info = env.step(actions)

        # Read current episode lengths after the step.
        # Isaac Lab step() sequence: increment buf → check termination → reset buf to 0.
        # Therefore: after step(), episode_length_buf[i] == 0  <=>  env i just reset.
        # This handles BOTH normal timeout AND rapid consecutive falls (buf: 0→1→fall→0).
        curr_ep_len = base_env.episode_length_buf

        reset_mask = (curr_ep_len == 0)
        reset_ids = reset_mask.nonzero(as_tuple=False).squeeze(-1)

        if reset_ids.numel() > 0:
            for idx in reset_ids:
                # Episode length = prev_ep_len + 1 (step increments before termination check)
                ep_len = prev_ep_len[idx].item() + 1
                total_ep_len += ep_len
                # Timeout if ran the full episode duration, fall if terminated early
                if ep_len >= max_steps:
                    survived += 1
                else:
                    fell += 1

            # Re-apply forces to reset environments
            apply_constant_force(robot, force_magnitude, num_envs, base_body_ids,
                                  force_dir, env_ids=reset_ids)

        # Progress report every 50 completed episodes
        total_done = survived + fell
        if total_done >= last_print + 50:
            last_print = total_done
            rate = survived / max(total_done, 1) * 100
            print(f"    [{force_magnitude:>5.0f}N] {total_done:>4d}/{episodes_per_force} episodes "
                  f"| survival {rate:5.1f}%")

        prev_ep_len = curr_ep_len.clone()

    # Clear forces after evaluation (safety)
    zero_ids = torch.arange(num_envs, device=device)
    apply_constant_force(robot, 0.0, num_envs, base_body_ids, force_dir, env_ids=zero_ids)

    total_episodes = survived + fell
    survival_rate = survived / max(total_episodes, 1)
    mean_ep_len = total_ep_len / max(total_episodes, 1)

    return {
        "force_N": force_magnitude,
        "survival_rate": survival_rate,
        "survived": survived,
        "fell": fell,
        "total_episodes": total_episodes,
        "mean_ep_len": mean_ep_len,
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    force_levels = [float(f.strip()) for f in args_cli.eval_forces.split(",")]

    # ---- Build environment config ----
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=True,
        entry_point_key="play_env_cfg_entry_point",
    )

    # Disable the curriculum push event during evaluation.
    # We apply forces manually below, and we don't want the curriculum interfering.
    # Setting the field to None removes it from the EventManager.
    env_cfg.events.push_robot = None

    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # ---- Create environment ----
    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # ---- Load checkpoint ----
    checkpoint_path = retrieve_file_path(args_cli.ckpt_path)
    print(f"\n[INFO] Loading checkpoint: {checkpoint_path}")
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # ---- Get robot and base body IDs ----
    robot = env.unwrapped.scene["robot"]
    base_body_ids, base_body_names = robot.find_bodies(["base"])
    print(f"[INFO] Base body IDs: {base_body_ids} -> {base_body_names}")
    print(f"[INFO] Num envs: {env.num_envs}")

    # ---- Run evaluation sweep ----
    header = (
        f"\n{'='*64}\n"
        f"  Task       : {args_cli.task}\n"
        f"  Checkpoint : {os.path.basename(checkpoint_path)}\n"
        f"  Force dir  : {args_cli.force_dir}\n"
        f"  Episodes/F : {args_cli.episodes_per_force}\n"
        f"  Forces (N) : {force_levels}\n"
        f"{'='*64}"
    )
    print(header)

    results = []
    for force in force_levels:
        print(f"\n  Evaluating {force:.0f} N ...")
        result = evaluate_one_force(
            env=env,
            policy=policy,
            robot=robot,
            base_body_ids=base_body_ids,
            force_magnitude=force,
            force_dir=args_cli.force_dir,
            episodes_per_force=args_cli.episodes_per_force,
        )
        results.append(result)
        print(f"  -> {force:.0f}N: survival={result['survival_rate']*100:.1f}%  "
              f"mean_ep_len={result['mean_ep_len']:.1f}  "
              f"({result['survived']}/{result['total_episodes']})")

    # ---- Print summary table ----
    print(f"\n{'='*64}")
    print(f"{'Force(N)':<12} {'Survival%':<14} {'MeanEpLen':<12} {'Survived':<10} {'Fell'}")
    print("-" * 60)
    for r in results:
        print(f"{r['force_N']:<12.0f} {r['survival_rate']*100:<14.1f} "
              f"{r['mean_ep_len']:<12.1f} {r['survived']:<10} {r['fell']}")
    print(f"{'='*64}\n")

    # ---- Save CSV ----
    if args_cli.output_csv is None:
        ckpt_dir = os.path.dirname(args_cli.ckpt_path)
        tag = "mob_proposed" if "Proposed" in args_cli.task else "baseline"
        args_cli.output_csv = os.path.join(ckpt_dir, f"eval_force_sweep_{tag}.csv")

    os.makedirs(os.path.dirname(os.path.abspath(args_cli.output_csv)), exist_ok=True)
    fieldnames = ["force_N", "survival_rate", "survived", "fell", "total_episodes", "mean_ep_len"]
    with open(args_cli.output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"[INFO] Results saved to: {args_cli.output_csv}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
