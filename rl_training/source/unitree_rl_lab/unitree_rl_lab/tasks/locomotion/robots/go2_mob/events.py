"""Custom event functions for the MOB disturbance study.

Implements a curriculum-based external force that automatically ramps up
from zero to max_force between ramp_start_iter and ramp_end_iter,
with no manual intervention required during training.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import sample_uniform

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def curriculum_push_force(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    max_force: float = 50.0,
    ramp_start_iter: int = 2000,
    ramp_end_iter: int = 2500,
):
    """Apply horizontal push forces with automatic curriculum ramp-up.

    Force schedule:
        - iter < ramp_start_iter  : no force (Phase 1: learn to walk)
        - ramp_start_iter <= iter < ramp_end_iter : linear ramp 0 → max_force
        - iter >= ramp_end_iter   : constant max_force (Phase 2: disturbance rejection)

    Force is applied as a random horizontal impulse (x-y plane only) to the robot base.

    Args:
        env: The RL environment.
        env_ids: Environment indices to apply the force to.
        asset_cfg: Scene entity config for the robot (must include body_names="base").
        max_force: Maximum force magnitude in Newtons. Default 50 N for Go2.
        ramp_start_iter: Iteration at which force begins ramping up. Default 2000.
        ramp_end_iter: Iteration at which force reaches max_force. Default 2500.
    """
    asset: Articulation = env.scene[asset_cfg.name]

    # Estimate current training iteration from total physics steps.
    # steps_per_iter = num_steps_per_env (24) * decimation (4) = 96 physics steps per policy iter.
    # Note: common_step_counter counts policy-level steps (after decimation), not raw physics steps.
    steps_per_iter = 24  # num_steps_per_env in PPO config
    current_iter = int(getattr(env, "common_step_counter", 0)) // steps_per_iter

    # Compute current force magnitude based on curriculum schedule
    if current_iter < ramp_start_iter:
        return  # Phase 1: no disturbance

    progress = min(
        (current_iter - ramp_start_iter) / max(ramp_end_iter - ramp_start_iter, 1),
        1.0,
    )
    current_max_force = max_force * progress

    if current_max_force < 0.5:
        return  # Skip negligible forces

    # Sample random horizontal forces in the x-y plane (no vertical force)
    num_bodies = len(asset_cfg.body_ids) if isinstance(asset_cfg.body_ids, (list, tuple)) else 1
    forces = torch.zeros(len(env_ids), num_bodies, 3, device=asset.device)
    # Random direction in x-y plane, magnitude uniformly sampled in [0, current_max_force]
    magnitude = sample_uniform(0.0, current_max_force, (len(env_ids), num_bodies), asset.device)
    angle = torch.rand(len(env_ids), num_bodies, device=asset.device) * 2 * torch.pi
    forces[..., 0] = magnitude * torch.cos(angle)  # Fx
    forces[..., 1] = magnitude * torch.sin(angle)  # Fy
    # forces[..., 2] = 0  (no vertical force, already zero)

    torques = torch.zeros_like(forces)

    # Apply to simulation via permanent wrench composer
    asset.permanent_wrench_composer.set_forces_and_torques(
        forces=forces,
        torques=torques,
        body_ids=asset_cfg.body_ids,
        env_ids=env_ids,
    )
