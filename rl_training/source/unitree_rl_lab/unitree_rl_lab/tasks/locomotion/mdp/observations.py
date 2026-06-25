from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def mob_external_force(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=".*_foot"),
    robot_mass: float = 16.087,
    scale: float = 0.1,
) -> torch.Tensor:
    """Estimate external force on the robot body using a simplified momentum-based observer (MOB).

    Uses Newton's second law on whole-body linear momentum:
        m * a_com = F_contact + m * g + F_ext
        => F_ext_hat = m * a_com - F_contact_sum - m * g

    Linear acceleration is estimated via finite difference of root linear velocity,
    which mirrors IMU-based acceleration estimation and does NOT require
    retain_accelerations=True in the physics settings.

    Args:
        asset_cfg: Configuration for the robot articulation.
        sensor_cfg: Configuration for the contact force sensor (foot bodies).
        robot_mass: Nominal total mass of the robot in kg. Go2 URDF total: 16.087 kg.
        scale: Output scaling factor to normalize for neural network input.
            With scale=0.1, a 100 N external force maps to ~1.0 in observation.

    Returns:
        Estimated external force vector [Fx, Fy, Fz] scaled, shape (num_envs, 3).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    # Current root linear velocity in world frame (num_envs, 3)
    v_current = asset.data.root_lin_vel_w

    # Finite-difference acceleration estimate: a ≈ Δv / Δt
    # On the first call, initialise the velocity buffer to avoid a spike.
    if not hasattr(env, "_mob_prev_lin_vel_w"):
        env._mob_prev_lin_vel_w = v_current.clone()

    a_world = (v_current - env._mob_prev_lin_vel_w) / env.step_dt  # (num_envs, 3)

    # Update velocity buffer for next step
    env._mob_prev_lin_vel_w = v_current.clone()

    # Sum ground reaction forces over all foot bodies in world frame (num_envs, 3)
    # net_forces_w shape: (num_envs, num_bodies, 3)
    F_contact_sum = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].sum(dim=1)

    # Gravity vector in world frame [0, 0, -9.81]
    gravity_w = torch.zeros(3, device=env.device)
    gravity_w[2] = -9.81

    # MOB estimate: F_ext_hat = m*a - F_contact - m*g
    F_ext_hat = robot_mass * a_world - F_contact_sum - robot_mass * gravity_w.unsqueeze(0)

    return F_ext_hat * scale
