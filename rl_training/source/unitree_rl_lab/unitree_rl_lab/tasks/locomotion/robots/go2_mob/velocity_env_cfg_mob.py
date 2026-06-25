"""MOB-augmented environment configuration for disturbance-aware locomotion study.

Differences from velocity_env_cfg_baseline.py (the only change):
  - PolicyCfg adds mob_external_force observation (3-dim) -> total 48-dim
  - CriticCfg also adds the true external force for privileged training

Everything else (terrain, events, rewards, terminations) is identical to baseline.
This ensures the ONLY variable between the two experiments is the MOB observation.
"""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.tasks.locomotion import mdp

# Re-use everything from baseline, only override ObservationsCfg
from .velocity_env_cfg_baseline import (
    ActionsCfg,
    CommandsCfg,
    EventCfg,
    RewardsCfg,
    RobotEnvCfg as BaselineEnvCfg,
    RobotSceneCfg,
    TerminationsCfg,
)


@configclass
class ObservationsCfg:
    """48-dim observations: 45-dim proprioceptive + 3-dim MOB external force estimate."""

    @configclass
    class PolicyCfg(ObsGroup):
        # --- Original 45-dim proprioceptive observations (unchanged) ---
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))

        # --- NEW: 3-dim MOB external force estimate ---
        # scale=0.1 maps ±100N to approximately ±1.0 for the network
        mob_ext_force = ObsTerm(
            func=mdp.mob_external_force,
            clip=(-5.0, 5.0),
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "robot_mass": 16.087,
                "scale": 0.1,
            },
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Critic has privileged access: same as baseline critic + true external force."""
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100, 100))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100))
        velocity_commands = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, clip=(-100, 100))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, clip=(-100, 100))
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.01, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action, clip=(-100, 100))
        # Critic also sees the MOB estimate for value function learning
        mob_ext_force = ObsTerm(
            func=mdp.mob_external_force,
            clip=(-5.0, 5.0),
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "robot_mass": 16.087,
                "scale": 0.1,
            },
        )

    critic: CriticCfg = CriticCfg()


@configclass
class RobotEnvCfg(BaselineEnvCfg):
    """MOB-proposed: identical to baseline but with 48-dim observations."""

    observations: ObservationsCfg = ObservationsCfg()


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
