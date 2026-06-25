import gymnasium as gym

# Baseline: flat terrain + physical push forces, NO MOB observation (45-dim)
gym.register(
    id="Unitree-Go2-MOB-Baseline",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_baseline:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg_baseline:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.mob_ppo_cfg:MobPPORunnerCfg",
    },
)

# Proposed: flat terrain + physical push forces + MOB observation (48-dim)
gym.register(
    id="Unitree-Go2-MOB-Proposed",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg_mob:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg_mob:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.mob_ppo_cfg:MobPPORunnerCfg",
    },
)
