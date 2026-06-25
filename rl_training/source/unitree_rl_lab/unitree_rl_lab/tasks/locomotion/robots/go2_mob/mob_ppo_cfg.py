"""PPO training configuration for MOB disturbance-rejection study.

Key differences from the default BasePPORunnerCfg:
  - max_iterations: 10000 (sufficient for flat-terrain locomotion)
  - save_interval: 500 (save model checkpoint every 500 iterations)
  - logger: tensorboard logs metrics every iteration automatically
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class MobPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 10000   # flat terrain converges faster than rough terrain
    save_interval = 500      # save checkpoint every 500 iters for progress inspection
    experiment_name = ""     # filled automatically from task name
    empirical_normalization = False

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
