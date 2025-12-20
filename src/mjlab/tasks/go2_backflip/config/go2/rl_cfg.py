"""RL configuration for Unitree Go2 backflip task."""

from mjlab.rl import (
  RslRlOnPolicyRunnerCfg,
  RslRlPpoActorCriticCfg,
  RslRlPpoAlgorithmCfg,
)

UNITREE_GO2_BACKFLIP_RL_CFG = RslRlOnPolicyRunnerCfg(
  policy=RslRlPpoActorCriticCfg(
    init_noise_std=0.5,                 # was 1.0
    actor_obs_normalization=True,
    critic_obs_normalization=True,
    actor_hidden_dims=(512, 256, 128),
    critic_hidden_dims=(512, 256, 128),
    activation="elu",
  ),
  algorithm=RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.005,                 # was 0.01 (optional)
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=3e-4,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
  ),
  experiment_name="go2_backflip",
  save_interval=50,
  num_steps_per_env=64,                 # strongly recommended vs 24
  max_iterations=2000,
)
