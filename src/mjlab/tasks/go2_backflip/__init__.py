"""Register Go2 backflip task with the mjlab task registry."""

from mjlab.tasks.registry import register_mjlab_task

from mjlab.tasks.go2_backflip.config.go2 import UNITREE_GO2_BACKFLIP_ENV_CFG
from mjlab.tasks.go2_backflip.config.go2.rl_cfg import UNITREE_GO2_BACKFLIP_RL_CFG

register_mjlab_task(
  task_id="Mjlab-Backflip-Unitree-Go2",
  env_cfg=UNITREE_GO2_BACKFLIP_ENV_CFG,
  rl_cfg=UNITREE_GO2_BACKFLIP_RL_CFG,
)
