"""Go2 backflip env config entrypoints."""

from mjlab.utils.retval import retval

from mjlab.asset_zoo.robots.unitree_go2.go2_constants import (
  GO2_ACTION_SCALE,
  get_go2_robot_cfg,
)
from mjlab.sensor import ContactSensorCfg, ContactMatch
from mjlab.tasks.go2_backflip.go2_backflip_env_cfg import create_go2_backflip_env_cfg

FEET_GEOMS = (
    "FR_foot_collision",
    "FL_foot_collision",
    "RR_foot_collision",
    "RL_foot_collision",
)

NONFOOT_GEOMS = (
  "base_collision",
  "trunk_collision",
  "lidar_collision",

  "FR_hip_collision", "FR_thigh_collision", "FR_calf_collision1", "FR_calf_collision2",
  "FL_hip_collision", "FL_thigh_collision", "FL_calf_collision1", "FL_calf_collision2",
  "RR_hip_collision", "RR_thigh_collision", "RR_calf_collision1", "RR_calf_collision2",
  "RL_hip_collision", "RL_thigh_collision", "RL_calf_collision1", "RL_calf_collision2",
)


@retval
def _UNITREE_GO2_BACKFLIP_ENV_CFG():
  feet_sensor_cfg = ContactSensorCfg(
      name="feet_contact",
      primary=ContactMatch(
          mode="geom",
          pattern=FEET_GEOMS,   # match these geoms inside the entity below
          entity="robot",
          exclude=(),
      ),
      secondary=None,           # contact with anything (terrain, etc.)
      fields=("found", "force"),  # DO NOT include "current_air_time" here
      reduce="netforce",
      num_slots=1,              # <-- IMPORTANT: 1 slot per foot (shape [B,4])
      secondary_policy="any",
      track_air_time=True,      # enables current_air_time internally
      global_frame=False,
      debug=False,
  )

  nonfoot_sensor_cfg = ContactSensorCfg(
      name="nonfoot_contact",
      primary=ContactMatch(
          mode="geom",
          pattern=NONFOOT_GEOMS,
          entity="robot",
          exclude=(),
      ),
      secondary=None,                 # contact with anything (terrain)
      fields=("found",),              # we only need found
      reduce="maxforce",              # doesn't matter much for found
      num_slots=1,
      secondary_policy="any",
      track_air_time=False,
      global_frame=False,
      debug=False,
  )

  cfg = create_go2_backflip_env_cfg(
    robot_cfg=get_go2_robot_cfg(),
    action_scale=GO2_ACTION_SCALE,
    viewer_body_name="trunk",
    site_names=(),  # fill later if needed
    feet_sensor_cfg=feet_sensor_cfg,
    self_collision_sensor_cfg=nonfoot_sensor_cfg,
    foot_friction_geom_names=("FR_foot_collision", "FL_foot_collision", "RR_foot_collision", "RL_foot_collision"),
    posture_std_standing={},
    posture_std_walking={},
    posture_std_running={},
  )
  return cfg


UNITREE_GO2_BACKFLIP_ENV_CFG = _UNITREE_GO2_BACKFLIP_ENV_CFG
