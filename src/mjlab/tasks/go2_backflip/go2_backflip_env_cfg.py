
"""
Go2 backflip task configuration.

This module defines the base configuration for Go2 backflip tasks.
Robot-specific configurations are located in the config/ directory.
"""
from __future__ import annotations

import math
from copy import deepcopy

from mjlab.entity.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.manager_term_config import RewardTermCfg
from mjlab.managers.manager_term_config import (
    ActionTermCfg,
    CommandTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.go2_backflip import mdp
from mjlab.tasks.go2_backflip.mdp import BackflipCommandCfg
from mjlab.terrains import TerrainImporterCfg
from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains import TerrainImporterCfg
from mjlab.scene import SceneCfg


# ---------------------------
# Scene / Viewer / Sim
# ---------------------------


SCENE_CFG = SceneCfg(
    terrain=TerrainImporterCfg(
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,
        max_init_terrain_level=0,
    ),
    num_envs=512,
    extent=2.0,
)

VIEWER_CONFIG = ViewerConfig(
    origin_type=ViewerConfig.OriginType.ASSET_BODY,
    asset_name="robot",
    body_name="",  # overridden in create_go2_backflip_env_cfg()
    distance=3.0,
    elevation=-5.0,
    azimuth=90.0,
)

SIM_CFG = SimulationCfg(
    nconmax=128,
    njmax=300,
    mujoco=MujocoCfg(
        timestep=0.005,     # 200 Hz sim
        iterations=10,
        ls_iterations=20,
    ),
)

# Backflip phase windows over phi in [0,1]
STAND_START = [(0.00, 0.10)]
CROUCH      = [(0.10, 0.30)]
TAKEOFF     = [(0.30, 0.55)]
MIDAIR      = [(0.45, 0.75)]
LANDING     = [(0.80, 1.00)]
STAND_END   = [(0.85, 1.00)]


def create_go2_backflip_env_cfg(
    robot_cfg: EntityCfg,
    action_scale: float | dict[str, float],
    viewer_body_name: str,
    site_names: tuple[str, ...],
    feet_sensor_cfg: ContactSensorCfg,
    self_collision_sensor_cfg: ContactSensorCfg,
    foot_friction_geom_names: tuple[str, ...] | str,
    posture_std_standing: dict[str, float],
    posture_std_walking: dict[str, float],
    posture_std_running: dict[str, float],
) -> ManagerBasedRlEnvCfg:
    """Create a Go2 backflip task configuration.

    Note: Some args are intentionally unused here (site_names, friction geom names, posture stds)
    because this is a base config that robot-specific configs can extend.
    """
    scene = deepcopy(SCENE_CFG)
    scene.entities = {"robot": robot_cfg}
    # Keep sensors as a tuple of cfgs; sensor_name resolution happens via cfg.name.
    scene.sensors = tuple(s for s in (feet_sensor_cfg, self_collision_sensor_cfg) if s is not None)

    viewer = deepcopy(VIEWER_CONFIG)
    viewer.body_name = viewer_body_name

    # ---------------------------
    # Actions / Commands
    # ---------------------------

    actions: dict[str, ActionTermCfg] = {
        "joint_pos": JointPositionActionCfg(
            asset_name="robot",
            actuator_names=(".*",),
            scale=action_scale,
            use_default_offset=True,
        )
    }

    commands: dict[str, CommandTermCfg] = {
        "backflip": BackflipCommandCfg(
            resampling_time_range=(2.0, 2.0),
            maneuver_time_s=2.0,
        )
    }

    # ---------------------------
    # Observations
    # ---------------------------

    # Minimal observations (valid Python). Add more later if needed.
    policy_terms: dict[str, ObservationTermCfg] = {
        "base_lin_vel": ObservationTermCfg(
            func=mdp.base_lin_vel,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "base_ang_vel": ObservationTermCfg(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.02, n_max=0.02),
        ),
        "root_height": ObservationTermCfg(
            func=mdp.root_height,
            noise=Unoise(n_min=-0.005, n_max=0.005),
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "last_action": ObservationTermCfg(func=mdp.last_action),
        "backflip_cmd": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "backflip"},
        ),
    }

    observations = {
        "policy": ObservationGroupCfg(
            terms=policy_terms,
            concatenate_terms=True,
            enable_corruption=True,
        ),
        "critic": ObservationGroupCfg(
            terms=policy_terms,
            concatenate_terms=True,
            enable_corruption=True,
        ),
    }

    # ---------------------------
    # Reset events
    # ---------------------------

    events = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
                "velocity_range": {},
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
    }

    # ---------------------------------------------------------------------------
    # Rewards
    #
    # IMPORTANT SIGN CONVENTION:
    # - nonfoot_contact_penalty_gated, default_joint_position_gated, action_rate_l2,
    #   midair_twist_penalty_airborne_gated should have NEGATIVE weights (penalties).
    # ---------------------------------------------------------------------------

    rewards = {
        # -------------------------
        # A) Safety / anti-cheat
        # -------------------------
        "no_nonfoot_support": RewardTermCfg(
            func=mdp.nonfoot_contact_penalty_gated,
            weight=-3.0,
            params={
                "command_name": "backflip",
                "phi_ranges": CROUCH + TAKEOFF + MIDAIR,
                "sensor_name": "nonfoot_contact",
            },
        ),

        # -------------------------
        # B) Stand start/end (stability)
        # -------------------------
        "upright": RewardTermCfg(
            func=mdp.flat_orientation_gated,
            weight=0.3,
            params={
                "std": 0.35,
                "command_name": "backflip",
                "phi_ranges": STAND_START + STAND_END,
            },
        ),
        "default_joint_pos": RewardTermCfg(
            func=mdp.default_joint_position_gated,
            weight=-0.4,
            params={
                "command_name": "backflip",
                "phi_ranges": STAND_START + STAND_END,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),

        # -------------------------
        # C) Crouch / load
        # -------------------------
        "crouch_height": RewardTermCfg(
            func=mdp.track_backflip_height_gated,
            weight=2.0,
            params={
                "std": 0.05,
                "command_name": "backflip",
                "phi_ranges": CROUCH,
                "one_sided": False,
            },
        ),

        # -------------------------
        # D) Takeoff
        # -------------------------
        "takeoff_airborne": RewardTermCfg(
            func=mdp.takeoff_airborne_reward_gated,
            weight=2.0,
            params={
                "command_name": "backflip",
                "phi_ranges": [(0.20, 0.55)],
                "feet_sensor_name": "feet_contact",
                "vz_target": 0.8,
                "vz_sharpness": 6.0,
                "airborne_target": 0.45,
                "contact_sharpness": 6.0,
                "min_base_height": 0.22,
                # If you're using the improved reward fn I gave you, this exists:
                "height_sharpness": 20.0,
            },
        ),
        "takeoff_spin": RewardTermCfg(
            func=mdp.takeoff_pitch_rate_reward_gated,
            weight=2.0,
            params={
                "command_name": "backflip",
                "phi_ranges": TAKEOFF,
                "feet_sensor_name": "feet_contact",
                "min_airborne_frac": 0.35,
                "pitch_rate_target": 6.0,
                "sharpness": 1.2,
            },
        ),

        # -------------------------
        # E) Midair
        # -------------------------
        "midair_spin": RewardTermCfg(
            func=mdp.midair_pitch_rate_reward_airborne_gated,
            weight=1.5,
            params={
                "command_name": "backflip",
                "phi_ranges": MIDAIR,
                "feet_sensor_name": "feet_contact",
                "min_airborne_frac": 0.75,
                "pitch_rate_target": 5.0,
                "sharpness": 1.0,
            },
        ),
        "track_pitch_midair": RewardTermCfg(
            func=mdp.track_backflip_pitch_airborne_gated,
            weight=2.0,
            params={
                "std": 1.2,
                "command_name": "backflip",
                "phi_ranges": MIDAIR,
                "feet_sensor_name": "feet_contact",
                "min_airborne_frac": 0.55,
            },
        ),
        "midair_inverted": RewardTermCfg(
            func=mdp.midair_pitch_inversion_airborne_gated,
            weight=8.0,
            params={
                "command_name": "backflip",
                "phi_ranges": MIDAIR,
                "feet_sensor_name": "feet_contact",
                "min_airborne_frac": 0.55,
                "min_base_height": 0.22,
                # UPDATED PARAMS for the improved inversion reward:
                "std_gz": 0.30,   # want g_b.z -> +1
                "std_gy": 0.40,   # want g_b.y -> 0
                "std_gx": 0.60,   # optional: want g_b.x -> 0 at exact inversion
            },
        ),
        "anti_twist": RewardTermCfg(
            func=mdp.midair_twist_penalty_airborne_gated,
            weight=-0.15,
            params={
                "command_name": "backflip",
                "phi_ranges": MIDAIR,
                "feet_sensor_name": "feet_contact",
                "min_airborne_frac": 0.70,
                "roll_rate_scale": 6.0,
                "yaw_rate_scale": 6.0,
            },
        ),

        # -------------------------
        # F) Landing
        # -------------------------
        "landing_contact": RewardTermCfg(
            func=mdp.landing_feet_contact_reward_gated,
            weight=2.0,
            params={
                "command_name": "backflip",
                "phi_ranges": LANDING,
                "feet_sensor_name": "feet_contact",
            },
        ),

        # -------------------------
        # G) Regularization
        # -------------------------
        "action_rate": RewardTermCfg(
            func=mdp.action_rate_l2,
            weight=-0.005,
            params={},
        ),
    }

    # ---------------------------
    # Terminations
    # ---------------------------

    terminations = {
        "time_out": TerminationTermCfg(
            func=mdp.time_out,
            time_out=True,
        ),
        "fell_over": TerminationTermCfg(
            func=mdp.bad_orientation_gated,
            time_out=False,
            params={
                "limit_angle": math.radians(60.0),
                "command_name": "backflip",
                "phi_ranges": [(0.0, 0.25), (0.90, 1.0)],
            },
        ),
        "too_low": TerminationTermCfg(
            func=mdp.root_height_below_minimum_gated,
            time_out=False,
            params={
                "minimum_height": 0.06,
                "command_name": "backflip",
                "phi_start": 0.85,
            },
        ),
    }

    # ---------------------------
    # Assemble env cfg
    # ---------------------------

    return ManagerBasedRlEnvCfg(
        scene=scene,
        observations=observations,
        actions=actions,
        commands=commands,
        rewards=rewards,
        terminations=terminations,
        events=events,
        sim=SIM_CFG,
        viewer=viewer,
        decimation=4,         # 200 Hz sim / 4 = 50 Hz control
        episode_length_s=2.0,
    )
