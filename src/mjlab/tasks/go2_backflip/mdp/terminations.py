from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.sensor import ContactSensor
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _get_phi(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  return cmd[:, 2]

def _gate_phi_ranges(phi: torch.Tensor, phi_ranges: list[tuple[float, float]]) -> torch.Tensor:
    gate = torch.zeros_like(phi, dtype=torch.bool)
    for a, b in phi_ranges:
        gate |= (phi >= float(a)) & (phi <= float(b))
    return gate  # bool [B]


def illegal_contact(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    return torch.any(sensor.data.found, dim=-1)  # bool [B]


def bad_orientation(
    env: "ManagerBasedRlEnv",
    limit_angle: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terminate when the asset's orientation exceeds the limit angle (ungated)."""
    asset: Entity = env.scene[asset_cfg.name]
    projected_gravity = asset.data.projected_gravity_b  # [B, 3]
    # acos argument can drift slightly out of [-1, 1] numerically -> clamp
    z = torch.clamp(-projected_gravity[:, 2], -1.0, 1.0)
    angle = torch.acos(z).abs()
    return angle > limit_angle  # bool [B]


def bad_orientation_gated(
    env: "ManagerBasedRlEnv",
    limit_angle: float,
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terminate for bad orientation only during specified phi ranges (e.g., start/end)."""
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)
    return bad_orientation(env=env, limit_angle=limit_angle, asset_cfg=asset_cfg) & gate


def root_height_below_minimum(
    env: "ManagerBasedRlEnv",
    minimum_height: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terminate when the asset's root height is below the minimum height (ungated)."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.root_link_pos_w[:, 2] < minimum_height  # bool [B]


def root_height_below_minimum_gated(
  env: "ManagerBasedRlEnv",
  minimum_height: float,
  command_name: str,
  phi_start: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.root_link_pos_w[:, 2]
  phi = _get_phi(env, command_name)
  active = phi >= float(phi_start)
  return (z < float(minimum_height)) & active
# ---------------------------
# Default joint position penalty (gated)
# ---------------------------

def default_joint_position(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Positive cost = L1 deviation from default joint pose."""
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    q = asset.data.joint_pos[:, jids]
    q0 = asset.data.default_joint_pos[:, jids]
    return torch.sum(torch.abs(q - q0), dim=1)  # [B]


def default_joint_position_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Apply default-joint-position cost only in specified phi ranges."""
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)
    return default_joint_position(env=env, asset_cfg=asset_cfg) * gate  # [B]
