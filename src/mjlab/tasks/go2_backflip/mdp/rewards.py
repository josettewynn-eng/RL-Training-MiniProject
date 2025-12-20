"""
Backflip rewards (phase-aware + contact-aware) — IMPROVED (paste-ready)

Command = [h_des, pitch_des, phi]

Key improvements vs your version:
- FIXED: inversion reward no longer uses roll/pitch-from-gravity (singular near inversion).
        Uses projected_gravity_b directly for a stable inverted metric.
- Softer/less-sparse takeoff gating: height is shaped (sigmoid) instead of hard-thresholded.
- More robust helpers + clearer semantics.

IMPORTANT CONFIG NOTE:
Several functions below return "penalties" as positive numbers (bigger = worse).
Make sure your reward config uses NEGATIVE weights for these penalties:
- default_joint_position(_gated)
- action_rate_l2
- nonfoot_contact_penalty_gated
- midair_twist_penalty_airborne_gated
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# Set sign so that +pitch_rate corresponds to *backflip*.
# If you still see frontflips, flip this to -1.0.
BACKFLIP_DIR = 1.0


# ---------------------------
# Helpers
# ---------------------------

def _stage_scale(env: "ManagerBasedRlEnv", stages: list[tuple[int, float]]) -> float:
    """Piecewise-constant schedule based on env.common_step_counter.
    stages: [(step0, value0), (step1, value1), ...] sorted by step.
    """
    c = int(env.common_step_counter)
    s = float(stages[0][1]) if len(stages) > 0 else 1.0
    for step, val in stages:
        if c >= int(step):
            s = float(val)
    return s


def _get_phi(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."
    return cmd[:, 2]  # [B]


def _gate_phi_ranges(phi: torch.Tensor, phi_ranges: list[tuple[float, float]]) -> torch.Tensor:
    """Return float gate in {0,1} for phi in any provided range."""
    gate = torch.zeros_like(phi, dtype=torch.bool)
    for a, b in phi_ranges:
        gate |= (phi >= float(a)) & (phi <= float(b))
    return gate.float()


def _wrap_to_pi(x: torch.Tensor) -> torch.Tensor:
    two_pi = 2.0 * torch.pi
    return (x + torch.pi) % two_pi - torch.pi


def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


def _feet_contact(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """Return [B,4] binary contact per foot from mjlab ContactSensor.

    mjlab semantics: found == 0 -> no contact, found > 0 -> contact
    """
    sensor: ContactSensor = env.scene[sensor_name]
    f = sensor.data.found
    assert f is not None, "ContactSensor must include field 'found'"

    # convert to float [0,1]
    if f.dtype == torch.bool:
        c = f.float()
    else:
        c = (f > 0).float()

    # flatten any extra dims into contact groups
    if c.ndim > 2:
        c = c.reshape(c.shape[0], -1)

    # if more than 4 contacts provided (e.g., multiple geoms per foot),
    # reduce to 4 by max-over-subgeoms.
    if c.shape[1] != 4 and (c.shape[1] % 4 == 0):
        c = c.reshape(c.shape[0], 4, -1).amax(dim=2)

    assert c.shape[1] == 4, f"Expected 4 feet contacts, got shape {tuple(c.shape)}"
    return c  # [B,4]


def _num_feet_in_contact(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    c = _feet_contact(env, sensor_name)  # [B, 4]
    return torch.sum(c, dim=1)  # [B]


def _airborne_fraction(env: "ManagerBasedRlEnv", sensor_name: str) -> torch.Tensor:
    """1.0 = no feet contact, 0.0 = all 4 feet contact."""
    c = _feet_contact(env, sensor_name)          # [B,4]
    contact_frac = c.mean(dim=1)                 # [B]
    return 1.0 - contact_frac                    # [B]


def _root_ang_vel(env: "ManagerBasedRlEnv", asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    """Return root angular velocity [B,3]. Prefer body frame if available."""
    asset: Entity = env.scene[asset_cfg.name]
    w = getattr(asset.data, "root_link_ang_vel_b", None)
    if w is None:
        w = getattr(asset.data, "root_link_ang_vel_w", None)
    assert w is not None, "No root angular velocity found (expected root_link_ang_vel_b or root_link_ang_vel_w)."
    return w


# ---------------------------
# Core flip rewards
# ---------------------------

def takeoff_airborne_reward_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    feet_sensor_name: str,
    vz_target: float = 1.0,
    vz_sharpness: float = 6.0,
    airborne_target: float = 0.75,
    contact_sharpness: float = 10.0,
    min_base_height: float = 0.22,          # lowered default vs 0.30
    height_sharpness: float = 20.0,         # NEW: smooth gate on height
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward upward takeoff and getting feet off the ground.

    Improvements:
    - height gating is smooth (sigmoid) so it isn't totally zero early.
    """
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)

    asset: Entity = env.scene[asset_cfg.name]

    airborne_frac = _airborne_fraction(env, feet_sensor_name)
    vz = asset.data.root_link_lin_vel_w[:, 2]
    z = asset.data.root_link_pos_w[:, 2]

    vz_score = _sigmoid((vz - float(vz_target)) * float(vz_sharpness))
    air_score = _sigmoid((airborne_frac - float(airborne_target)) * float(contact_sharpness))
    h_score = _sigmoid((z - float(min_base_height)) * float(height_sharpness))

    # still require "going up a bit" to avoid rewarding falling-off-ledge style behaviors
    gate_v = (vz > 0.05).float()

    return gate * gate_v * (vz_score * air_score * h_score)


def takeoff_pitch_rate_reward_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    feet_sensor_name: str,
    min_airborne_frac: float = 0.25,     # slightly easier than 0.35
    pitch_rate_target: float = 6.0,
    sharpness: float = 1.2,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Encourage signed backflip pitch rate once partially airborne."""
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)

    airborne_frac = _airborne_fraction(env, feet_sensor_name)
    gate_air = (airborne_frac >= float(min_airborne_frac)).float()

    w = _root_ang_vel(env, asset_cfg=asset_cfg)
    pitch_rate = w[:, 1]  # body-y if ang_vel_b, otherwise world-y; consistent enough for shaping
    pr = pitch_rate * float(BACKFLIP_DIR)

    score = _sigmoid((pr - float(pitch_rate_target)) * float(sharpness))
    return gate * gate_air * score


def midair_pitch_rate_reward_airborne_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    feet_sensor_name: str,
    min_airborne_frac: float = 0.75,
    pitch_rate_target: float = 5.0,
    sharpness: float = 1.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Encourage signed backflip pitch rate while sufficiently airborne."""
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)

    airborne_frac = _airborne_fraction(env, feet_sensor_name)
    gate_air = (airborne_frac >= float(min_airborne_frac)).float()

    w = _root_ang_vel(env, asset_cfg=asset_cfg)
    pitch_rate = w[:, 1]
    pr = pitch_rate * float(BACKFLIP_DIR)

    score = _sigmoid((pr - float(pitch_rate_target)) * float(sharpness))
    return gate * gate_air * score


def track_backflip_pitch(
    env: "ManagerBasedRlEnv",
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Track commanded pitch using projected gravity, with angle wrap."""
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."

    pitch_des = cmd[:, 1]
    g_b = asset.data.projected_gravity_b

    # pitch estimate from gravity (OK away from singularities; you gate this term to airborne + schedule)
    pitch = torch.atan2(g_b[:, 0], -g_b[:, 2])

    e = _wrap_to_pi(pitch_des - pitch)
    return torch.exp(-(e * e) / (std**2))


def track_backflip_pitch_airborne_gated(
    env: "ManagerBasedRlEnv",
    std: float,
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    feet_sensor_name: str,
    min_airborne_frac: float = 0.75,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)

    airborne_frac = _airborne_fraction(env, feet_sensor_name)
    airborne_gate = (airborne_frac >= float(min_airborne_frac)).float()

    # staged enable to avoid fighting early learning
    scale = _stage_scale(env, [
        (0,      0.0),
        (6_000,  0.5),
        (10_000, 1.0),
    ])

    return scale * track_backflip_pitch(env=env, std=std, command_name=command_name, asset_cfg=asset_cfg) * gate * airborne_gate


def track_backflip_height(
    env: "ManagerBasedRlEnv",
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."

    h_des = cmd[:, 0]
    h = asset.data.root_link_pos_w[:, 2]
    e = h_des - h
    return torch.exp(-(e * e) / (std**2))


def track_backflip_height_gated(
    env: "ManagerBasedRlEnv",
    std: float,
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    one_sided: bool = True,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Track commanded height, optionally one-sided (only punish being below target)."""
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)

    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None, f"Command '{command_name}' not found."

    h_des = cmd[:, 0]
    h = asset.data.root_link_pos_w[:, 2]
    if one_sided:
        e = torch.clamp(h_des - h, min=0.0)
    else:
        e = h_des - h

    return torch.exp(-(e * e) / (std**2)) * gate


def midair_pitch_inversion_airborne_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    feet_sensor_name: str,
    min_airborne_frac: float = 0.80,
    min_base_height: float | None = 0.20,
    std_gz: float = 0.25,     # NEW: inversion tightness on g_b.z (want +1)
    std_gy: float = 0.35,     # NEW: roll-suppression via g_b.y ~ 0
    std_gx: float = 0.50,     # optional: discourage “sideways” inversion (g_b.x ~ 0 at exact inversion)
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward being inverted in midair (stable metric).

    Uses projected_gravity_b directly:
    - Upright: g_b ≈ [0, 0, -1]
    - Inverted: g_b ≈ [0, 0, +1]

    This avoids the roll/pitch ambiguity of extracting Euler-ish angles from gravity near inversion.
    """
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)

    airborne = _airborne_fraction(env, feet_sensor_name)
    gate_air = (airborne >= float(min_airborne_frac)).float()

    asset: Entity = env.scene[asset_cfg.name]
    g_b = asset.data.projected_gravity_b

    # Inversion score: want g_b.z -> +1
    ez = (g_b[:, 2] - 1.0)
    # Roll suppression: want g_b.y -> 0
    ey = g_b[:, 1]
    # Optional: keep g_b.x near 0 at inversion (prevents weird diagonal flips)
    ex = g_b[:, 0]

    r = torch.exp(
        -(ez * ez) / (std_gz**2)
        -(ey * ey) / (std_gy**2)
        -(ex * ex) / (std_gx**2)
    )

    if min_base_height is not None:
        z = asset.data.root_link_pos_w[:, 2]
        r = r * (z >= float(min_base_height)).float()

    return r * gate * gate_air


def landing_feet_contact_reward_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    feet_sensor_name: str,
) -> torch.Tensor:
    """Reward having feet in contact during landing phase (normalized 0..1)."""
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)
    n_in_contact = _num_feet_in_contact(env, feet_sensor_name)
    r = torch.clamp(n_in_contact / 4.0, 0.0, 1.0)
    return r * gate


# ---------------------------
# Stabilization / penalties
# ---------------------------

def flat_orientation(
    env: "ManagerBasedRlEnv",
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward being upright/flat (useful for non-flip phases)."""
    asset: Entity = env.scene[asset_cfg.name]
    g_b = asset.data.projected_gravity_b
    xy_sq = torch.sum(g_b[:, :2] ** 2, dim=1)
    return torch.exp(-xy_sq / (std**2))


def flat_orientation_gated(
    env: "ManagerBasedRlEnv",
    std: float,
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)
    return flat_orientation(env=env, std=std, asset_cfg=asset_cfg) * gate


def default_joint_position(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """PENALTY: L1 distance from default joint pose (positive = worse)."""
    asset: Entity = env.scene[asset_cfg.name]
    jids = asset_cfg.joint_ids
    q = asset.data.joint_pos[:, jids]
    q0 = asset.data.default_joint_pos[:, jids]
    return torch.sum(torch.abs(q - q0), dim=1)


def default_joint_position_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)
    return default_joint_position(env=env, asset_cfg=asset_cfg) * gate


def action_rate_l2(env: "ManagerBasedRlEnv") -> torch.Tensor:
    """PENALTY: action rate (positive = worse)."""
    a = env.action_manager.action
    a_prev = getattr(env.action_manager, "prev_action", None)
    if a_prev is None:
        return torch.sum(torch.square(a), dim=1)
    return torch.sum(torch.square(a - a_prev), dim=1)


def nonfoot_contact_penalty_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    sensor_name: str = "nonfoot_contact",
) -> torch.Tensor:
    """PENALTY: 1 if any non-foot geom is in contact, else 0."""
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)

    sensor: ContactSensor = env.scene[sensor_name]
    f = sensor.data.found
    assert f is not None

    fr = f.reshape(f.shape[0], -1)
    contact_any = (fr > 0).any(dim=1).float()
    return gate * contact_any


def midair_twist_penalty_airborne_gated(
    env: "ManagerBasedRlEnv",
    command_name: str,
    phi_ranges: list[tuple[float, float]],
    feet_sensor_name: str,
    min_airborne_frac: float = 0.75,
    roll_rate_scale: float = 6.0,
    yaw_rate_scale: float = 6.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """PENALTY: roll/yaw angular rates in midair (positive = worse)."""
    phi = _get_phi(env, command_name)
    gate = _gate_phi_ranges(phi, phi_ranges)

    airborne_frac = _airborne_fraction(env, feet_sensor_name)
    gate_air = (airborne_frac >= float(min_airborne_frac)).float()

    w = _root_ang_vel(env, asset_cfg=asset_cfg)
    wx = torch.abs(w[:, 0])
    wz = torch.abs(w[:, 2])

    pen = (wx / float(roll_rate_scale))**2 + (wz / float(yaw_rate_scale))**2
    return gate * gate_air * pen
