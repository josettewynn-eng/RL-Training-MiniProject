"""Backflip command generator for Go2.

Command vector: [h_des, pitch_des, phi]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm
from mjlab.managers.manager_term_config import CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class BackflipCommand(CommandTerm):
  """Command term that generates coarse references for a single backflip."""

  cfg: "BackflipCommandCfg"

  def __init__(self, cfg: "BackflipCommandCfg", env: "ManagerBasedRlEnv"):
    super().__init__(cfg, env)

    self._phi = torch.zeros((self.num_envs, 1), device=self.device)
    self._h_des = torch.full((self.num_envs, 1), float(cfg.h0), device=self.device)
    self._pitch_des = torch.zeros((self.num_envs, 1), device=self.device)
    self._t = torch.zeros((self.num_envs, 1), device=self.device)

    # metrics dict exists in base class
    self.metrics["phi"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return torch.cat([self._h_des, self._pitch_des, self._phi], dim=-1)

  # ---- required by CommandTerm ----

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self._t[env_ids] = 0.0
    self._update_profile(env_ids)

  def _update_command(self) -> None:
    self._t += float(self._env.step_dt)
    env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
    self._update_profile(env_ids)

  def _update_metrics(self) -> None:
    # optional, but MUST exist to avoid NotImplementedError
    self.metrics["phi"] = self._phi.squeeze(-1)

  # ---- internal ----

  def _update_profile(self, env_ids: torch.Tensor) -> None:
    T = float(self.cfg.maneuver_time_s)
    t = self._t[env_ids]

    phi = torch.clamp(t / T, 0.0, 1.0)
    self._phi[env_ids] = phi

    h0 = float(self.cfg.h0)
    dh_c = float(self.cfg.crouch_delta_h)
    dh_e = float(self.cfg.extend_delta_h)

    # crouch: 0.05..0.20
    crouch = torch.where((phi >= 0.05) & (phi <= 0.20), h0 - dh_c, h0)

    # extend: 0.20..0.35 (a clear “pop”)
    extend = torch.where((phi > 0.20) & (phi <= 0.35), h0 + dh_e, crouch)

    # recover to standing after 0.85
    h_des = torch.where(phi >= 0.85, h0, extend)
    self._h_des[env_ids] = h_des

    # pitch: ramp up 0.50..0.65, ramp down 0.65..0.85  (delayed vs before)
    amp = float(self.cfg.pitch_amp)
    up = torch.clamp((phi - 0.50) / (0.65 - 0.50), 0.0, 1.0)
    down = torch.clamp((0.85 - phi) / (0.85 - 0.65), 0.0, 1.0)

    pitch = torch.where(phi < 0.65, amp * up, amp * down)
    pitch = torch.where(phi < 0.50, 0.0, pitch)
    pitch = torch.where(phi > 0.85, 0.0, pitch)
    self._pitch_des[env_ids] = pitch


@dataclass(kw_only=True)
class BackflipCommandCfg(CommandTermCfg):
  class_type: type[CommandTerm] = BackflipCommand

  maneuver_time_s: float = 2.0
  h0: float = 0.28
  crouch_delta_h: float = 0.08
  extend_delta_h: float = 0.10   # <-- add here (start 0.08–0.12)
  pitch_amp: float = math.pi
