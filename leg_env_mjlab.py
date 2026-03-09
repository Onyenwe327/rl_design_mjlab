"""
leg_env_mjlab.py
================
mjlab single-leg locomotion environment.

State layout — all accessed via joint_pos / joint_vel (confirmed from debug):

  joint_pos (N, 4):
    [0] root_slide_x   — forward displacement (m)
    [1] root_slide_z   — vertical displacement FROM spawn (0=standing, neg=fallen)
    [2] joint_0        — hip hinge angle (rad)
    [3] joint_1        — knee hinge angle (rad)

  joint_vel (N, 4):
    [0] root_vel_x     — forward velocity  ← main reward signal
    [1] root_vel_z     — vertical velocity
    [2] joint_vel_0    — hip angular velocity
    [3] joint_vel_1    — knee angular velocity

  root_link_pos_w / root_link_lin_vel_w are ALWAYS ZERO for slide-jointed
  bodies (they track the body XML origin, not the world-frame position).

Observation vector (9-dim):
  [z_disp, vx, vz, joint_0, joint_1, jvel_0, jvel_1, last_act_0, last_act_1]

Rewards:
  +1.0 × forward_x_velocity
  +1.0 × not_fallen  (z_disp > -FALL_THRESHOLD)
  −0.01 × ||Δaction||²

Terminations:
  timeout | z_disp < -FALL_THRESHOLD | falling fast (z_disp low & vz negative)
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Dict, Tuple

import mujoco
import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg, MujocoCfg
from mjlab.actuator.xml_actuator import XmlPositionActuatorCfg


# ─────────────────────────────────────────────────────────────────────────────
# Entity / XML helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_spec(xml_path: str) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(xml_path)


def make_entity_cfg(xml_path: str) -> EntityCfg:
    return EntityCfg(
        spec_fn=functools.partial(_load_spec, xml_path),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlPositionActuatorCfg(
                    target_names_expr=("joint_0", "joint_1"),
                ),
            )
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SingleLegEnvCfg(ManagerBasedRlEnvCfg):
    scene            : SceneCfg      = field(default_factory=lambda: SceneCfg(num_envs=1))
    sim              : SimulationCfg = field(default_factory=lambda: SimulationCfg(
                                             mujoco=MujocoCfg(timestep=0.002)))
    decimation       : int           = 10       # control at 50 Hz
    episode_length_s : float         = 20.0


# ─────────────────────────────────────────────────────────────────────────────
# Environment
# ─────────────────────────────────────────────────────────────────────────────

class SingleLegEnv(ManagerBasedRlEnv):
    """
    Single-leg locomotion env.

    Height is tracked via joint_pos[:, 1] (z-slide displacement from spawn).
    The robot spawns at z_disp=0 (standing). When it falls, z_disp goes negative.
    We terminate when z_disp < -FALL_THRESHOLD.
    """

    # How far the z-slide can drop below spawn before termination.
    # With correct spawn height, joint_pos[:,1] ~ 0 at rest (foot on ground).
    # A drop of L/2 means the hip has collapsed significantly.
    FALL_THRESHOLD      : float = 0.15   # 15 cm drop from resting = fallen
    FORWARD_REWARD_W    : float = 1.0
    ALIVE_REWARD_W      : float = 1.0
    ACTION_RATE_PENALTY : float = -0.01

    def __init__(self, cfg: SingleLegEnvCfg, device: str = "cuda:0"):
        super().__init__(cfg=cfg, device=device)
        num_actions = self.action_space.shape[-1]
        self._prev_action = torch.zeros(self.num_envs, num_actions, device=self.device)

    # ── data accessors ────────────────────────────────────────────────────────

    def _robot_state(self):
        """
        Returns (z_disp, vx, vz, jpos, jvel) all shape (N,) or (N,2).

        z_disp = joint_pos[:, 1]  — vertical displacement from spawn
        vx     = joint_vel[:, 0]  — forward x-velocity
        vz     = joint_vel[:, 1]  — vertical velocity
        jpos   = joint_pos[:, 2:4] — hip/knee angles
        jvel   = joint_vel[:, 2:4] — hip/knee angular velocities
        """
        d     = self.scene.entities["robot"].data
        jpos  = d.joint_pos    # (N, 4)
        jvel  = d.joint_vel    # (N, 4)
        z_disp = jpos[:, 1]           # vertical displacement from spawn
        vx     = jvel[:, 0]           # forward velocity
        vz     = jvel[:, 1]           # vertical velocity
        return z_disp, vx, vz, jpos[:, 2:4], jvel[:, 2:4]

    # ── MDP helpers ───────────────────────────────────────────────────────────

    def _compute_obs(self) -> torch.Tensor:
        z_disp, vx, vz, jpos, jvel = self._robot_state()
        return torch.cat([
            z_disp.unsqueeze(1),  # (N,1)  vertical disp from spawn
            vx.unsqueeze(1),      # (N,1)  forward velocity
            vz.unsqueeze(1),      # (N,1)  vertical velocity
            jpos,                 # (N,2)  hip/knee angles
            jvel,                 # (N,2)  hip/knee velocities
            self._prev_action,    # (N,2)  last action
        ], dim=-1)                # → (N,9)

    def _compute_rewards(self, cur_action: torch.Tensor) -> torch.Tensor:
        z_disp, vx, _, _, _ = self._robot_state()
        r_fwd   = self.FORWARD_REWARD_W  * vx
        r_alive = self.ALIVE_REWARD_W    * (z_disp > -self.FALL_THRESHOLD).float()
        r_act   = self.ACTION_RATE_PENALTY * torch.sum(
                     (cur_action - self._prev_action) ** 2, dim=-1)
        return r_fwd + r_alive + r_act

    def _compute_dones(self) -> Tuple[torch.Tensor, torch.Tensor]:
        z_disp, _, vz, _, _ = self._robot_state()
        # Fell down
        fallen     = z_disp < -self.FALL_THRESHOLD
        collapsing = (z_disp < -self.FALL_THRESHOLD * 0.5) & (vz < -0.3)
        # Launched upward (exploit: bouncing to get infinite alive reward)
        launched   = z_disp > 0.25   # 25 cm above spawn = uncontrolled jump
        terminated = fallen | collapsing | launched
        truncated  = self.episode_length_buf >= self.max_episode_length
        return terminated, truncated

    # ── Gym API ───────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        obs_dict, extras = super().reset(seed=seed, options=options)
        self._prev_action = torch.zeros_like(self._prev_action)
        return {"policy": self._compute_obs()}, extras

    def step(self, action: torch.Tensor):
        # 1. Advance physics (base handles decimation + action application)
        super().step(action)

        # 2. MDP
        reward                = self._compute_rewards(action)
        terminated, truncated = self._compute_dones()

        # 3. Update prev_action
        self._prev_action = action.clone()

        # 4. Auto-reset done envs
        done_ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            self._reset_idx(done_ids)

        return {"policy": self._compute_obs()}, reward, terminated, truncated, {}

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        super()._reset_idx(env_ids)
        self._prev_action = self._prev_action.clone()
        self._prev_action[env_ids] = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def make_single_leg_env(
    xml_path    : str,
    num_envs    : int   = 4096,
    device      : str   = "cuda:0",
    link_length : float = 0.25,
) -> SingleLegEnv:
    cfg = SingleLegEnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.scene.entities = {"robot": make_entity_cfg(xml_path)}
    cfg.actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name        = "robot",
            actuator_names     = ("joint_0", "joint_1"),
            scale              = 1.0,
            use_default_offset = False,
        )
    }
    return SingleLegEnv(cfg=cfg, device=device)