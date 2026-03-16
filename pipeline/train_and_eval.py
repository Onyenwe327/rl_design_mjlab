"""
pipeline/train_and_eval.py  —  mjlab + RSL-RL version
======================================================
RSL-RL VecEnv interface (from rsl_rl/env/vec_env.py):

    get_observations() → TensorDict          (NO tuple)
    step(actions)      → (TensorDict, rewards, dones, extras)   (4 values, NO obs dict)
    env.cfg            : dict | object
    env.num_envs, num_actions, max_episode_length, episode_length_buf, device

Config schema (from rsl_rl/runners/on_policy_runner.py + ppo.py):
    obs_groups  : {"actor": ["policy"], "critic": ["policy"]}
    actor       : {"class_name": "MLPModel", "hidden_dims": [...], ...}
    critic      : {"class_name": "MLPModel", "hidden_dims": [...]}
    algorithm   : {"class_name": "PPO", ...}
    runner      : {"num_steps_per_env": ..., "max_iterations": ..., ...}
    num_steps_per_env (also at top level for rollout storage)
"""

from __future__ import annotations

import json
import random
import shutil
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from tensordict import TensorDict

from rsl_rl.runners import OnPolicyRunner
from torch.utils.tensorboard import SummaryWriter

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.xml_builder import build_xml_from_params
from leg_env_mjlab import make_single_leg_env, SingleLegEnv


# ─────────────────────────────────────────────────────────────────────────────
# 1.  VecEnv wrapper  (SingleLegEnv → RSL-RL VecEnv interface)
# ─────────────────────────────────────────────────────────────────────────────

class MjlabVecEnvWrapper:
    """
    Conforms exactly to rsl_rl.env.VecEnv abstract interface:

        get_observations() → TensorDict
        step(actions)      → (TensorDict, rewards, dones, extras)

    obs_groups config maps algo sets to env group keys:
        {"actor": ["policy"], "critic": ["policy"]}
    which tells RSL-RL that our "policy" group is used for both actor and critic.
    """

    cfg: dict  # required by RSL-RL runner

    def __init__(self, env: SingleLegEnv, tb_writer: "SummaryWriter | None" = None):
        self._env       = env
        self.cfg        = {}   # RSL-RL Logger accesses env.cfg
        self._writer    = tb_writer
        self._global_step = 0
        self._log_interval = 24   # log every N steps (= 1 policy step)

        # Reset once to get obs shape
        obs_dict, _ = env.reset()
        obs_td = self._to_tensordict(obs_dict, env.device)

        self._obs_td  = obs_td
        self.num_envs = env.num_envs
        self.num_actions = env.action_space.shape[-1]
        self.device   = env.device
        self.max_episode_length = getattr(env, "max_episode_length", 1000)

    # ── RSL-RL VecEnv interface ───────────────────────────────────────────────

    def get_observations(self) -> TensorDict:
        """Return current observations as TensorDict (no tuple)."""
        return self._obs_td

    def step(self, actions: torch.Tensor):
        """
        Returns: (TensorDict, rewards, dones, extras)  — 4 values.
        Also writes per-term reward breakdown to TensorBoard if writer is set.
        """
        obs_dict, reward, terminated, truncated, _ = self._env.step(actions)
        done         = terminated | truncated
        self._obs_td = self._to_tensordict(obs_dict, self.device)
        extras       = {"time_outs": truncated}

        # ── Per-term reward logging ───────────────────────────────────────────
        self._global_step += 1
        if self._writer is not None and self._global_step % self._log_interval == 0:
            terms = getattr(self._env, "_last_reward_terms", {})
            for name, val in terms.items():
                self._writer.add_scalar(f"Reward/{name.split('/')[-1]}", val, self._global_step)
            # Also log z_disp and vx as diagnostics
            d = self._env.scene.entities["robot"].data
            self._writer.add_scalar("Diag/z_disp_mean",
                self._env.scene.entities["robot"].data.joint_pos[:, 1].mean().item(),
                self._global_step)
            self._writer.add_scalar("Diag/vx_mean",
                self._env.scene.entities["robot"].data.joint_vel[:, 0].mean().item(),
                self._global_step)

        return self._obs_td, reward, done, extras

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self._env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, val: torch.Tensor):
        self._env.episode_length_buf = val

    def close(self):
        self._env.close()

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _to_tensordict(obs, device) -> TensorDict:
        """Convert obs dict → TensorDict with "policy" key."""
        if isinstance(obs, TensorDict):
            return obs
        if isinstance(obs, dict):
            tensor = obs.get("policy", next(iter(obs.values())))
        else:
            tensor = obs
        return TensorDict({"policy": tensor}, batch_size=[tensor.shape[0]], device=device)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  RSL-RL training configuration
# ─────────────────────────────────────────────────────────────────────────────

def _make_rsl_rl_cfg(
    max_iterations : int,
    num_steps_per_env: int,
    log_dir        : str,
    run_name       : str,
    seed           : int,
) -> dict:
    """
    Config schema from rsl_rl/runners/on_policy_runner.py + rsl_rl/algorithms/ppo.py:

    - obs_groups  : maps algo obs-sets → env TensorDict keys
                    default_sets for PPO are "actor" and "critic"
                    our env returns {"policy": tensor} → map both to ["policy"]
    - actor/critic: separate top-level keys, class_name="MLPModel"
                    init_noise_std goes inside distribution_cfg
    - num_steps_per_env: needed at top level for RolloutStorage construction
    """
    return {
        "seed"            : seed,
        "num_steps_per_env": num_steps_per_env,
        # Map algo obs-sets to env TensorDict group keys
        "obs_groups": {
            "actor"  : ["policy"],
            "critic" : ["policy"],
        },
        # Actor network (MLPModel).
        # Note: distribution_cfg was added in a newer version of rsl_rl than what is installed.
        # The installed version constructs MLPModel without it; stochastic output (Gaussian noise)
        # is added by the installed PPO internally or via a separate parameter.
        "actor": {
            "class_name"    : "MLPModel",
            "hidden_dims"   : [256, 128, 64],
            "activation"    : "elu",
            "stochastic"    : True,
            "init_noise_std": 1.0,
            "noise_std_type": "scalar",
        },
        # Critic network (MLPModel, no distribution)
        "critic": {
            "class_name"  : "MLPModel",
            "hidden_dims" : [256, 128, 64],
            "activation"  : "elu",
        },
        # PPO algorithm
        "algorithm": {
            "class_name"            : "PPO",
            "value_loss_coef"       : 1.0,
            "use_clipped_value_loss": True,
            "clip_param"            : 0.2,
            "entropy_coef"          : 0.01,
            "num_learning_epochs"   : 5,
            "num_mini_batches"      : 4,
            "learning_rate"         : 3e-4,
            "schedule"              : "adaptive",
            "gamma"                 : 0.99,
            "lam"                   : 0.95,
            "desired_kl"            : 0.01,
            "max_grad_norm"         : 1.0,
        },
        "save_interval"   : max(1, max_iterations // 5),
        # Runner
        "runner": {
            "max_iterations" : max_iterations,
            "experiment_name": "single_leg",
            "run_name"       : run_name,
            "log_dir"        : log_dir,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Evaluation helper
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _evaluate_policy(
    runner        : OnPolicyRunner,
    wrapped_env   : MjlabVecEnvWrapper,
    eval_episodes : int,
    episode_length: int,
    device        : str,
) -> dict:
    """
    Evaluate across eval_episodes rollouts x num_envs parallel environments.
    Total samples = eval_episodes x num_envs (e.g. 10 x 2048 = 20480).
    Returns full statistics dict for significance reporting.
    """
    policy = runner.get_inference_policy(device=device)
    policy.eval()

    all_ep_rewards = []
    for _ in range(eval_episodes):
        obs_dict, _ = wrapped_env._env.reset()
        obs_td      = wrapped_env._to_tensordict(obs_dict, device)
        ep_reward   = torch.zeros(wrapped_env.num_envs, device=device)
        active      = torch.ones(wrapped_env.num_envs, dtype=torch.bool, device=device)

        for _ in range(episode_length):
            actions = policy(obs_td)
            obs_td, reward, done, _ = wrapped_env.step(actions)
            ep_reward += reward * active.float()
            active    &= ~done

        all_ep_rewards.append(ep_reward.cpu())

    scores = torch.cat(all_ep_rewards)   # (eval_episodes * num_envs,)
    return {
        "mean"      : float(scores.mean()),
        "std"       : float(scores.std()),
        "min"       : float(scores.min()),
        "max"       : float(scores.max()),
        "median"    : float(scores.median()),
        "n_samples" : int(scores.numel()),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Public API
# ─────────────────────────────────────────────────────────────────────────────

def train_and_eval(
    params          : Dict[str, Any],
    *,
    total_timesteps : int             = 5_000_000,
    eval_episodes   : int             = 3,
    episode_length  : int             = 1000,
    seed            : Optional[int]   = None,
    log_dir         : str             = "runs_mjlab",
    log_file        : str             = "ga_eval_mjlab.log",
    num_envs        : int             = 2048,
    device          : str             = "cuda:0",
    save_artifacts  : bool            = True,
) -> float:
    t0 = time.time()

    if seed is None:
        seed = random.randint(0, 10_000_000)
    torch.manual_seed(seed)

    num_steps_per_env = 24
    steps_per_iter    = num_envs * num_steps_per_env
    max_iterations    = max(100, total_timesteps // steps_per_iter)

    # Enforce 3 d.p. precision at the single canonical entry point
    L        = round(float(params["link_length"]), 3)
    params   = {"link_length": L}   # normalise the dict that gets saved
    rand_id  = random.randint(1000, 9999)
    run_tag  = f"L{L:.3f}_{rand_id}"

    run_root     = Path(log_dir)
    run_root.mkdir(parents=True, exist_ok=True)
    artifact_dir = run_root / "artifacts" / run_tag
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_path     = run_root / log_file

    status      = "ok"
    fail_reason = ""
    score       = -1e9

    with tempfile.TemporaryDirectory() as td:
        temp_xml = str(Path(td) / "model.xml")

        try:
            # A) Build XML
            build_xml_from_params(params, temp_xml)

            # B) Create env + wrap
            env     = make_single_leg_env(
                xml_path    = temp_xml,
                num_envs    = num_envs,
                device      = device,
                link_length = L,
            )
            # C) Build RSL-RL runner
            tb_log_dir = str(artifact_dir / "tb")
            rsl_cfg    = _make_rsl_rl_cfg(
                max_iterations    = max_iterations,
                num_steps_per_env = num_steps_per_env,
                log_dir           = tb_log_dir,
                run_name          = run_tag,
                seed              = seed,
            )
            # Share the same SummaryWriter as RSL-RL so all metrics go to one file
            tb_writer = SummaryWriter(log_dir=tb_log_dir)
            wrapped   = MjlabVecEnvWrapper(env, tb_writer=tb_writer)

            runner = OnPolicyRunner(
                env       = wrapped,
                train_cfg = rsl_cfg,
                log_dir   = tb_log_dir,
                device    = device,
            )

            # D) Train
            runner.learn(
                num_learning_iterations = max_iterations,
                init_at_random_ep_len   = True,
            )

            # E) Evaluate
            eval_stats = _evaluate_policy(
                runner         = runner,
                wrapped_env    = wrapped,
                eval_episodes  = eval_episodes,
                episode_length = episode_length,
                device         = device,
            )
            score = eval_stats["mean"]
            n     = eval_stats["n_samples"]
            print(f"  [eval] n={n}  mean={score:.1f}  "
                  f"std={eval_stats['std']:.1f}  "
                  f"median={eval_stats['median']:.1f}  "
                  f"[{eval_stats['min']:.1f}, {eval_stats['max']:.1f}]")

            # F) Save artifacts
            if save_artifacts:
                shutil.copy(temp_xml, artifact_dir / "model.xml")
                with open(artifact_dir / "params.json", "w") as f:
                    json.dump(params, f, indent=2)
                runner.save(str(artifact_dir / "policy.pt"))
                with open(artifact_dir / "metadata.json", "w") as f:
                    json.dump({
                    "score"     : float(score),
                    "tag"       : run_tag,
                    "eval_stats": eval_stats,
                }, f, indent=2)

            tb_writer.close()
            env.close()

        except Exception as exc:
            status      = "fail"
            fail_reason = f"{type(exc).__name__}: {exc}"
            print(f"[train_and_eval] FAILED: {traceback.format_exc()}")
            score = -1e9

    elapsed  = time.time() - t0
    log_line = {
        "time"          : time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_tag"       : run_tag,
        "artifact_path" : str(artifact_dir) if status == "ok" else None,
        "score"         : float(score),
        "elapsed_sec"   : round(elapsed, 2),
        "status"        : status,
        "fail_reason"   : fail_reason,
        "params"        : params,
    }
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_line) + "\n")
    except Exception as e:
        print(f"Warning: could not write log: {e}")

    return float(score)