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

import contextlib
import io
import json
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from tensordict import TensorDict

from rsl_rl.runners import OnPolicyRunner

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.xml_builder import build_xml_from_params
from leg_env_mjlab import make_single_leg_env, SingleLegEnv


# ─────────────────────────────────────────────────────────────────────────────
# 0.  Stdout suppression  (silences RSL-RL iteration tables during GA)
# ─────────────────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _silence_stdout():
    """Redirect stdout to /dev/null for the duration of the block."""
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, "w")
    try:
        yield
    finally:
        sys.stdout.close()
        sys.stdout = old_stdout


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

    def __init__(self, env: SingleLegEnv):
        self._env = env
        self.cfg  = {}   # RSL-RL Logger accesses env.cfg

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
        """
        obs_dict, reward, terminated, truncated, _ = self._env.step(actions)
        done          = terminated | truncated
        self._obs_td  = self._to_tensordict(obs_dict, self.device)
        extras        = {"time_outs": truncated}
        return self._obs_td, reward, done, extras

    def reset(self):
        obs_dict, extras = self._env.reset()
        self._obs_td = self._to_tensordict(obs_dict, self.device)
        return self._obs_td, extras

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
    max_iterations   : int,
    num_steps_per_env: int,
    log_dir          : str,
    run_name         : str,
    seed             : int,
) -> dict:
    return {
        "seed"             : seed,
        "num_steps_per_env": num_steps_per_env,
        "obs_groups": {
            "actor"  : ["policy"],
            "critic" : ["policy"],
        },
        "actor": {
            "class_name"    : "MLPModel",
            "hidden_dims"   : [256, 128, 64],
            "activation"    : "elu",
            "stochastic"    : True,
            "init_noise_std": 1.0,
            "noise_std_type": "scalar",
        },
        "critic": {
            "class_name" : "MLPModel",
            "hidden_dims": [256, 128, 64],
            "activation" : "elu",
        },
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
        "save_interval": max(1, max_iterations // 5),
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
) -> float:
    policy = runner.get_inference_policy(device=device)
    policy.eval()

    all_scores = []
    for _ in range(eval_episodes):
        obs_td, _ = wrapped_env.reset()
        ep_reward = torch.zeros(wrapped_env.num_envs, device=device)
        active    = torch.ones(wrapped_env.num_envs, dtype=torch.bool, device=device)

        for _ in range(episode_length):
            actions = policy(obs_td)
            obs_td, reward, done, _ = wrapped_env.step(actions)
            ep_reward += reward * active.float()
            active    &= ~done

        all_scores.append(ep_reward.mean().item())

    return float(np.mean(all_scores))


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
    silent          : bool            = False,   # ← suppress RSL-RL iteration output
) -> float:
    t0 = time.time()

    if seed is None:
        seed = random.randint(0, 10_000_000)
    torch.manual_seed(seed)

    num_steps_per_env = 24
    steps_per_iter    = num_envs * num_steps_per_env
    max_iterations    = max(100, total_timesteps // steps_per_iter)

    # Enforce 3 d.p. precision at the single canonical entry point
    L      = round(float(params["link_length"]), 3)
    params = {"link_length": L}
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
            wrapped = MjlabVecEnvWrapper(env)

            # C) Build RSL-RL runner
            tb_log_dir = str(artifact_dir / "tb")
            rsl_cfg    = _make_rsl_rl_cfg(
                max_iterations    = max_iterations,
                num_steps_per_env = num_steps_per_env,
                log_dir           = tb_log_dir,
                run_name          = run_tag,
                seed              = seed,
            )
            runner = OnPolicyRunner(
                env       = wrapped,
                train_cfg = rsl_cfg,
                log_dir   = tb_log_dir,
                device    = device,
            )

            # D) Train  (optionally silenced)
            _learn_ctx = _silence_stdout() if silent else contextlib.nullcontext()
            with _learn_ctx:
                runner.learn(
                    num_learning_iterations = max_iterations,
                    init_at_random_ep_len   = True,
                )

            # E) Evaluate
            score = _evaluate_policy(
                runner         = runner,
                wrapped_env    = wrapped,
                eval_episodes  = eval_episodes,
                episode_length = episode_length,
                device         = device,
            )

            # F) Save artifacts
            if save_artifacts:
                shutil.copy(temp_xml, artifact_dir / "model.xml")
                with open(artifact_dir / "params.json", "w") as f:
                    json.dump(params, f, indent=2)
                runner.save(str(artifact_dir / "policy.pt"))
                with open(artifact_dir / "metadata.json", "w") as f:
                    json.dump({"score": float(score), "tag": run_tag}, f)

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