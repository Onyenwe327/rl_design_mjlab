"""
train_mjlab.py
==============
Standalone script to train and evaluate a single link-length configuration.
Useful for testing the pipeline before launching the full GA.

Usage:
    python train_mjlab.py                        # default L=0.25
    python train_mjlab.py --link_length 0.30
    python train_mjlab.py --link_length 0.20 --num_envs 2048 --timesteps 3000000
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import tempfile
from pathlib import Path

import torch
import mujoco
import mediapy as media
import numpy as np

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.xml_builder  import build_xml_from_params
from pipeline.train_and_eval import train_and_eval, MjlabVecEnvWrapper, _make_rsl_rl_cfg
from leg_env_mjlab import make_single_leg_env
from rsl_rl.runners import OnPolicyRunner


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train single-leg (mjlab) with RSL-RL PPO")
    p.add_argument("--link_length", type=float, default=0.25, help="Thigh/calf length (m)")
    p.add_argument("--num_envs",    type=int,   default=2048, help="Parallel envs")
    p.add_argument("--timesteps",   type=int,   default=5_000_000, help="Total env steps")
    p.add_argument("--device",      type=str,   default="cuda:0",  help="Torch device")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--eval_episodes", type=int, default=10,
                   help="Rollouts for eval (total samples = eval_episodes x num_envs)")
    p.add_argument("--no_render",   action="store_true",
                   help="Skip auto-render after training")
    p.add_argument("--eval_only",   action="store_true", help="Skip training, only render")
    p.add_argument("--checkpoint",  type=str,   default=None, help="Path to .pt checkpoint")
    return p


def train_single(args):
    """Run training via the shared train_and_eval pipeline."""
    params = {"link_length": round(args.link_length, 3)}

    print(f"🚀  Training  L={args.link_length:.3f}m  |  {args.num_envs} envs  |  {args.timesteps:,} steps")
    t0    = time.time()
    score = train_and_eval(
        params,
        total_timesteps = args.timesteps,
        num_envs        = args.num_envs,
        eval_episodes   = args.eval_episodes,
        device          = args.device,
        seed            = args.seed,
        log_dir         = "runs_mjlab",
        save_artifacts  = True,
    )
    dt = time.time() - t0
    print(f"\n✅  Done!  Score = {score:.2f}  |  Time = {dt/60:.1f} min")
    return score


def auto_render_after_training(args, L: float):
    """Find the latest artifact for this L and render it."""
    import glob
    from render import render_one, find_latest_checkpoint
    pattern = f"runs_mjlab/artifacts/L{L:.3f}_*"
    candidates = sorted(glob.glob(pattern))
    if not candidates:
        print(f"  [render] No artifact found for L={L:.3f}, skipping.")
        return
    artifact_dir = Path(candidates[-1])   # latest by name sort
    xml_path  = str(artifact_dir / "model.xml")
    ckpt_path = find_latest_checkpoint(artifact_dir)
    out_path  = f"render_L{L:.3f}.mp4"
    print(f"\n🎬  Auto-rendering {artifact_dir}")
    render_one(
        xml_path   = xml_path,
        ckpt_path  = ckpt_path,
        out_path   = out_path,
        steps      = 500,
        device     = args.device,
    )


def render_checkpoint(args):
    """Load a .pt policy checkpoint and render a video."""
    if args.checkpoint is None:
        print("ERROR: --checkpoint is required for --eval_only")
        sys.exit(1)

    params   = {"link_length": args.link_length}
    xml_path = tempfile.mktemp(suffix=".xml")
    build_xml_from_params(params, xml_path)

    print(f"🎬  Rendering checkpoint: {args.checkpoint}")

    env     = make_single_leg_env(xml_path, num_envs=1, device=args.device)
    wrapped = MjlabVecEnvWrapper(env)

    # ── Build runner skeleton, restore weights ────────────────────────────
    rsl_cfg = _make_rsl_rl_cfg(
        max_iterations = 1,
        num_envs       = 1,
        log_dir        = "/tmp/mjlab_render",
        run_name       = "render",
        seed            = 0,
    )
    runner = OnPolicyRunner(env=wrapped, train_cfg=rsl_cfg, log_dir="/tmp/mjlab_render", device=args.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=args.device)
    policy.eval()

    # ── Roll out ──────────────────────────────────────────────────────────
    obs, _ = wrapped.reset()
    frames = []

    mj_model    = mujoco.MjModel.from_xml_path(xml_path)
    mj_data     = mujoco.MjData(mj_model)
    renderer    = mujoco.Renderer(mj_model, 720, 1280)

    with torch.no_grad():
        for step in range(500):
            action = policy(obs)
            obs, _, _, dones, _ = wrapped.step(action)

            # Sync state to CPU renderer
            inner_env = env._env if hasattr(env, "_env") else env
            qpos = np.array(inner_env.scene.entities["robot"].data.qpos[0].cpu())
            qvel = np.array(inner_env.scene.entities["robot"].data.qvel[0].cpu())
            mj_data.qpos[:len(qpos)] = qpos
            mj_data.qvel[:len(qvel)] = qvel
            mujoco.mj_forward(mj_model, mj_data)
            renderer.update_scene(mj_data, camera="side_cam")
            frames.append(renderer.render())

            if dones[0]:
                print(f"  Episode ended at step {step}")
                break

    renderer.close()
    env.close()

    video_path = f"render_L{args.link_length:.3f}.mp4"
    dt         = mj_model.opt.timestep * 10     # decimation = 10
    media.write_video(video_path, frames, fps=1.0 / dt)
    print(f"  Video saved → {video_path}")


def main():
    args = build_arg_parser().parse_args()

    if args.eval_only:
        render_checkpoint(args)
    else:
        train_single(args)
        if not args.no_render:
            auto_render_after_training(args, round(args.link_length, 3))


if __name__ == "__main__":
    main()