"""
pipeline/post_training.py
=========================
Post-training analysis for the mjlab GA run.

Functionality:
  1. Scans runs_mjlab/artifacts/ for all training results.
  2. Selects Top-2 (HoF) and up to 3 random individuals.
  3. Reloads the saved model.xml + policy.pt for each.
  4. Renders evaluation videos using the MuJoCo CPU renderer.
  5. Generates a summary bar chart of scores vs link_length.

Usage:
    python -m pipeline.post_training
    python -m pipeline.post_training --log_dir runs_mjlab
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import mediapy as media
import mujoco
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.train_and_eval import MjlabVecEnvWrapper, _make_rsl_rl_cfg
from leg_env_mjlab import make_single_leg_env

try:
    from rsl_rl.runners import OnPolicyRunner
except ImportError:
    OnPolicyRunner = None  # type: ignore


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Artifact scanning
# ─────────────────────────────────────────────────────────────────────────────

def scan_artifacts(runs_dir: Path) -> list[dict]:
    artifacts = []
    artifacts_dir = runs_dir / "artifacts"
    if not artifacts_dir.exists():
        return artifacts

    for p in artifacts_dir.iterdir():
        meta_file   = p / "metadata.json"
        params_file = p / "params.json"
        policy_file = p / "policy.pt"
        xml_file    = p / "model.xml"

        if not all(f.exists() for f in [meta_file, params_file, policy_file, xml_file]):
            continue

        with open(meta_file)   as f: meta   = json.load(f)
        with open(params_file) as f: params = json.load(f)

        artifacts.append({
            "path"        : p,
            "tag"         : meta.get("tag", p.name),
            "score"       : meta.get("score", -1e9),
            "link_length" : params.get("link_length", float("nan")),
            "params"      : params,
        })

    artifacts.sort(key=lambda x: x["score"], reverse=True)
    return artifacts


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Video rendering
# ─────────────────────────────────────────────────────────────────────────────

def render_video(artifact: dict, out_path: Path, device: str = "cpu") -> None:
    """Render one evaluation video for a given artifact."""
    if OnPolicyRunner is None:
        print("  [skip] rsl_rl not available")
        return

    xml_path  = str(artifact["path"] / "model.xml")
    ckpt_path = str(artifact["path"] / "policy.pt")
    L         = float(artifact["link_length"])

    print(f"  Rendering {artifact['tag']}  (L={L:.3f}, score={artifact['score']:.1f})")

    try:
        env     = make_single_leg_env(xml_path, num_envs=1, device=device, link_length=L)
        wrapped = MjlabVecEnvWrapper(env)

        rsl_cfg = _make_rsl_rl_cfg(1, 1, "/tmp/post_train", "eval", 0)
        runner  = OnPolicyRunner(
            env       = wrapped,
            train_cfg = rsl_cfg,
            log_dir   = "/tmp/post_train",
            device    = device,
        )
        runner.load(ckpt_path)
        policy = runner.get_inference_policy(device=device)
        policy.eval()

        obs, _ = wrapped.reset()
        frames  = []

        mj_model  = mujoco.MjModel.from_xml_path(xml_path)
        mj_data   = mujoco.MjData(mj_model)
        renderer  = mujoco.Renderer(mj_model, 480, 640)

        with torch.no_grad():
            for step in range(500):
                action = policy(obs)
                obs, _, _, dones, _ = wrapped.step(action)

                # Sync state to CPU renderer
                inner_env = env
                robot     = inner_env.scene.entities["robot"]
                qpos      = np.array(robot.data.qpos[0].cpu())
                qvel      = np.array(robot.data.qvel[0].cpu())
                mj_data.qpos[:len(qpos)] = qpos
                mj_data.qvel[:len(qvel)] = qvel
                mujoco.mj_forward(mj_model, mj_data)
                renderer.update_scene(mj_data, camera="side_cam")
                frames.append(renderer.render())

                if dones[0]:
                    break

        renderer.close()
        env.close()

        dt = mj_model.opt.timestep * 10   # decimation
        media.write_video(str(out_path), frames, fps=1.0 / dt)
        print(f"    → saved {out_path}")

    except Exception as e:
        import traceback
        print(f"  [Error] {e}")
        traceback.print_exc()


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Score plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_scores(artifacts: list[dict], out_path: Path) -> None:
    """Bar chart of score vs link_length for all evaluated individuals."""
    if not artifacts:
        return

    link_lengths = [a["link_length"] for a in artifacts]
    scores       = [a["score"]       for a in artifacts]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = ["gold" if i < 2 else "steelblue" for i in range(len(artifacts))]
    bars    = ax.bar([f"{L:.3f}" for L in link_lengths], scores, color=colors)
    ax.set_xlabel("Link Length (m)")
    ax.set_ylabel("Evaluation Score")
    ax.set_title("GA Results: Score vs Link Length\n(gold = Hall of Fame)")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print(f"Score plot → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Main entry
# ─────────────────────────────────────────────────────────────────────────────

def run_post_training(log_dir: str = "runs_mjlab", device: str = "cpu") -> None:
    runs_dir = Path(log_dir)
    out_dir  = runs_dir / "post_training"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Scan
    artifacts = scan_artifacts(runs_dir)
    if not artifacts:
        print(f"No artifacts found in {runs_dir / 'artifacts'}")
        return

    print(f"Found {len(artifacts)} artifacts.  Best score: {artifacts[0]['score']:.2f}")

    # Select HOF + random
    selection = []
    for i, a in enumerate(artifacts[:2]):
        a["label"] = f"HOF#{i+1}"
        selection.append(a)

    remaining = artifacts[2:]
    if remaining:
        rnd = random.sample(remaining, min(3, len(remaining)))
        for i, a in enumerate(rnd):
            a["label"] = f"RND#{i+1}"
            selection.append(a)

    print(f"\nRendering {len(selection)} videos …")

    for item in selection:
        vid_name = f"{item['label']}_{item['tag']}.mp4"
        render_video(item, out_dir / vid_name, device=device)

    # Score plot
    plot_scores(artifacts, out_dir / "ga_scores.png")

    # Summary table
    print("\n── Summary ──────────────────────────────────────")
    print(f"{'Rank':>4}  {'L (m)':>8}  {'Score':>10}  Tag")
    for rank, a in enumerate(artifacts, 1):
        print(f"  {rank:>2}   {a['link_length']:>7.4f}   {a['score']:>9.2f}  {a['tag']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", type=str, default="runs_mjlab")
    parser.add_argument("--device",  type=str, default="cpu",
                        help="cpu recommended for sequential rendering")
    args = parser.parse_args()
    run_post_training(args.log_dir, args.device)