"""
render.py
=========
Standalone checkpoint renderer. Completely independent of train_mjlab.py.

Usage:
    # Render a specific checkpoint
    python render.py --link_length 0.112 --checkpoint runs_mjlab/artifacts/L0.112_6514/model_last.pt

    # Render all Hall-of-Fame artifacts automatically
    python render.py --auto --log_dir runs_mjlab

    # Change output length (default 500 steps = 10 seconds)
    python render.py --link_length 0.112 --checkpoint ... --steps 1000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import mediapy as media
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.xml_builder   import build_xml_from_params
from pipeline.train_and_eval import MjlabVecEnvWrapper, _make_rsl_rl_cfg
from leg_env_mjlab           import make_single_leg_env
from rsl_rl.runners          import OnPolicyRunner


# ─────────────────────────────────────────────────────────────────────────────
# Core render function
# ─────────────────────────────────────────────────────────────────────────────


def _draw_overlay(frame: np.ndarray, vx: float, z_disp: float, step: int) -> np.ndarray:
    """Draw velocity and state info onto a rendered frame."""
    img  = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)

    # Try to load a monospace font; fall back to default
    try:
        font      = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 28)
        font_sm   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 22)
    except Exception:
        font    = ImageFont.load_default()
        font_sm = font

    h, w = frame.shape[:2]

    # Velocity bar background
    bar_x, bar_y, bar_w, bar_h = 30, h - 80, 400, 36
    draw.rectangle([bar_x, bar_y, bar_x + bar_w, bar_y + bar_h],
                   fill=(0, 0, 0, 180))

    # Velocity bar fill (green = forward, red = backward)
    max_v   = 3.0   # m/s reference scale
    ratio   = max(0.0, min(1.0, vx / max_v))
    color   = (50, 220, 80) if vx >= 0 else (220, 60, 60)
    fill_w  = int(bar_w * ratio)
    if fill_w > 0:
        draw.rectangle([bar_x, bar_y, bar_x + fill_w, bar_y + bar_h], fill=color)

    # Text labels
    draw.text((bar_x + 6, bar_y + 4),
              f"vx = {vx:+.3f} m/s", font=font, fill=(255, 255, 255))
    draw.text((bar_x, bar_y - 32),
              f"z_disp = {z_disp:+.3f} m    step = {step}", font=font_sm, fill=(220, 220, 220))

    return np.array(img)



def plot_rollout(log: dict, out_path: str, dt: float) -> None:
    """
    Plot joint positions, joint velocities, forward/vertical velocity,
    and actions over the rollout. Saves a PNG next to the video.
    """
    steps  = np.arange(len(log["vx"])) * dt
    fig, axes = plt.subplots(5, 1, figsize=(14, 17), sharex=True)
    fig.suptitle(f"Rollout diagnostics  ({len(steps)} steps @ {1/dt:.0f} Hz)", fontsize=13)

    # ── Forward & vertical velocity ───────────────────────────────────────
    ax = axes[0]
    ax.plot(steps, log["vx"],  label="vx (forward)",  color="tab:blue")
    ax.plot(steps, log["vz"],  label="vz (vertical)", color="tab:orange", alpha=0.7)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_ylabel("Velocity (m/s)")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)

    # ── Z displacement ────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(steps, log["z_disp"], color="tab:green", label="z_disp")
    ax.axhline(0,     color="gray",   lw=0.5)
    ax.axhline(-0.15, color="red",    lw=1.0, ls="--", label="fall threshold")
    ax.axhline( 0.25, color="orange", lw=1.0, ls="--", label="launch threshold")
    ax.set_ylabel("Z displacement (m)")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)

    # ── Joint positions (hip & knee) ──────────────────────────────────────
    ax = axes[2]
    jpos = np.array(log["jpos"])   # (T, 2)
    ax.plot(steps, np.degrees(jpos[:, 0]), label="hip (joint_0)",  color="tab:purple")
    ax.plot(steps, np.degrees(jpos[:, 1]), label="knee (joint_1)", color="tab:red")
    ax.axhline( 120, color="gray", lw=0.5, ls=":")
    ax.axhline(-120, color="gray", lw=0.5, ls=":")
    ax.set_ylabel("Joint angle (°)")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)

    # ── Joint velocities (hip & knee) ─────────────────────────────────────
    ax = axes[3]
    jvel = np.array(log["jvel"])   # (T, 2)
    ax.plot(steps, np.degrees(jvel[:, 0]), label="hip vel (joint_0)",  color="tab:purple")
    ax.plot(steps, np.degrees(jvel[:, 1]), label="knee vel (joint_1)", color="tab:red")
    ax.set_ylabel("Joint velocity (°/s)")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)


    # ── Joint torques ────────────────────────────────────────────────────
    ax = axes[4]
    torque = np.array(log["torque"])   # (T, 2)
    ax.plot(steps, torque[:, 0], label="hip torque (mtr_0)",  color="tab:purple")
    ax.plot(steps, torque[:, 1], label="knee torque (mtr_1)", color="tab:red")
    ax.axhline( 60.0, color="gray", lw=1.0, ls="--", label="+peak (60 N·m)")
    ax.axhline(-60.0, color="gray", lw=1.0, ls="--")
    ax.axhline( 20.0, color="orange", lw=0.8, ls=":", label="+rated (20 N·m)")
    ax.axhline(-20.0, color="orange", lw=0.8, ls=":")
    ax.set_ylabel("Torque (N·m)")
    ax.set_xlabel("Time (s)")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  📊 Rollout plot → {out_path}")

def render_one(
    xml_path  : str,
    ckpt_path : str,
    out_path  : str,
    steps     : int  = 500,
    device    : str  = "cuda:0",
    height    : int  = 720,
    width     : int  = 1280,
    camera    : str  = "track_cam",
) -> None:
    """
    Load a saved policy checkpoint and render a video.
    Uses the model.xml bundled with the checkpoint for exact geometry.
    """
    print(f"  XML      : {xml_path}")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Output   : {out_path}")

    # ── Build env (1 env, cpu-side renderer only needs 1) ────────────────────
    env     = make_single_leg_env(xml_path, num_envs=1, device=device)
    wrapped = MjlabVecEnvWrapper(env)

    # ── Build RSL-RL runner skeleton and load weights ─────────────────────────
    rsl_cfg = _make_rsl_rl_cfg(
        max_iterations    = 1,
        num_steps_per_env = 24,
        log_dir           = "/tmp/mjlab_render",
        run_name          = "render",
        seed              = 0,
    )
    runner = OnPolicyRunner(
        env       = wrapped,
        train_cfg = rsl_cfg,
        log_dir   = "/tmp/mjlab_render",
        device    = device,
    )
    runner.load(ckpt_path)
    policy = runner.get_inference_policy(device=device)
    policy.eval()

    # ── CPU-side MuJoCo renderer (renders from qpos/qvel state) ──────────────
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data  = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height, width)

    # MjlabVecEnvWrapper has no reset() — call inner env and convert
    obs_dict, _ = env.reset()
    obs = wrapped._to_tensordict(obs_dict, device)
    frames = []
    # Data log for rollout plot
    log = {"vx": [], "vz": [], "z_disp": [], "jpos": [], "jvel": [], "torque": []}

    # Build camera: MjvCamera object for track_cam (guaranteed tracking),
    # or pass the string name for any XML-defined camera (e.g. side_cam)
    if camera == "track_cam":
        mjv_cam = mujoco.MjvCamera()
        mjv_cam.type        = mujoco.mjtCamera.mjCAMERA_TRACKING
        mjv_cam.trackbodyid = mj_model.body("root").id
        mjv_cam.distance    = 2.5    # metres away from root body
        mjv_cam.azimuth     = 90.0   # 90° = camera on -y side, robot crosses left→right
        mjv_cam.elevation   = -15.0  # tilt slightly down
    else:
        mjv_cam = camera   # str — update_scene accepts a named camera string

    with torch.no_grad():
        for step in range(steps):
            action = policy(obs)
            obs, _, dones, extras = wrapped.step(action)

            # Sync GPU sim state → CPU renderer
            robot = env.scene.entities["robot"]
            jpos  = np.array(robot.data.joint_pos[0].cpu())
            jvel  = np.array(robot.data.joint_vel[0].cpu())
            mj_data.qpos[:len(jpos)] = jpos
            mj_data.qvel[:len(jvel)] = jvel
            # Set ctrl so actuator_force is populated by mj_forward
            # action shape: (1, 2) → joint_0, joint_1 target positions
            _ctrl = action[0].cpu().numpy()
            mj_data.ctrl[:len(_ctrl)] = _ctrl
            mujoco.mj_forward(mj_model, mj_data)
            renderer.update_scene(mj_data, camera=mjv_cam)
            raw_frame = renderer.render()
            # Read current vx and z_disp from live sim state
            robot  = env.scene.entities["robot"]
            _jpos  = robot.data.joint_pos[0].cpu()
            _jvel  = robot.data.joint_vel[0].cpu()
            _vx    = float(_jvel[0])
            _zdisp = float(_jpos[1])
            log["vx"].append(_vx)
            log["vz"].append(float(_jvel[1]))
            log["z_disp"].append(_zdisp)
            log["jpos"].append([float(_jpos[2]), float(_jpos[3])])
            log["jvel"].append([float(_jvel[2]), float(_jvel[3])])
            # actuator_force = actual output torque after forcerange clamp
            log["torque"].append([float(mj_data.actuator_force[0]),
                                  float(mj_data.actuator_force[1])])
            frames.append(_draw_overlay(raw_frame, _vx, _zdisp, step))

            if dones[0]:
                print(f"  Episode ended at step {step+1}")
                break

    renderer.close()
    env.close()

    fps = 1.0 / (mj_model.opt.timestep * env.cfg.decimation)
    dt  = mj_model.opt.timestep * env.cfg.decimation
    media.write_video(out_path, frames, fps=fps)
    print(f"  ✅ Saved {len(frames)} frames @ {fps:.0f} fps → {out_path}")
    # Save rollout diagnostics plot
    plot_path = out_path.replace(".mp4", "_diagnostics.png")
    plot_rollout(log, plot_path, dt)


# ─────────────────────────────────────────────────────────────────────────────
# Auto mode: scan artifacts and render top N
# ─────────────────────────────────────────────────────────────────────────────

def render_auto(log_dir: str, top_n: int, steps: int, device: str) -> None:
    artifacts_dir = Path(log_dir) / "artifacts"
    if not artifacts_dir.exists():
        print(f"No artifacts directory found at {artifacts_dir}")
        sys.exit(1)

    entries = []
    for p in artifacts_dir.iterdir():
        meta_f   = p / "metadata.json"
        params_f = p / "params.json"
        xml_f    = p / "model.xml"
        ckpt_f   = find_latest_checkpoint(p)
        if ckpt_f is None or not all(f.exists() for f in [meta_f, params_f, xml_f, ckpt_f]):
            continue
        with open(meta_f)   as f: meta   = json.load(f)
        with open(params_f) as f: params = json.load(f)
        entries.append({
            "score"       : meta.get("score", -1e9),
            "tag"         : meta.get("tag",   p.name),
            "link_length" : params.get("link_length"),
            "xml"         : str(xml_f),
            "ckpt"        : str(ckpt_f),
        })

    entries.sort(key=lambda x: x["score"], reverse=True)
    print(f"Found {len(entries)} artifacts. Rendering top {top_n}:\n")

    out_dir = Path(log_dir) / "videos"
    out_dir.mkdir(exist_ok=True)

    for rank, e in enumerate(entries[:top_n], 1):
        print(f"[{rank}/{top_n}] {e['tag']}  score={e['score']:.1f}  L={e['link_length']:.3f}")
        out = str(out_dir / f"rank{rank}_{e['tag']}.mp4")
        render_one(e["xml"], e["ckpt"], out, steps=steps, device=device, camera="track_cam")
        print()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def find_latest_checkpoint(artifact_dir: Path) -> Path | None:
    """Find the checkpoint with the highest iteration number in tb/."""
    tb_dir = artifact_dir / "tb"
    if not tb_dir.exists():
        return None
    ckpts = list(tb_dir.glob("model_*.pt"))
    if not ckpts:
        return None
    # Sort by the number in model_<N>.pt, pick highest
    def _num(p):
        try:
            return int(p.stem.split("_")[1])
        except (IndexError, ValueError):
            return -1
    return max(ckpts, key=_num)

def main():
    p = argparse.ArgumentParser(description="Render a trained single-leg policy")
    p.add_argument("--link_length", type=float, default=None,
                   help="Link length used during training (for XML generation if no saved XML)")
    p.add_argument("--checkpoint",  type=str,   default=None,
                   help="Path to model_last.pt checkpoint")
    p.add_argument("--xml",         type=str,   default=None,
                   help="Path to model.xml (auto-detected if checkpoint is inside an artifact dir)")
    p.add_argument("--out",         type=str,   default=None,
                   help="Output video path (default: render_L<L>.mp4)")
    p.add_argument("--camera",      type=str,   default="track_cam",
                   help="Camera name: track_cam (follows robot) or side_cam (static). default: track_cam")
    p.add_argument("--steps",       type=int,   default=500,
                   help="Max steps to render (default 500 = 10s)")
    p.add_argument("--device",      type=str,   default="cuda:0")
    p.add_argument("--auto",        action="store_true",
                   help="Scan artifacts dir and render top-N automatically")
    p.add_argument("--top_n",       type=int,   default=3,
                   help="How many to render in --auto mode (default 3)")
    p.add_argument("--log_dir",     type=str,   default="runs_mjlab",
                   help="Root log directory for --auto mode")
    args = p.parse_args()

    if args.auto:
        render_auto(args.log_dir, args.top_n, args.steps, args.device)
        return

    # ── Single checkpoint mode ────────────────────────────────────────────
    if args.checkpoint is None:
        print("ERROR: --checkpoint is required (or use --auto)")
        sys.exit(1)

    # If user passed artifact dir instead of a .pt file, find latest checkpoint inside
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.is_dir():
        found = find_latest_checkpoint(ckpt_path)
        if found is None:
            print(f"ERROR: no model_*.pt found in {ckpt_path / 'tb'}")
            sys.exit(1)
        print(f"  Auto-selected checkpoint: {found.name}")
        ckpt_path = found
    xml_path  = args.xml

    if xml_path is None:
        if args.link_length is not None:
            # Explicit link_length → always regenerate XML (ensures latest cameras are included)
            import tempfile
            tmp = tempfile.mktemp(suffix=".xml")
            build_xml_from_params({"link_length": round(args.link_length, 3)}, tmp)
            xml_path = tmp
            print(f"  Generated fresh XML for L={args.link_length:.3f} (includes track_cam)")
        else:
            # Fall back to saved model.xml in artifact dir
            candidate = ckpt_path.parent.parent / "model.xml"
            if candidate.exists():
                xml_path = str(candidate)
                print(f"  Auto-detected XML: {xml_path}")
                print(f"  ⚠️  Old XML may lack track_cam — pass --link_length to regenerate")
            else:
                print("ERROR: provide --xml or --link_length (or place checkpoint inside artifact dir)")
                sys.exit(1)

    # Derive L for filename: prefer explicit arg, then params.json, then 0
    L = args.link_length
    if L is None:
        params_f = ckpt_path.parent.parent / "params.json"
        if params_f.exists():
            import json as _json
            L = _json.load(open(params_f)).get("link_length", 0.0)
        else:
            L = 0.0
    out = args.out or f"render_L{L:.3f}.mp4"
    render_one(xml_path, str(ckpt_path), out, steps=args.steps, device=args.device, camera=args.camera)


if __name__ == "__main__":
    main()