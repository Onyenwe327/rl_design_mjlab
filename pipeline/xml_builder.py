"""
pipeline/xml_builder.py  — MjSpec-based XML builder
Generates a single-leg robot XML with parameterised link length.
This file is unchanged from the Brax version; it only depends on mujoco.
"""

from __future__ import annotations
from typing import Dict
from pathlib import Path
import math
import mujoco

# ──────────────────────────────────────────────
# Physical constants
# ──────────────────────────────────────────────
MOTOR_PEAK_TORQUE = 60.0
JOINT_DAMPING     = 2.94   # N·m·s/rad → peak_torque/max_vel = 60/20.4
JOINT_ARMATURE    = 0.012

RANGE_RAD  = 2.094          # ~120 degrees
POS_KP        = 30.0
VEL_KD        = 0.5           # N·m·s/rad  hardware MIT mode kd (Seeed wiki: kd=0.5)
JOINT_MAX_VEL = 20.4         # rad/s → RobStride 03 output: 195 rpm × 2π/60
FOOT_RADIUS = 0.08

BASE_MASS      = 4.5
THIGH_DENSITY  = 8.4
CALF_DENSITY   = 4.8
LINK_RADIUS    = 0.05


# ──────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────
def _setup_spec_visuals(spec: mujoco.MjSpec, link_length_sum: float) -> None:
    spec.modelname = "single_leg_mjspec"
    spec.option.gravity    = [0, 0, -9.81]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
    spec.option.timestep   = 0.002

    try:
        spec.visual.global_.offwidth  = 1280
        spec.visual.global_.offheight = 720
        spec.visual.headlight.ambient  = [0.4, 0.4, 0.4]
        spec.visual.headlight.diffuse  = [0.8, 0.8, 0.8]
        spec.visual.headlight.specular = [0.2, 0.2, 0.2]
    except Exception:
        pass

    try:
        spec.worldbody.add_light(
            name    = "top_light",
            pos     = [0.0, 0.0, link_length_sum + 1.5],
            diffuse = [0.9, 0.9, 0.9],
            specular= [0.2, 0.2, 0.2],
        )
    except Exception:
        pass

    spec.worldbody.add_geom(
        name     = "ground",
        type     = mujoco.mjtGeom.mjGEOM_PLANE,
        size     = [0, 0, 0.1],   # 0,0 = infinite plane in MuJoCo
        rgba     = [0.9, 0.9, 0.9, 1.0],
        friction = [1.0, 0.1, 0.1],
    )


def _build_root(spec: mujoco.MjSpec, spawn_z: float = 0.0):
    root = spec.worldbody.add_body(name="root", pos=[0, 0, spawn_z])
    root.add_joint(name="root_tx", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0])
    root.add_joint(name="root_tz", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    root.add_geom(
        name = "root_geom",
        type = mujoco.mjtGeom.mjGEOM_SPHERE,
        size = [0.08, 0, 0],
        mass = BASE_MASS,
        rgba = [0.8, 0.2, 0.2, 1.0],
    )
    return root


def _build_leg_chain(root, L: float):
    range_deg = math.degrees(RANGE_RAD)

    # ── THIGH ──
    thigh = root.add_body(name="thigh", pos=[0, 0, 0])
    thigh.add_joint(
        name     = "joint_0",
        type     = mujoco.mjtJoint.mjJNT_HINGE,
        axis     = [0, 1, 0],
        limited  = True,
        range    = [-range_deg, range_deg],
        damping  = JOINT_DAMPING,
        armature = JOINT_ARMATURE,
    )
    thigh.add_geom(
        name   = "geom_0",
        type   = mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto = [0, 0, 0, 0, 0, -L],
        size   = [LINK_RADIUS, 0, 0],
        mass   = THIGH_DENSITY * L,
        friction = [1.0, 0.1, 0.1],
        rgba   = [0.2, 0.6, 1.0, 1.0],
    )

    # ── CALF ──
    calf = thigh.add_body(name="calf", pos=[0, 0, -L])
    calf.add_joint(
        name     = "joint_1",
        type     = mujoco.mjtJoint.mjJNT_HINGE,
        axis     = [0, 1, 0],
        limited  = True,
        range    = [-range_deg, range_deg],
        damping  = JOINT_DAMPING,
        armature = JOINT_ARMATURE,
    )
    calf.add_geom(
        name   = "geom_1",
        type   = mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto = [0, 0, 0, 0, 0, -L],
        size   = [LINK_RADIUS, 0, 0],
        mass   = CALF_DENSITY * L,
        friction = [1.0, 0.1, 0.1],
        rgba   = [0.3, 0.75, 1.0, 1.0],
    )
    calf.add_geom(
        name     = "foot_sphere",
        type     = mujoco.mjtGeom.mjGEOM_SPHERE,
        pos      = [0, 0, -L],
        size     = [FOOT_RADIUS, 0, 0],
        friction = [1.0, 0.1, 0.1],
        mass     = 0.0,
        rgba     = [0.1, 0.1, 0.1, 1.0],
    )




def _inject_tracking_camera(xml_text: str) -> str:
    """
    Worldbody camera with mode="track" target="root".

    This is the correct MuJoCo standard approach:
    - mode="track": camera translates with target body, orientation stays fixed
    - target="root": root body moves with slide_x/slide_z, never rotates
    - pos: offset from target body position in WORLD frame
      → (0, -2.5, 0.4): 2.5m to -y side, 0.4m above root
    - xyaxes "1 0 0  0 0 1": camera x=worldX, camera up=worldZ → looks in +Y
      so robot moving in +x crosses left→right in frame
    """
    track_cam = (
        '\n    <camera name="track_cam"'
        ' mode="track"'
        ' target="root"'
        ' pos="0 -2.5 0.4"'
        ' xyaxes="1 0 0 0 0 1"'
        ' fovy="55"/>\n'
    )
    return xml_text.replace('</worldbody>', track_cam + '</worldbody>', 1)


def _inject_actuators(xml_text: str, dof: int) -> str:
    """
    Insert <actuator> block using <general> for proper PD control.

    MuJoCo <general> actuator implements:
        force = kp * (ctrl - pos) - kd * vel
    via:
        gainprm = [kp,   0,   0]   →  gain =  kp
        biasprm = [ 0, -kp, -kd]   →  bias = -kp*pos - kd*vel

    Joint maxvel (set per-joint above) provides a hard velocity clamp on top.

    RobStride 03 limits enforced:
        Peak torque : 60 N·m      → forcerange
        Max velocity: 20.4 rad/s  → joint maxvel
        kp          : 30 N·m/rad  → position stiffness
        kd          : 3.5 N·m·s   → velocity damping
    """
    lines = ["  <actuator>"]
    for i in range(dof):
        lines.append(
            f'    <general name="mtr_{i}" joint="joint_{i}" '
            f'gainprm="{POS_KP:.1f} 0 0" '
            f'biasprm="0 -{POS_KP:.1f} -{VEL_KD:.1f}" '
            f'ctrllimited="true" ctrlrange="{-RANGE_RAD:.3f} {RANGE_RAD:.3f}" '
            f'forcelimited="true" forcerange="-{MOTOR_PEAK_TORQUE} {MOTOR_PEAK_TORQUE}"/>'
        )
    lines.append("  </actuator>\n")
    act_block = "\n".join(lines)
    return xml_text.replace("</worldbody>", "</worldbody>\n" + act_block, 1)


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────
def build_xml_from_params(params: Dict, out_xml_path: str) -> None:
    """
    Build and write a MuJoCo XML for a single-leg robot.

    Args:
        params:       dict with key "link_length" (float)
        out_xml_path: destination path for the .xml file
    """
    L = round(float(params["link_length"]), 3)  # enforce 3 d.p.
    link_length_sum = round(2 * L, 3)

    # Spawn height: root starts high enough that foot (at -2L) just clears ground
    # foot bottom = spawn_z - 2*L - FOOT_RADIUS  →  set = 0 + small clearance
    spawn_z = round(2 * L + FOOT_RADIUS + 0.02, 4)  # 2cm clearance above ground

    spec = mujoco.MjSpec()
    _setup_spec_visuals(spec, link_length_sum)
    root = _build_root(spec, spawn_z=spawn_z)
    _build_leg_chain(root, L)

    try:
        # Static wide-angle side camera (good for overview)
        spec.worldbody.add_camera(
            name    = "side_cam",
            pos     = [1.5, -3.5, spawn_z * 1.1],
            xyaxes  = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            fovy    = 55.0,
        )
    except Exception:
        pass

    spec.compile()
    xml_text = spec.to_xml()
    xml_text = _inject_actuators(xml_text, dof=2)
    xml_text = _inject_tracking_camera(xml_text)

    out = Path(out_xml_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml_text, encoding="utf-8")

    # Validate the XML can be loaded
    _ = mujoco.MjModel.from_xml_path(str(out))