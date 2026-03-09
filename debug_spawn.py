"""
python debug_spawn2.py --link_length 0.25
"""
import sys, argparse
sys.path.insert(0, ".")
import torch
from pipeline.xml_builder import build_xml_from_params
from leg_env_mjlab import make_single_leg_env
import tempfile, pathlib

parser = argparse.ArgumentParser()
parser.add_argument("--link_length", type=float, default=0.25)
args = parser.parse_args()

with tempfile.TemporaryDirectory() as td:
    xml = str(pathlib.Path(td) / "model.xml")
    build_xml_from_params({"link_length": args.link_length}, xml)

    env = make_single_leg_env(xml, num_envs=4, device="cuda:0")
    env.reset()

    d = env.scene.entities["robot"].data

    print("\n===== ALL BODIES =====")
    for i in range(d.body_link_pos_w.shape[1]):
        print(f"body[{i}] link_pos_w: {d.body_link_pos_w[0, i].cpu().numpy()}")
    print()
    for i in range(d.body_com_pos_w.shape[1]):
        print(f"body[{i}] com_pos_w:  {d.body_com_pos_w[0, i].cpu().numpy()}")

    print(f"\njoint_pos[0]: {d.joint_pos[0].cpu().numpy()} (slide_x, slide_z, joint_0, joint_1)")

    # Run 5 steps with zero action and see if anything moves
    for step in range(5):
        env.step(torch.zeros(4, 2, device="cuda:0"))

    print("\n===== AFTER 5 STEPS (zero action) =====")
    for i in range(d.body_link_pos_w.shape[1]):
        print(f"body[{i}] link_pos_w: {d.body_link_pos_w[0, i].cpu().numpy()}")
    print(f"joint_pos[0]: {d.joint_pos[0].cpu().numpy()}")
    print(f"joint_vel[0]: {d.joint_vel[0].cpu().numpy()}")
    print(f"root_link_lin_vel_w[0]: {d.root_link_lin_vel_w[0].cpu().numpy()}")

    env.close()