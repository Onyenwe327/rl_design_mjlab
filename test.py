import torch
import mujoco
from dataclasses import dataclass, field
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.scene import SceneCfg
from mjlab.entity import EntityCfg, EntityArticulationInfoCfg
from mjlab.sim import SimulationCfg, MujocoCfg
from mjlab.viewer import ViserPlayViewer
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.actuator.xml_actuator import XmlPositionActuatorCfg  # ← XML actuator 包装

def load_my_robot_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file("./leg_0.25m.xml")

def make_robot_cfg() -> EntityCfg:
    return EntityCfg(
        spec_fn=load_my_robot_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlPositionActuatorCfg(
                    target_names_expr=("joint_0", "joint_1"),
                ),
            )
        )
    )

@dataclass
class MyCustomEnvCfg(ManagerBasedRlEnvCfg):
    scene: SceneCfg = field(default_factory=lambda: SceneCfg(num_envs=1))
    sim: SimulationCfg = field(default_factory=lambda: SimulationCfg(mujoco=MujocoCfg(timestep=0.005)))
    decimation: int = 4

def main():
    env_cfg = MyCustomEnvCfg()
    env_cfg.scene.entities = {"my_robot": make_robot_cfg()}
    env_cfg.actions = {
        "joint_pos": JointPositionActionCfg(
            entity_name="my_robot",
            actuator_names=("joint_0", "joint_1"),
            scale=1.0,
            use_default_offset=True,
        )
    }

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)

    env.get_observations = lambda: {}

    policy = RandomPolicy(env)
    viewer = ViserPlayViewer(env, policy)
    viewer.setup()

    obs, _ = env.reset()
    viewer.sync_env_to_viewer()

    print("="*60)
    print("[INFO] Viewer ready at http://localhost:8080")
    print("="*60)
    viewer.run()

class RandomPolicy:
    def __init__(self, env):
        self.env = env
    def __call__(self, obs):
        act_dim = self.env.action_space.shape[-1]
        return torch.rand(self.env.num_envs, act_dim, device=self.env.device) * 2.0 - 1.0

if __name__ == "__main__":
    main()