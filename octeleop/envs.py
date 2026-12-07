"""mjlab environments. mjlab imports stay inside functions so the Quest reader starts without it."""

from collections.abc import Callable
from dataclasses import dataclass, replace


def gravity_compensate(spec):
    """The IK servo commands joint positions; cancel static gravity torque so it does not become tracking error."""
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
    return spec


def ik_action(frame, actuators, damping):
    """Position-only damped least-squares IK on a site. README "Control" gives the math."""
    from mjlab.envs.mdp.actions import DifferentialIKActionCfg

    return DifferentialIKActionCfg(
        entity_name="robot",
        actuator_names=(actuators,),
        frame_type="site",
        frame_name=frame,
        use_relative_mode=False,
        orientation_weight=0.0,
        damping=damping,
        max_dq=0.12,
        joint_limit_weight=0.1,
    )


def yam_env(device):
    """Stock YAM cube lift. Actions: grasp_site xyz, left finger position."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.tasks.manipulation.config.yam.env_cfgs import yam_lift_cube_env_cfg

    cfg = yam_lift_cube_env_cfg(play=True)
    cfg.scene.num_envs = 1
    # The lift command also respawns the cube. Keep it in place until reset.
    cfg.commands["lift_height"].resampling_time_range = (cfg.episode_length_s,) * 2
    robot = cfg.scene.entities["robot"]
    make_robot = robot.spec_fn
    robot.spec_fn = lambda: gravity_compensate(make_robot())
    cfg.actions = {
        "hand": ik_action("grasp_site", "joint.*", damping=0.05),
        "gripper": JointPositionActionCfg(
            entity_name="robot", actuator_names=("left_finger",), use_default_offset=False, scale=1.0
        ),
    }
    return ManagerBasedRlEnv(cfg, device=device)


def g1_env(device):
    """Fixed-base G1 with a head camera "ego". Action: right_palm xyz."""
    from mjlab.asset_zoo.robots import get_g1_robot_cfg
    from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
    from mjlab.scene import SceneCfg
    from mjlab.terrains import TerrainEntityCfg

    def g1_spec():
        spec = get_g1_robot_cfg().spec_fn()
        spec.delete(spec.joint("floating_base_joint"))
        # The fixed-base entity places its mocap root at the configured standing height.
        spec.body("pelvis").pos[:] = 0
        spec.body("torso_link").add_camera(name="ego", pos=(0.10, 0, 0.43), xyaxes=(0, -1, 0, 0.88, 0, 0.48), fovy=61)
        return gravity_compensate(spec)

    robot = get_g1_robot_cfg()
    robot.spec_fn = g1_spec
    robot.init_state = replace(
        robot.init_state, joint_pos={**robot.init_state.joint_pos, ".*_shoulder_pitch_joint": -0.24}
    )
    cfg = ManagerBasedRlEnvCfg(
        decimation=4,
        scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), entities={"robot": robot}),
        actions={"palm": ik_action("right_palm", "right_(shoulder|elbow|wrist).*", damping=0.035)},
    )
    cfg.sim.mujoco.timestep = 0.005
    return ManagerBasedRlEnv(cfg, device=device)


@dataclass(frozen=True)
class Robot:
    """A Quest-teleoperable robot: env factory, IK site, and whether action[3] is the gripper."""

    make: Callable
    site: str
    gripper: bool


ROBOTS = {
    "yam": Robot(yam_env, "grasp_site", gripper=True),
    "g1": Robot(g1_env, "right_palm", gripper=False),
}


def reset(env, seed=7):
    """Reset and hold every actuator without an action at its default pose."""
    env.reset(seed=seed)
    entity = env.scene["robot"]
    entity.set_joint_position_target(entity.data.default_joint_pos)
