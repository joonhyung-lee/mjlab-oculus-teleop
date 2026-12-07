"""mjlab environments. mjlab imports stay inside functions so the Quest reader starts without it."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace


def gravity_compensate(spec):
    """The IK servo commands joint positions; cancel static gravity torque so it does not become tracking error."""
    for body in spec.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
    return spec


def ik_action(frame, actuators, damping, orientation_weight=0.5):
    """Damped least-squares IK on a site's absolute pose (position + wxyz). docs/control.md gives the math."""
    from mjlab.envs.mdp.actions import DifferentialIKActionCfg

    return DifferentialIKActionCfg(
        entity_name="robot",
        actuator_names=(actuators,),
        frame_type="site",
        frame_name=frame,
        use_relative_mode=False,
        orientation_weight=orientation_weight,
        damping=damping,
        max_dq=0.12,
        joint_limit_weight=0.1,
    )


def yam_cfg():
    """Stock YAM cube lift. Actions: grasp_site xyz, left finger position."""
    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.tasks.manipulation.config.yam.env_cfgs import yam_lift_cube_env_cfg

    from octeleop.tactile import add_skin

    cfg = yam_lift_cube_env_cfg(play=True)
    # The lift command also respawns the cube. Keep it in place until reset.
    cfg.commands["lift_height"].resampling_time_range = (cfg.episode_length_s,) * 2
    robot = cfg.scene.entities["robot"]
    make_robot = robot.spec_fn
    robot.spec_fn = lambda: add_skin(gravity_compensate(make_robot()), ROBOTS["yam"].pads.values())
    cfg.actions = {
        "hand": ik_action("grasp_site", "joint.*", damping=0.05),
        "gripper": JointPositionActionCfg(
            entity_name="robot", actuator_names=("left_finger",), use_default_offset=False, scale=1.0
        ),
    }
    return cfg


def g1_cfg():
    """Fixed-base G1 with a head camera "ego". Action: right_palm xyz."""
    from mjlab.asset_zoo.robots import get_g1_robot_cfg
    from mjlab.envs import ManagerBasedRlEnvCfg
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
    return cfg


def polyumi_cfg():
    """PolyUMI handheld gripper over specialist_sim's desk on a 6-DoF mount (x/y/z slides, then three hinges about
    grasp_site), no arm. Actions: grasp_site pose, left finger travel. Run `python -m octeleop.polyumi GLB` first.
    MjSpec hinge ranges are in degrees."""
    import mujoco
    import numpy as np
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.envs import ManagerBasedRlEnvCfg
    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.scene import SceneCfg
    from mjlab.tasks.manipulation.config.yam.env_cfgs import get_cube_spec
    from mjlab.terrains import TerrainEntityCfg

    from octeleop import polyumi
    from octeleop.tabletop import TOP, add_desk

    def robot_spec():
        spec = mujoco.MjSpec()
        mount = spec.worldbody.add_body(name="mount", explicitinertial=True, mass=0.01, inertia=(1e-5,) * 3)
        axes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        for axis, name in zip(axes, "xyz"):
            mount.add_joint(name=f"mount_{name}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, range=(-0.4, 0.4))
        for axis, name in zip(axes, "xyz"):
            mount.add_joint(
                name=f"mount_r{name}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, range=(-85, 85), armature=0.1
            )
        down = np.zeros(9)
        mujoco.mju_quat2Mat(down, polyumi.DOWN)
        grasp = down.reshape(3, 3) @ polyumi.GRASP
        mount.add_frame(pos=-grasp, quat=polyumi.DOWN).attach_body(polyumi.gripper_spec().body("base"), "", "")
        return gravity_compensate(spec)

    def desk_spec():
        spec = mujoco.MjSpec()
        add_desk(spec.worldbody)
        return spec

    robot = EntityCfg(
        spec_fn=robot_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, TOP + 0.15),
            joint_pos={
                "(left|right)_finger": polyumi.OPEN,
                "mount_.*": 0.0,
                "gear_.*": 0.0,
                "trigger": 0.0,
                "linkage_.*": 0.0,
            },
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=("mount_[xyz]",), stiffness=3000, damping=150, effort_limit=200
                ),
                BuiltinPositionActuatorCfg(
                    target_names_expr=("mount_r.*",), stiffness=1000, damping=50, effort_limit=20
                ),
                BuiltinPositionActuatorCfg(
                    target_names_expr=("left_finger",), stiffness=400, damping=20, effort_limit=20
                ),
            )
        ),
    )
    cube = EntityCfg(spec_fn=get_cube_spec, init_state=EntityCfg.InitialStateCfg(pos=(0.05, 0.0, TOP + 0.021)))
    cfg = ManagerBasedRlEnvCfg(
        decimation=4,
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": robot, "desk": EntityCfg(spec_fn=desk_spec), "cube": cube},
        ),
        actions={
            "hand": ik_action("grasp_site", "mount_.*", damping=0.05),
            "gripper": JointPositionActionCfg(
                entity_name="robot", actuator_names=("left_finger",), use_default_offset=False, scale=1.0
            ),
        },
    )
    cfg.sim.mujoco.timestep, cfg.sim.mujoco.impratio, cfg.sim.mujoco.cone = 0.005, 10, "elliptic"
    cfg.sim.nconmax, cfg.sim.njmax = 200, 1000
    return cfg


def look_at_quat(eye, target):
    """MuJoCo camera quaternion (wxyz) at eye looking at target; cameras look along -z with +y up."""
    import mujoco
    import numpy as np

    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack((right, np.cross(right, forward), -forward)).ravel())
    return tuple(quat)


@dataclass(frozen=True)
class Robot:
    """A Quest-teleoperable robot: env config, IK site, gripper flag and its open target, and recorded cameras."""

    cfg: Callable
    site: str
    gripper: bool
    task: str
    wrist_camera: str
    external_view: tuple  # (eye, target) of a fixed world camera
    pads: dict = field(default_factory=dict)  # {side: body} that get a tactile skin
    fingers: dict = field(default_factory=dict)  # {side: finger link} whose contact with the cube is sensed
    opening: float = 0.037


ROBOTS = {
    "yam": Robot(
        cfg=yam_cfg,
        site="grasp_site",
        gripper=True,
        task="Lift the cube.",
        wrist_camera="robot/camera_d405",
        external_view=((0.73, -0.50, 0.49), (0.15, 0.03, 0.20)),
        pads={"left": "lf_down", "right": "rf_down"},
        fingers={"left": "link_left_finger", "right": "link_right_finger"},
    ),
    "g1": Robot(
        cfg=g1_cfg,
        site="right_palm",
        gripper=False,
        task="Reach with the right palm.",
        wrist_camera="robot/ego",
        external_view=((1.72, -0.78, 1.13), (0.10, 0.0, 0.68)),
    ),
    "polyumi": Robot(
        cfg=polyumi_cfg,
        site="grasp_site",
        gripper=True,
        task="Pick up the cube.",
        wrist_camera="robot/gopro",
        external_view=((0.80, -0.62, 1.22), (0.03, 0.0, 0.84)),
        pads={"left": "left_pad", "right": "right_pad"},
        fingers={"left": "left_finger", "right": "right_finger"},
        opening=0.02737,
    ),
}
IMAGE_SIZE = (240, 320)  # (height, width) of recorded camera frames


def make_env(robot, device, cameras=False):
    """Build the env; cameras=True adds "wrist" and "external" RGB sensors for recording."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.sensor import CameraSensorCfg, ContactMatch, ContactSensorCfg

    cfg = robot.cfg()
    cfg.scene.num_envs = 1
    cfg.scene.sensors = (cfg.scene.sensors or ()) + tuple(
        ContactSensorCfg(
            name=f"{side}_contact",
            primary=ContactMatch(mode="subtree", pattern=link, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="cube", entity="cube"),
            fields=("found", "force"),
            reduce="netforce",
        )
        for side, link in robot.fingers.items()
    )
    if cameras:
        height, width = IMAGE_SIZE
        eye, target = robot.external_view
        cfg.scene.sensors = (cfg.scene.sensors or ()) + (
            CameraSensorCfg(name="wrist", camera_name=robot.wrist_camera, height=height, width=width),
            CameraSensorCfg(
                name="external", pos=eye, quat=look_at_quat(eye, target), fovy=45, height=height, width=width
            ),
        )
    return ManagerBasedRlEnv(cfg, device=device)


def reset(env, seed=None):
    """Reset and hold every actuator without an action at its default pose."""
    env.reset(seed=seed)
    entity = env.scene["robot"]
    entity.set_joint_position_target(entity.data.default_joint_pos)
