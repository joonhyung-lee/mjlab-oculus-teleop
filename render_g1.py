"""Render a scripted Quest arm reach from the simulated G1's head."""

from contextlib import closing
from dataclasses import replace
from math import radians
from pathlib import Path

import numpy as np
import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import DifferentialIKActionCfg
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg

from capture_viser import INSET_SIZE, compose, look_at, save_gif, viser_capture
from quest import Clutch, Frame

OUTPUT = Path(__file__).resolve().parent / "docs" / "g1-ego.gif"


def g1_spec():
    spec = get_g1_robot_cfg().spec_fn()
    spec.delete(spec.joint("floating_base_joint"))
    # The fixed-base entity places its mocap root at the configured standing height.
    spec.body("pelvis").pos[:] = 0
    torso = spec.body("torso_link")
    torso.add_camera(
        name="ego", pos=(0.10, 0, 0.43), xyaxes=(0, -1, 0, 0.88, 0, 0.48), fovy=61
    )
    return spec


def render():
    robot = get_g1_robot_cfg()
    robot.spec_fn = g1_spec
    robot.init_state = replace(
        robot.init_state,
        joint_pos={**robot.init_state.joint_pos, ".*_shoulder_pitch_joint": -0.24},
    )
    cfg = ManagerBasedRlEnvCfg(
        decimation=4,
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"), entities={"robot": robot}
        ),
        actions={
            "palm": DifferentialIKActionCfg(
                entity_name="robot",
                actuator_names=("right_(shoulder|elbow|wrist).*",),
                frame_type="site",
                frame_name="right_palm",
                use_relative_mode=False,
                orientation_weight=0,
                damping=0.035,
                max_dq=0.12,
                joint_limit_weight=0.1,
            )
        },
    )
    cfg.sim.mujoco.timestep = 0.005
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env, torch.inference_mode():
        env.reset(seed=7)
        entity = env.scene["robot"]
        entity.set_joint_position_target(entity.data.default_joint_pos)
        model, data = env.sim.mj_model, env.sim.data
        palm = model.site("robot/right_palm").id
        start = data.site_xpos[0, palm].clone()
        control = Clutch(start.tolist())
        camera = model.camera("robot/ego").id
        camera_axes = np.diag((1, -1, -1))
        fov = radians(float(model.cam_fovy[camera]))
        external = look_at((1.72, -0.78, 1.13), (0.10, 0, 0.68), 45)
        frames = []
        poses = (
            ((0.0, 0.0, 0.0), "Ready", 24),
            ((0.03, 0.085, -0.13), "Reach", 63),
            ((-0.12, 0.08, -0.15), "Sweep", 63),
            ((-0.12, 0.08, -0.15), "Hold", 24),
            ((0.0, 0.0, 0.0), "Return", 63),
        )
        previous = (0.0, 0.0, 0.0)

        with viser_capture(model) as (scene, target, capture):
            for goal, phase, steps in poses:
                for index in range(steps):
                    t = min(1, index / (0.7 * steps))
                    xyz = tuple(a + (b - a) * t for a, b in zip(previous, goal))
                    control.update(
                        Frame(xyz, True, 0), 0, data.site_xpos[0, palm].tolist()
                    )
                    env.step(torch.tensor([control.target]))
                    if index % 3:
                        continue
                    scene.update(data)
                    scene.refresh_visualization()
                    target.position = control.target
                    position = data.cam_xpos[0, camera].numpy()
                    rotation = (
                        data.cam_xmat[0, camera].numpy().reshape(3, 3) @ camera_axes
                    )
                    frames.append(
                        compose(
                            capture((position, rotation, fov)),
                            capture(external, INSET_SIZE),
                            "G1  /  Head camera",
                            phase,
                        )
                    )
                if phase == "Hold":
                    error = (
                        (data.site_xpos[0, palm] - torch.tensor(control.target))
                        .norm()
                        .item()
                    )
                    print(f"G1 palm tracking error at hold: {100 * error:.1f} cm.")
                    if (
                        error >= 0.035
                        or (data.site_xpos[0, palm] - start).norm().item() < 0.15
                    ):
                        raise RuntimeError(
                            "G1 palm failed to reach the demonstration target"
                        )
                previous = goal
        save_gif(OUTPUT, frames, round(3_000 * env.step_dt))


if __name__ == "__main__":
    render()
