"""Render a scripted Quest arm reach from the simulated G1's head."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import DifferentialIKActionCfg
from mjlab.scene import SceneCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig
from PIL import Image, ImageDraw, ImageFont

from quest import Clutch, Frame

OUTPUT = Path(__file__).resolve().parent / "docs" / "g1-ego.gif"


def g1_spec():
    spec = get_g1_robot_cfg().spec_fn()
    spec.delete(spec.joint("floating_base_joint"))
    # The fixed-base entity places its mocap root at the configured standing height.
    spec.body("pelvis").pos[:] = 0
    torso = spec.body("torso_link")
    torso.add_camera(
        name="ego", pos=(0.10, 0, 0.43), xyaxes=(0, -1, 0, 0.84, 0, 0.54), fovy=69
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
        view = ViewerConfig(
            width=720,
            height=405,
            distance=2.05,
            elevation=-14,
            azimuth=153,
            lookat=(0.10, 0, 0.65),
            site_group=(0,) * 6,
            geom_group=(1, 1, 1, 0, 0, 0),
            enable_reflections=False,
        )
        font = ImageFont.load_default(size=17)
        frames = []
        poses = (
            ((0.0, 0.0, 0.0), "Ready", 24),
            ((0.03, 0.085, -0.13), "Reach", 63),
            ((-0.12, 0.08, -0.15), "Sweep", 63),
            ((-0.12, 0.08, -0.15), "Hold", 24),
            ((0.0, 0.0, 0.0), "Return", 63),
        )
        previous = (0.0, 0.0, 0.0)

        def draw_target(visualizer):
            visualizer.add_sphere(
                np.asarray(control.target), 0.012, (0.20, 0.9, 0.8, 1)
            )

        with closing(OffscreenRenderer(model, view, env.scene)) as renderer:
            renderer.initialize()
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
                    renderer.update(
                        data, debug_vis_callback=draw_target, camera="robot/ego"
                    )
                    image = Image.fromarray(renderer.render())
                    renderer.update(data)
                    inset = Image.fromarray(renderer.render()).resize(
                        (192, 108), Image.Resampling.LANCZOS
                    )
                    image.paste(inset, (512, 16))
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((511, 15, 704, 124), outline="#8baaab", width=1)
                    draw.rounded_rectangle(
                        (16, 359, 704, 389), radius=8, fill="#101b24"
                    )
                    draw.text(
                        (29, 374),
                        "G1  /  Head camera",
                        fill="white",
                        font=font,
                        anchor="lm",
                    )
                    draw.text((692, 374), phase, fill="white", font=font, anchor="rm")
                    frames.append(image)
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
        palette = frames[0].quantize(colors=63)
        palette.putpalette(palette.getpalette()[: 63 * 3] + [51, 230, 204])
        frames = [
            frame.quantize(palette=palette, dither=Image.Dither.NONE)
            for frame in frames
        ]
        frames[0].save(
            OUTPUT, save_all=True, append_images=frames[1:], duration=60, loop=0
        )


if __name__ == "__main__":
    render()
