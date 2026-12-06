"""Render the README teaser using scripted right Touch controller frames."""

import math
from contextlib import closing
from pathlib import Path

import mujoco
import torch
from PIL import Image, ImageDraw, ImageFont

from quest import Clutch, Frame
from teleop import build_env

OUTPUT = Path(__file__).resolve().parent / "docs" / "teaser.gif"
TARGET_COLOR = (56, 235, 219)


def render():
    with closing(build_env("cpu")) as env, torch.inference_mode():
        env.reset(seed=7)
        model = env.sim.mj_model
        data = env.sim.data
        render_data = mujoco.MjData(model)
        site = model.site("robot/grasp_site").id
        start = data.site_xpos[0, site].tolist()
        control = Clutch(start)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (0.13, 0.014, 0.187)
        camera.distance = 0.98
        camera.azimuth = 130
        camera.elevation = -27
        font = ImageFont.load_default(size=17)

        # Controller-space XYZ offsets, grip, trigger and duration in seconds.
        poses = (
            ((0.0, 0.0, 0.0), True, 0.0, 0.40),
            ((-0.11, -0.04, -0.085), True, 0.0, 1.12),
            ((-0.11, -0.04, -0.085), True, 0.92, 0.68),
            ((-0.05, 0.09, -0.035), True, 0.92, 1.16),
            ((0.0, 0.0, 0.0), False, 0.0, 0.64),
            ((0.0, 0.0, 0.0), True, 0.0, 0.16),
            ((0.06, -0.09, 0.035), True, 0.0, 1.12),
            ((0.06, -0.09, 0.035), False, 0.0, 0.48),
        )
        images = []
        palette = None
        previous_xyz, previous_trigger = poses[0][0], 0.0
        generation = step = 0
        with mujoco.Renderer(model, width=720, height=405) as renderer:
            for xyz, grip, trigger, duration in poses:
                if not grip:
                    generation += 1
                steps = round(duration / env.step_dt)
                for index in range(1, steps + 1):
                    blend = (1 - math.cos(math.pi * index / steps)) / 2
                    position = tuple(
                        a + (b - a) * blend for a, b in zip(previous_xyz, xyz)
                    )
                    pressure = previous_trigger + (trigger - previous_trigger) * blend
                    control.update(
                        Frame(position, grip, pressure),
                        generation,
                        data.site_xpos[0, site].tolist(),
                    )
                    action = torch.tensor([[*control.target, control.opening]])
                    _, _, terminated, truncated, _ = env.step(action)
                    if bool(terminated[0] | truncated[0]):
                        raise RuntimeError(
                            "The teaser episode reset during scripted input"
                        )
                    step += 1
                    if step % 3:
                        continue

                    render_data.qpos[:] = data.qpos[0].numpy()
                    render_data.mocap_pos[:] = data.mocap_pos[0].numpy()
                    render_data.mocap_quat[:] = data.mocap_quat[0].numpy()
                    mujoco.mj_forward(model, render_data)
                    renderer.update_scene(render_data, camera=camera)
                    scene = renderer.scene
                    mujoco.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        (0.009, 0.009, 0.009),
                        control.target,
                        (1, 0, 0, 0, 1, 0, 0, 0, 1),
                        (*[channel / 255 for channel in TARGET_COLOR], 1.0),
                    )
                    scene.geoms[scene.ngeom].emission = 1.0
                    scene.ngeom += 1
                    image = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(image)
                    draw.rounded_rectangle(
                        (16, 359, 704, 389), radius=8, fill="#101b24"
                    )
                    draw.ellipse((27, 369, 37, 379), fill=TARGET_COLOR)
                    draw.text(
                        (46, 374),
                        "Cartesian target",
                        fill="white",
                        font=font,
                        anchor="lm",
                    )
                    status = (
                        f"Grip held   /   Trigger {pressure:.0%}"
                        if grip
                        else "Grip released   /   Target held"
                    )
                    draw.text((692, 374), status, fill="white", font=font, anchor="rm")
                    if palette is None:
                        palette = image.quantize(colors=127)
                        palette.putpalette(
                            palette.getpalette()[: 127 * 3] + list(TARGET_COLOR)
                        )
                    images.append(
                        image.quantize(palette=palette, dither=Image.Dither.NONE)
                    )
                previous_xyz, previous_trigger = xyz, trigger

        OUTPUT.parent.mkdir(exist_ok=True)
        images[0].save(
            OUTPUT,
            save_all=True,
            append_images=images[1:],
            duration=round(3_000 * env.step_dt),
            loop=0,
            optimize=True,
        )


if __name__ == "__main__":
    render()
