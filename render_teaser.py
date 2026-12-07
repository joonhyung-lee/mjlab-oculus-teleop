"""Render the README teaser using scripted right Touch controller frames."""

from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig
from PIL import Image, ImageDraw, ImageFont

from quest import Clutch, Frame
from teleop import build_env

OUTPUT = Path(__file__).resolve().parent / "docs" / "yam-ego.gif"
TARGET_COLOR = (56, 235, 219)


def render():
    torch.manual_seed(7)
    with closing(build_env("cpu")) as env, torch.inference_mode():
        env.reset(seed=7)
        model = env.sim.mj_model
        data = env.sim.data
        site = model.site("robot/grasp_site").id
        cube = model.body("cube/cube").id
        cube_geom = model.geom("cube/cube_geom").id
        cube_x, cube_y, _ = data.xpos[0, cube].tolist()
        resting_height = model.geom_size[cube_geom, 2]
        start = data.site_xpos[0, site].tolist()
        control = Clutch(start)
        camera = ViewerConfig(
            width=720,
            height=405,
            distance=0.70,
            azimuth=144,
            elevation=-45,
            lookat=(0.27, 0.02, 0.12),
            fovy=54,
            site_group=(0,) * 6,
            enable_reflections=False,
        )
        font = ImageFont.load_default(size=17)

        # World-space waypoints for the grasp site, with time to settle at each one.
        poses = (
            (start, 0.0, 0.30, "Ready"),
            ((cube_x, cube_y, 0.135), 0.0, 1.30, "Approach"),
            ((cube_x, cube_y, 0.045), 0.0, 1.10, "Descend"),
            ((cube_x, cube_y, 0.045), 1.0, 0.85, "Grasp"),
            ((cube_x, cube_y, 0.185), 1.0, 1.45, "Lift"),
            ((cube_x, cube_y, 0.185), 1.0, 0.60, "Hold"),
        )
        images = []
        palette = None
        previous_xyz, previous_trigger = (0.0, 0.0, 0.0), 0.0
        step = 0
        held_rise = float("inf")

        def draw_target(visualizer):
            visualizer.add_sphere(
                np.asarray(control.target),
                0.008,
                tuple(channel / 255 for channel in TARGET_COLOR) + (1.0,),
            )

        with closing(OffscreenRenderer(model, camera, env.scene)) as renderer:
            renderer.initialize()
            for (x, y, z), trigger, duration, phase in poses:
                xyz = (start[1] - y, z - start[2], start[0] - x)
                steps = round(duration / env.step_dt)
                for index in range(1, steps + 1):
                    blend = min(1.0, index / (steps * 0.7))
                    position = tuple(
                        a + (b - a) * blend for a, b in zip(previous_xyz, xyz)
                    )
                    pressure = previous_trigger + (trigger - previous_trigger) * blend
                    control.update(
                        Frame(position, True, pressure),
                        0,
                        data.site_xpos[0, site].tolist(),
                    )
                    action = torch.tensor([[*control.target, control.opening]])
                    _, _, terminated, truncated, _ = env.step(action)
                    if bool(terminated[0] | truncated[0]):
                        raise RuntimeError(
                            "The teaser episode reset during scripted input"
                        )
                    rise = float(data.xpos[0, cube, 2]) - resting_height
                    if phase == "Hold":
                        held_rise = min(held_rise, rise)
                    step += 1
                    if step % 3:
                        continue

                    renderer.update(data, debug_vis_callback=draw_target)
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
                    status = f"{phase}   /   Trigger {pressure:.0%}"
                    if phase in ("Lift", "Hold"):
                        status = f"{phase}   /   Cube +{max(0.0, rise) * 100:.0f} cm"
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

        if held_rise < 0.10:
            raise RuntimeError(f"Cube rose only {held_rise:.3f} m during the hold")
        print(
            f"Cube held at least {held_rise * 100:.1f} cm above its resting position."
        )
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
