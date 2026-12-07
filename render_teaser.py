"""Render the README teaser using scripted right Touch controller frames."""

from contextlib import closing
from math import atan
from pathlib import Path

import numpy as np
import torch

from capture_viser import INSET_SIZE, compose, look_at, save_gif, viser_capture
from quest import Clutch, Frame
from teleop import build_env

OUTPUT = Path(__file__).resolve().parent / "docs" / "yam-ego.gif"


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
        wrist = model.camera("robot/camera_d405").id
        fov = 2 * atan(
            model.cam_sensorsize[wrist, 1] / (2 * model.cam_intrinsic[wrist, 1])
        )
        camera_axes = np.diag((1, -1, -1))
        external = look_at((0.73, -0.50, 0.49), (0.15, 0.03, 0.20), 40)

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
        previous_xyz, previous_trigger = (0.0, 0.0, 0.0), 0.0
        step = 0
        held_rise = float("inf")

        with viser_capture(model) as (scene, target, capture):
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

                    scene.update(data)
                    scene.refresh_visualization()
                    target.position = control.target
                    status = f"{phase}   /   Trigger {pressure:.0%}"
                    if phase in ("Lift", "Hold"):
                        status = f"{phase}   /   Cube +{max(0.0, rise) * 100:.0f} cm"
                    target.visible = True
                    main = capture(external)
                    target.visible = False
                    eye = data.cam_xpos[0, wrist].numpy()
                    rotation = (
                        data.cam_xmat[0, wrist].numpy().reshape(3, 3) @ camera_axes
                    )
                    images.append(
                        compose(
                            main,
                            capture((eye, rotation, fov), INSET_SIZE),
                            "YAM  /  External view",
                            status,
                            inset_label="Wrist camera",
                        )
                    )
                previous_xyz, previous_trigger = xyz, trigger

        if held_rise < 0.10:
            raise RuntimeError(f"Cube rose only {held_rise:.3f} m during the hold")
        print(
            f"Cube held at least {held_rise * 100:.1f} cm above its resting position."
        )
        save_gif(OUTPUT, images, round(3_000 * env.step_dt))


if __name__ == "__main__":
    render()
