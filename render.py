"""Render the README previews from scripted right Touch input: python render.py [yam] [g1] [polyumi]."""

import sys
from contextlib import closing
from math import atan, radians
from pathlib import Path

import numpy as np
import torch

from octeleop.capture import INSET_SIZE, compose, look_at, mj_camera, save_gif, viser_capture
from octeleop.envs import ROBOTS, make_env, reset
from octeleop.quest import Clutch, Frame, controller_offset

DOCS = Path(__file__).resolve().parent / "docs"


def quat(control):
    """The clutch's target rotation as the wxyz quaternion the IK action takes."""
    import mujoco

    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, control.rotation.ravel())
    return out.tolist()


def render_grasp(name, grasp_dz):
    """Approach, grasp grasp_dz above the cube's middle, lift, hold; writes docs/{name}-ego.gif."""
    robot = ROBOTS[name]
    torch.manual_seed(7)
    with closing(make_env(robot, "cpu")) as env, torch.inference_mode():
        reset(env, seed=7)
        model, data = env.sim.mj_model, env.sim.data
        site = model.site("robot/grasp_site").id
        cube = model.body("cube/cube").id
        start = data.site_xpos[0, site].tolist()
        control = Clutch(start, data.site_xmat[0, site].numpy(), robot.opening)
        for _ in range(25):
            env.step(torch.tensor([[*start, *quat(control), control.opening]]))
        cube_x, cube_y, resting_height = data.xpos[0, cube].tolist()
        wrist = model.camera(robot.wrist_camera).id
        if model.cam_sensorsize[wrist, 1] > 0:
            fov = 2 * atan(model.cam_sensorsize[wrist, 1] / (2 * model.cam_intrinsic[wrist, 1]))
        else:
            fov = radians(float(model.cam_fovy[wrist]))
        external = look_at(*robot.external_view, 40)

        # World-space waypoints for the grasp site, with time to settle at each one.
        poses = (
            (start, 0.0, 0.30, "Ready"),
            ((cube_x, cube_y, resting_height + 0.115), 0.0, 1.30, "Approach"),
            ((cube_x, cube_y, resting_height + grasp_dz), 0.0, 1.10, "Descend"),
            ((cube_x, cube_y, resting_height + grasp_dz), 1.0, 0.85, "Grasp"),
            ((cube_x, cube_y, resting_height + 0.165), 1.0, 1.45, "Lift"),
            ((cube_x, cube_y, resting_height + 0.165), 1.0, 0.60, "Hold"),
        )
        images = []
        previous_xyz, previous_trigger = (0.0, 0.0, 0.0), 0.0
        step = 0
        held_rise = float("inf")

        with viser_capture(model) as (scene, target, capture):
            for (x, y, z), trigger, duration, phase in poses:
                # Inverse of the clutch map: world waypoint to controller displacement.
                xyz = controller_offset(np.subtract((x, y, z), start))
                steps = round(duration / env.step_dt)
                for index in range(1, steps + 1):
                    blend = min(1.0, index / (steps * 0.7))
                    position = tuple(a + (b - a) * blend for a, b in zip(previous_xyz, xyz))
                    pressure = previous_trigger + (trigger - previous_trigger) * blend
                    control.update(
                        Frame(position, True, pressure), 0, data.site_xpos[0, site].tolist(), data.site_xmat[0, site]
                    )
                    _, _, terminated, truncated, _ = env.step(
                        torch.tensor([[*control.target, *quat(control), control.opening]])
                    )
                    if bool(terminated[0] | truncated[0]):
                        raise RuntimeError("The teaser episode reset during scripted input")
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
                    inset = capture(mj_camera(data, wrist, fov), INSET_SIZE)
                    images.append(
                        compose(main, inset, f"{name.upper()}  /  External view", status, inset_label="Wrist camera")
                    )
                previous_xyz, previous_trigger = xyz, trigger

        if held_rise < 0.10:
            raise RuntimeError(f"Cube rose only {held_rise:.3f} m during the hold")
        print(f"Cube held at least {held_rise * 100:.1f} cm above its resting position.")
        save_gif(DOCS / f"{name}-ego.gif", images, round(3_000 * env.step_dt))


def render_g1():
    with closing(make_env(ROBOTS["g1"], "cpu")) as env, torch.inference_mode():
        reset(env, seed=7)
        model, data = env.sim.mj_model, env.sim.data
        palm = model.site("robot/right_palm").id
        start = data.site_xpos[0, palm].clone()
        control = Clutch(start.tolist(), data.site_xmat[0, palm].numpy())
        camera = model.camera("robot/ego").id
        fov = radians(float(model.cam_fovy[camera]))
        external = look_at(*ROBOTS["g1"].external_view, 45)
        frames = []
        # Controller displacements, headset frame.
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
                    control.update(Frame(xyz, True, 0), 0, data.site_xpos[0, palm].tolist(), data.site_xmat[0, palm])
                    env.step(torch.tensor([[*control.target, *quat(control)]]))
                    if index % 3:
                        continue
                    scene.update(data)
                    scene.refresh_visualization()
                    target.position = control.target
                    head = capture(mj_camera(data, camera, fov))
                    frames.append(compose(head, capture(external, INSET_SIZE), "G1  /  Head camera", phase))
                if phase == "Hold":
                    error = (data.site_xpos[0, palm] - torch.tensor(control.target)).norm().item()
                    print(f"G1 palm tracking error at hold: {100 * error:.1f} cm.")
                    if error >= 0.035 or (data.site_xpos[0, palm] - start).norm().item() < 0.15:
                        raise RuntimeError("G1 palm failed to reach the demonstration target")
                previous = goal
        save_gif(DOCS / "g1-ego.gif", frames, round(3_000 * env.step_dt))


if __name__ == "__main__":
    renders = {
        "yam": lambda: render_grasp("yam", 0.025),
        "g1": render_g1,
        "polyumi": lambda: render_grasp("polyumi", 0.0),
    }
    for name in sys.argv[1:] or renders:
        renders[name]()
