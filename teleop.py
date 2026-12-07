"""Quest 2 teleoperation of a simulated robot, with optional LeRobot recording and HG-DAgger.

python teleop.py --robot yam --serial <serial>                         # teleop
python teleop.py --robot yam --serial <serial> --record data/yam       # record demos (A save, B discard)
python teleop.py --robot yam --serial <serial> --record data/yam-dagger --policy outputs/act/pretrained_model
"""

import argparse
import contextlib
import math
import time
from pathlib import Path

from octeleop.quest import Clutch, QuestStream


def smoke(teleop):
    """Headset-free check: command +4 cm through the live action path."""
    start = teleop.tip()
    control = Clutch((start[0], start[1], start[2] + 0.04), teleop.tip_rot())
    for _ in range(100):
        if teleop.step(teleop.human_action(control)):
            raise RuntimeError("Smoke episode reset before reaching the target")
    final = teleop.tip()
    print(f"start={start}, target={control.target}, measured={final}")
    error = math.dist(control.target, final)
    if not error < 0.01:
        raise RuntimeError(f"Missed the +4 cm target by {error:.3f} m")
    print("PASS: simulated robot responded to a Cartesian command.")


def viewer(teleop, name, stack):
    """Viser view of the session; returns the per-step update callback."""
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene

    env = teleop.env
    server = viser.ViserServer(host="127.0.0.1", label=f"Quest 2 / {name}")
    stack.callback(server.stop)
    scene = MjlabViserScene(server, env.sim.mj_model, num_envs=1)
    scene.create_scene_gui(camera_distance=1.0, camera_azimuth=135.0, camera_elevation=30.0)
    status = server.gui.add_text("Quest 2", initial_value="Waiting for right controller", disabled=True)
    marker = server.scene.add_frame("/quest_target", axes_length=0.045, axes_radius=0.002)
    touch = tactile_panel(server, teleop.skin) if teleop.skin else None

    def update(control, frame, human):
        marker.position = control.target
        status.value = "Waiting for tracking" if frame is None else "Human" if human else "Released"
        scene.update(env.sim.data)
        if scene.needs_update:
            scene.refresh_visualization()
        if touch:
            touch()

    return update


def tactile_panel(server, skin, seconds=10.0, fps=50):
    """Taxels as colored points on each pad, per-pad heatmaps, and a rolling grip-force (total compression) plot."""
    import numpy as np
    from viser import uplot

    from octeleop.tactile import colorize

    clouds = {
        side: server.scene.add_point_cloud(
            f"/tactile/{side}", points=pts, colors=colorize(np.zeros(len(pts))), point_size=0.0007
        )
        for side, pts in skin.points().items()
    }
    with server.gui.add_folder("Tactile"):
        images = {side: server.gui.add_image(np.zeros((1, 1, 3), np.uint8), label=f"{side} pad") for side in clouds}
        n = int(seconds * fps)
        history = np.zeros((1 + len(clouds), n))
        history[0] = np.linspace(-seconds, 0, n)
        plot = server.gui.add_uplot(
            data=tuple(history),
            series=(
                uplot.Series(label="t (s)"),
                *(uplot.Series(label=side, stroke=c, width=2) for side, c in zip(clouds, ("#5aa9e6", "#e6a15a"))),
            ),
            title="Grip (total gel compression, mm)",
            aspect=2.0,
        )
    step = 0

    def update():
        nonlocal step
        maps, points = skin.maps(), skin.points()
        history[1:, :-1] = history[1:, 1:]
        for row, (side, depth) in enumerate(maps.items(), start=1):
            history[row, -1] = depth.sum()
            clouds[side].points, clouds[side].colors = points[side], colorize(depth.ravel())
        step += 1
        if step % 5 == 0:  # GUI widgets at 10 Hz; the 3D points follow every step
            plot.data = tuple(history)
            for side, depth in maps.items():
                images[side].image = np.kron(colorize(depth[::-1]), np.ones((12, 12, 1), np.uint8))

    return update


def read(serial):
    with QuestStream(serial) as stream:
        while True:
            frame, _ = stream.sample()
            print(frame or "Waiting for right controller...", flush=True)
            time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=("yam", "g1", "polyumi"), default="yam")
    parser.add_argument("--serial")
    parser.add_argument("--record", type=Path, help="new LeRobotDataset directory")
    parser.add_argument("--policy", help="LeRobot pretrained_model directory; the grip hands control to you")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--reader", action="store_true")
    args = parser.parse_args()
    if not args.smoke and not args.serial:
        parser.error("--serial is required for live input")
    if args.record and args.record.exists():
        parser.error(f"{args.record} exists; choose a new directory")
    if args.reader:
        return read(args.serial)

    import torch

    from octeleop.envs import ROBOTS
    from octeleop.session import Policy, Teleop, run

    robot = ROBOTS[args.robot]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with contextlib.ExitStack() as stack, torch.inference_mode():
        # Cameras feed the dataset and the policy; plain teleop skips their render cost.
        teleop = Teleop(robot, device, cameras=bool(args.record or args.policy))
        stack.callback(teleop.env.close)
        if args.smoke:
            return smoke(teleop)
        recorder = None
        if args.record:
            from octeleop.record import Recorder

            recorder = Recorder(args.record, teleop, args.robot)
            stack.callback(recorder.close)
        policy = Policy(args.policy, device, robot, args.robot) if args.policy else None
        on_step = viewer(teleop, args.robot.upper(), stack)
        stream = stack.enter_context(QuestStream(args.serial))
        print("Hold the right grip to drive. A saves the episode, B discards it.", flush=True)
        run(teleop, stream, policy, recorder, on_step)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        main()
