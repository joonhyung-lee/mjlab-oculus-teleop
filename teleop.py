"""Quest 2 position teleoperation of a simulated robot: python teleop.py --robot {yam,g1}."""

import argparse
import contextlib
import math
import time

from octeleop.quest import Clutch, QuestStream


class Teleop:
    """One env plus the Quest-to-action path shared by the smoke check and the live loop."""

    def __init__(self, robot, device):
        import torch

        from octeleop.envs import reset

        self.robot = robot
        self.env = robot.make(device)
        reset(self.env)
        self.site = self.env.sim.mj_model.site(f"robot/{robot.site}").id
        self.action = torch.zeros((1, 4 if robot.gripper else 3), device=device)

    def tip(self):
        return self.env.sim.data.site_xpos[0, self.site].tolist()

    def step(self, control):
        """Send the clutch target (and gripper opening); return True if the episode reset."""
        self.action[0, :3] = self.action.new_tensor(control.target)
        if self.robot.gripper:
            self.action[0, 3] = control.opening
        _, _, terminated, truncated, _ = self.env.step(self.action)
        return bool(terminated[0] | truncated[0])


def smoke(teleop):
    """Headset-free check: command +4 cm through the live action path."""
    start = teleop.tip()
    control = Clutch((start[0], start[1], start[2] + 0.04))
    for _ in range(100):
        if teleop.step(control):
            raise RuntimeError("Smoke episode reset before reaching the target")
    final = teleop.tip()
    print(f"start={start}, target={control.target}, measured={final}")
    error = math.dist(control.target, final)
    if not error < 0.01:
        raise RuntimeError(f"Missed the +4 cm target by {error:.3f} m")
    print("PASS: simulated robot responded to a Cartesian command.")


def live(teleop, name, serial, stack):
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene

    env = teleop.env
    server = viser.ViserServer(host="127.0.0.1", label=f"Quest 2 / {name}")
    stack.callback(server.stop)
    scene = MjlabViserScene(server, env.sim.mj_model, num_envs=1)
    scene.create_scene_gui(camera_distance=1.0, camera_azimuth=135.0, camera_elevation=30.0)
    status = server.gui.add_text("Quest 2", initial_value="Waiting for right controller", disabled=True)
    marker = server.scene.add_frame("/quest_target", axes_length=0.045, axes_radius=0.002)
    stream = stack.enter_context(QuestStream(serial))
    hint = "; index trigger closes the gripper" if teleop.robot.gripper else ""
    print(f"Wear the headset. Right grip moves {name}{hint}.", flush=True)
    control = Clutch(teleop.tip())
    while True:
        tick = time.monotonic()
        frame, generation = stream.sample()
        control.update(frame, generation, teleop.tip())
        if teleop.step(control):
            control = Clutch(teleop.tip())
        marker.position = control.target
        if frame is None:
            status.value = "Waiting for tracking"
        else:
            status.value = "Moving" if frame.grip else "Tracking / grip released"
        scene.update(env.sim.data)
        if scene.needs_update:
            scene.refresh_visualization()
        time.sleep(max(0.0, env.step_dt - (time.monotonic() - tick)))


def read(serial):
    with QuestStream(serial) as stream:
        while True:
            frame, _ = stream.sample()
            print(frame or "Waiting for right controller...", flush=True)
            time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=("yam", "g1"), default="yam")
    parser.add_argument("--serial")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--reader", action="store_true")
    args = parser.parse_args()
    if not args.smoke and not args.serial:
        parser.error("--serial is required for live input")
    if args.reader:
        return read(args.serial)

    import torch

    from octeleop.envs import ROBOTS

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with contextlib.ExitStack() as stack, torch.inference_mode():
        teleop = Teleop(ROBOTS[args.robot], device)
        stack.callback(teleop.env.close)
        if args.smoke:
            smoke(teleop)
        else:
            live(teleop, args.robot.upper(), args.serial, stack)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        main()
