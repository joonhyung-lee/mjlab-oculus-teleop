"""Position teleoperation in the stock single-arm YAM cube environment."""

import argparse
import contextlib
import math
import time

from quest import Clutch, QuestStream


def build_env(device):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.envs.mdp.actions import DifferentialIKActionCfg, JointPositionActionCfg
    from mjlab.tasks.manipulation.config.yam.env_cfgs import yam_lift_cube_env_cfg

    cfg = yam_lift_cube_env_cfg(play=True)
    cfg.scene.num_envs = 1
    # The lift command also respawns the cube. Keep it in place until reset.
    cfg.commands["lift_height"].resampling_time_range = (cfg.episode_length_s,) * 2
    robot = cfg.scene.entities["robot"]
    make_robot = robot.spec_fn

    def gravity_compensated_arm():
        # This Cartesian servo commands joint positions. Balance the arm weight
        # so static gravity torque does not become a large wrist tracking error.
        spec = make_robot()
        for body in spec.bodies:
            if body.name != "world":
                body.gravcomp = 1.0
        return spec

    robot.spec_fn = gravity_compensated_arm
    cfg.actions = {
        "hand": DifferentialIKActionCfg(
            entity_name="robot",
            actuator_names=("joint.*",),
            frame_type="site",
            frame_name="grasp_site",
            use_relative_mode=False,
            orientation_weight=0.0,
            damping=0.05,
            max_dq=0.12,
            joint_limit_weight=0.1,
        ),
        "gripper": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=("left_finger",),
            use_default_offset=False,
            scale=1.0,
        ),
    }
    return ManagerBasedRlEnv(cfg, device=device)


def simulate(args):
    import torch

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with contextlib.ExitStack() as stack, torch.inference_mode():
        env = build_env(device)
        stack.callback(env.close)
        env.reset(seed=7)
        site = env.sim.mj_model.site("robot/grasp_site").id

        def tip():
            return env.sim.data.site_xpos[0, site].tolist()

        start = tip()
        control = Clutch(start)
        action = torch.zeros((1, 4), device=device)
        if args.smoke:
            # Exercise the same four action channels and physics step as live input.
            goal = (start[0], start[1], start[2] + 0.04)
            action[0] = torch.tensor((*goal, control.opening), device=device)
            for _ in range(100):
                _, _, terminated, truncated, _ = env.step(action)
                if bool(terminated[0] | truncated[0]):
                    raise RuntimeError("Smoke episode reset before reaching the target")
            final = tip()
            print(f"start={start}, target={goal}, measured={final}")
            error = math.dist(goal, final)
            if not error < 0.01:
                raise RuntimeError(f"YAM missed the +4 cm target by {error:.3f} m")
            print("PASS: simulated YAM responded to a Cartesian command.")
            return

        import viser
        from mjlab.viewer.viser.scene import MjlabViserScene

        server = viser.ViserServer(host="127.0.0.1", label="Quest 2 / YAM")
        stack.callback(server.stop)
        scene = MjlabViserScene(server, env.sim.mj_model, num_envs=1)
        scene.create_scene_gui(
            camera_distance=1.0, camera_azimuth=135.0, camera_elevation=30.0
        )
        status = server.gui.add_text(
            "Quest 2", initial_value="Waiting for right controller", disabled=True
        )
        target = server.scene.add_frame(
            "/quest_target", axes_length=0.045, axes_radius=0.002
        )
        stream = stack.enter_context(QuestStream(args.serial))
        print(
            "Wear the headset. Right grip moves YAM; index trigger closes the gripper.",
            flush=True,
        )
        while True:
            tick = time.monotonic()
            frame, generation = stream.sample()
            control.update(frame, generation, tip())
            action[0] = torch.tensor((*control.target, control.opening), device=device)
            _, _, terminated, truncated, _ = env.step(action)
            if bool(terminated[0] | truncated[0]):
                control = Clutch(tip())
            target.position = control.target
            status.value = (
                "Waiting for tracking"
                if frame is None
                else "Moving"
                if frame.grip
                else "Tracking / grip released"
            )
            scene.update(env.sim.data)
            if scene.needs_update:
                scene.refresh_visualization()
            time.sleep(max(0.0, env.step_dt - (time.monotonic() - tick)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--reader", action="store_true")
    args = parser.parse_args()
    if not args.smoke and not args.serial:
        parser.error("--serial is required for live input")
    if args.reader:
        with QuestStream(args.serial) as stream:
            while True:
                frame, _ = stream.sample()
                print(frame if frame else "Waiting for right controller...", flush=True)
                time.sleep(0.25)
    else:
        simulate(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
