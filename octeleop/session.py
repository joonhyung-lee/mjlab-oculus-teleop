"""One teleop session: env, Quest clutch, optional policy (HG-DAgger), optional LeRobot recorder."""

import itertools
import time

from octeleop.quest import Clutch, from_6d, to_6d

STATE = ("qpos", "qvel", "qacc_warmstart", "ctrl")


class Teleop:
    """The env plus the observation and action paths shared by smoke, live, and recorded sessions."""

    def __init__(self, robot, device, cameras=False):
        import torch

        from octeleop.envs import make_env, reset

        self.robot, self.cameras = robot, cameras
        self.env = make_env(robot, device, cameras)
        reset(self.env, seed=7)
        self.entity = self.env.scene["robot"]
        self.site = self.env.sim.mj_model.site(f"robot/{robot.site}").id
        self.action = torch.zeros((1, 8 if robot.gripper else 7), device=device)
        self.skin = None
        if robot.pads:
            from octeleop.tactile import Skin

            pads = {side: f"robot/{pad}" for side, pad in robot.pads.items()}
            self.skin = Skin(self.env.sim.mj_model, self.env.sim.data, pads)
        self.start = self.snapshot()

    def tip(self):
        return self.env.sim.data.site_xpos[0, self.site].tolist()

    def tip_rot(self):
        return self.env.sim.data.site_xmat[0, self.site].cpu().numpy().reshape(3, 3).copy()

    def clutch(self):
        return Clutch(self.tip(), self.tip_rot(), self.robot.opening)

    def reset(self):
        from octeleop.envs import reset

        reset(self.env)
        self.start = self.snapshot()

    def snapshot(self):
        """Everything replay needs to rebuild this instant: MuJoCo state plus the startup-randomized friction."""
        sim = self.env.sim
        out = {key: getattr(sim.data, key)[0].cpu().numpy().copy() for key in STATE}
        out["geom_friction"] = sim.model.geom_friction[0].cpu().numpy().copy()
        return out

    def restore(self, snapshot):
        sim = self.env.sim
        for key in STATE:
            getattr(sim.data, key)[0] = getattr(sim.data, key).new_tensor(snapshot[key])
        sim.model.geom_friction[0] = sim.model.geom_friction.new_tensor(snapshot["geom_friction"])
        sim.forward()

    def probe(self):
        """Achieved state for the replay audit: tip, left-finger opening, finger-cube contact, cube position, qpos."""
        import numpy as np

        sim = self.env.sim
        out = {
            "ee_pos": np.asarray(self.tip()),
            "ee_rot6d": to_6d(self.tip_rot()),
            "qpos": sim.data.qpos[0].cpu().numpy().copy(),
        }
        if self.robot.gripper:
            out["gripper"] = self.entity.data.joint_pos[0, self.entity.joint_names.index("left_finger")].item()
        for side in self.robot.fingers:
            contact = self.env.scene[f"{side}_contact"].data
            out[f"contact.{side}"] = float(contact.found[0, 0] > 0)
            out[f"force.{side}"] = contact.force[0, 0].norm().item()
        if "cube" in self.env.scene.entities:
            out["cube_pos"] = self.env.scene["cube"].data.root_link_pos_w[0].cpu().numpy().copy()
        return out

    def human_action(self, control):
        """[x, y, z, 6D rotation, (gripper)]: the dataset's action layout."""
        pose = [*control.target, *to_6d(control.rotation)]
        return [*pose, control.opening] if self.robot.gripper else pose

    def observe(self):
        """LeRobot-keyed numpy observation of the current state."""
        import numpy as np

        obs = {
            "observation.state": self.entity.data.joint_pos[0].cpu().numpy().astype(np.float32),
            "observation.ee_pos": np.asarray(self.tip(), dtype=np.float32),
            "observation.ee_rot6d": to_6d(self.tip_rot()).astype(np.float32),
        }
        if self.skin:
            for side, depth in self.skin.maps().items():
                obs[f"observation.tactile.{side}"] = depth
        if self.cameras:
            for name in ("wrist", "external"):
                obs[f"observation.images.{name}"] = self.env.scene[name].data.rgb[0].cpu().numpy()
        return obs

    def joint_target(self):
        import numpy as np

        return self.entity.data.joint_pos_target[0].cpu().numpy().astype(np.float32)

    def step(self, action):
        """Apply one dataset-layout action; the IK takes the rotation as a wxyz quaternion. True if the episode ended."""
        import mujoco
        import numpy as np

        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, from_6d(action[3:9]).ravel())
        self.action[0] = self.action.new_tensor([*action[:3], *quat, *action[9:]])
        _, _, terminated, truncated, _ = self.env.step(self.action)
        return bool(terminated[0] | truncated[0])


class Policy:
    """A LeRobot pretrained policy (e.g. ACT) with its saved pre/post processors."""

    def __init__(self, path, device, robot, robot_type):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path, cfg.device = path, device
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
        )
        self.device, self.task, self.robot_type = torch.device(device), robot.task, robot_type

    def reset(self):
        """Drop queued action chunks, e.g. after a human intervention."""
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def __call__(self, obs):
        from lerobot.utils.control_utils import predict_action

        action = predict_action(obs, self.policy, self.device, self.pre, self.post, False, self.task, self.robot_type)
        return action.reshape(-1).tolist()  # lerobot 0.4.4 keeps the batch dim despite its docstring


def run(teleop, stream, policy=None, recorder=None, on_step=None, steps=None, realtime=True):
    """Control loop. Grip held = human drives through the clutch; otherwise the policy acts (HG-DAgger)
    or the last target holds. Quest A saves the episode, B discards it; both reset the env."""
    control = teleop.clutch()
    human_before = pressed = False
    if policy:
        policy.reset()
    for _ in itertools.count() if steps is None else range(steps):
        tick = time.monotonic()
        frame, generation = stream.sample()
        human = frame is not None and frame.grip
        control.update(frame, generation, teleop.tip(), teleop.tip_rot())
        if policy and human_before and not human:
            policy.reset()
        human_before = human

        obs = teleop.observe()
        state = teleop.probe() if recorder else None
        action = policy(obs) if policy and not human else teleop.human_action(control)
        ended = teleop.step(action)
        if recorder:
            recorder.add(obs, action, human, teleop.joint_target(), state)

        # Edge-trigger A/B so one press is one episode boundary.
        button = frame is not None and (frame.a or frame.b)
        save, discard = button and not pressed and frame.a, button and not pressed and frame.b
        pressed = button
        if ended or save or discard:
            if recorder:
                recorder.save() if save else recorder.discard("env reset" if ended else "B pressed")
            teleop.reset()
            control = teleop.clutch()
            if policy:
                policy.reset()
        if on_step:
            on_step(control, frame, human)
        if realtime:
            time.sleep(max(0.0, teleop.env.step_dt - (time.monotonic() - tick)))
