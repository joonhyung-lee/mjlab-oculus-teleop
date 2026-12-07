"""Write teleop sessions as a LeRobotDataset v3.0 (lerobot >= 0.4), plus a replay companion per episode."""

import json

import numpy as np

from octeleop.envs import IMAGE_SIZE
from octeleop.tactile import COLS, ROWS

ROT6D = ["r00", "r10", "r20", "r01", "r11", "r21"]


def features(teleop):
    """Feature schema: joint state, end-effector position, tactile pads, Cartesian and joint actions, intervention flag,
    cameras."""
    joints = list(teleop.entity.joint_names)
    xyz = ["x", "y", "z"]
    pose = [*xyz, *ROT6D]
    action = [*pose, "gripper"] if teleop.robot.gripper else pose
    out = {
        "observation.state": {"dtype": "float32", "shape": (len(joints),), "names": joints},
        "observation.ee_pos": {"dtype": "float32", "shape": (3,), "names": xyz},
        "observation.ee_rot6d": {"dtype": "float32", "shape": (6,), "names": ROT6D},
        "action": {"dtype": "float32", "shape": (len(action),), "names": action},
        "action.joint": {"dtype": "float32", "shape": (len(joints),), "names": joints},
        "complementary_info.is_intervention": {"dtype": "float32", "shape": (1,), "names": None},
    }
    for side in teleop.robot.pads:
        out[f"observation.tactile.{side}"] = {"dtype": "float32", "shape": (ROWS, COLS), "names": ["rows", "cols"]}
    if teleop.cameras:
        for name in ("wrist", "external"):
            out[f"observation.images.{name}"] = {
                "dtype": "video",
                "shape": (*IMAGE_SIZE, 3),
                "names": ["height", "width", "channels"],
            }
    return out


class Recorder:
    """Buffers frames; save() commits an episode, discard() drops it, close() finalizes the parquet footers."""

    def __init__(self, root, teleop, robot_type, vcodec="libsvtav1"):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self.teleop, self.task, self.trace = teleop, teleop.robot.task, []
        self.dataset = LeRobotDataset.create(
            repo_id=f"local/{root.name}",
            fps=round(1 / teleop.env.step_dt),
            features=features(teleop),
            root=root,
            robot_type=robot_type,
            vcodec=vcodec,
        )
        self.saved = 0
        self.replay = root / "meta" / "replay"
        self.replay.mkdir()
        (self.replay / "info.json").write_text(json.dumps(replay_info(teleop, robot_type), indent=2) + "\n")

    def add(self, obs, action, human, joint_target, state):
        self.trace.append(state)
        self.dataset.add_frame(
            {
                **obs,
                "action": np.asarray(action, dtype=np.float32),
                "action.joint": joint_target,
                "complementary_info.is_intervention": np.array([float(human)], dtype=np.float32),
                "task": self.task,
            }
        )

    def frames(self):
        buffer = self.dataset.episode_buffer
        return buffer["size"] if buffer else 0

    def save(self):
        if self.frames():
            index = self.dataset.num_episodes
            self.dataset.save_episode()
            trace = {key: np.stack([s[key] for s in [*self.trace, self.teleop.probe()]]) for key in self.trace[0]}
            np.savez(
                self.replay / f"episode_{index:06d}.npz",
                **{f"init.{k}": v for k, v in self.teleop.start.items()},
                **{f"trace.{k}": v for k, v in trace.items()},
            )
            self.trace = []
            self.saved += 1
            print(f"Saved episode {self.saved}.", flush=True)

    def discard(self, reason):
        if self.frames():
            print(f"Discarded {self.frames()} frames ({reason}).", flush=True)
            self.dataset.clear_episode_buffer()
        self.trace = []

    def close(self):
        self.discard("session ended")
        self.dataset.finalize()


def replay_info(teleop, robot_type):
    """What `action` means and how fast it ran: everything replay needs besides the episode arrays."""
    env = teleop.env
    ik = next(term for term in env.cfg.actions.values() if hasattr(term, "damping"))
    return {
        "robot": robot_type,
        "fps": round(1 / env.step_dt),
        "step_dt": env.step_dt,
        "decimation": env.cfg.decimation,
        "timestep": env.cfg.sim.mujoco.timestep,
        "action": ACTION,
        "ik": {key: getattr(ik, key) for key in ("damping", "max_dq", "joint_limit_weight")},
        "init": "init.* = MuJoCo qpos, qvel, qacc_warmstart, ctrl and geom_friction just before frame 0",
        "trace": "trace.*[t] = achieved state before frame t's action; trace.*[T] = state after the last action",
    }


ACTION = {
    "x, y, z": "commanded grasp-site position in the world frame, meters; tracked by damped least-squares IK",
    "r00..r21": "commanded grasp-site orientation as the 6D representation (Zhou et al. 2019): the first two "
    "columns of its world rotation matrix, column-major; Gram-Schmidt recovers the matrix",
    "gripper": "commanded left-finger slide position, meters (0 closed; YAM 0.037, PolyUMI 0.0274 open)",
    "timing": "frame t pairs observation.* sampled before step t with the action held for all of step t "
    "(decimation physics substeps, step_dt seconds); its effect first shows in frame t+1",
    "achieved": "observation.ee_pos and observation.state are achieved states; action is a command, never a reading",
}
