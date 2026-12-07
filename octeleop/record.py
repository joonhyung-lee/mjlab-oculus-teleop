"""Write teleop sessions as a LeRobotDataset v3.0 (lerobot >= 0.4)."""

import numpy as np

from octeleop.envs import IMAGE_SIZE
from octeleop.tactile import COLS, ROWS


def features(teleop):
    """Feature schema: joint state, end-effector position, tactile pads, Cartesian and joint actions, intervention flag,
    cameras."""
    joints = list(teleop.entity.joint_names)
    xyz = ["x", "y", "z"]
    action = [*xyz, "gripper"] if teleop.robot.gripper else xyz
    out = {
        "observation.state": {"dtype": "float32", "shape": (len(joints),), "names": joints},
        "observation.ee_pos": {"dtype": "float32", "shape": (3,), "names": xyz},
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

        self.task = teleop.robot.task
        self.dataset = LeRobotDataset.create(
            repo_id=f"local/{root.name}",
            fps=round(1 / teleop.env.step_dt),
            features=features(teleop),
            root=root,
            robot_type=robot_type,
            vcodec=vcodec,
        )
        self.saved = 0

    def add(self, obs, action, human, joint_target):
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
            self.dataset.save_episode()
            self.saved += 1
            print(f"Saved episode {self.saved}.", flush=True)

    def discard(self, reason):
        if self.frames():
            print(f"Discarded {self.frames()} frames ({reason}).", flush=True)
            self.dataset.clear_episode_buffer()

    def close(self):
        self.discard("session ended")
        self.dataset.finalize()
