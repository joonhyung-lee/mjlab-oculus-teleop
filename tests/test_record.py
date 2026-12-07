"""End-to-end: scripted Quest frames drive the real env, the session loop writes a LeRobotDataset, and we read it back."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from octeleop.audit import ScriptedStream
from octeleop.quest import Frame, to_6d


def grip(z, **buttons):
    return Frame((0.0, z, 0.0), True, 0.0, **buttons)  # headset +y is world +z


def released(**buttons):
    return Frame((0.0, 0.0, 0.0), False, 0.0, **buttons)


class FakePolicy:
    def __init__(self, action):
        self.action, self.calls, self.resets = action, 0, 0

    def reset(self):
        self.resets += 1

    def __call__(self, obs):
        assert "observation.state" in obs
        self.calls += 1
        return list(self.action)


@unittest.skipUnless(importlib.util.find_spec("lerobot") and importlib.util.find_spec("mjlab"), "needs lerobot + mjlab")
class RecordTests(unittest.TestCase):
    def setUp(self):
        import torch

        torch.set_grad_enabled(False)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def session(self, robot, frames, cameras, policy=None):
        from octeleop.envs import ROBOTS
        from octeleop.record import Recorder
        from octeleop.session import Teleop, run

        teleop = Teleop(ROBOTS[robot], "cpu", cameras=cameras)
        self.addCleanup(teleop.env.close)
        root = Path(self.tmp.name, robot)
        recorder = Recorder(root, teleop, robot)
        actions = []
        run(
            teleop,
            ScriptedStream(frames),
            policy,
            recorder,
            on_step=lambda control, frame, human: actions.append(teleop.action[0].tolist()),
            steps=len(frames),
            realtime=False,
        )
        recorder.close()
        return root, actions

    def load(self, root):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        return LeRobotDataset(f"local/{root.name}", root=root, video_backend="pyav")  # torchcodec needs FFmpeg <= 7

    def test_teleop_episodes(self):
        # Episode 1: drive up 4 cm, A saves. Episode 2: B discards. Episode 3: 5 released frames, 10 driven, A saves.
        ep1 = [grip(0.002 * i) for i in range(20)] + [grip(0.04, a=True)]
        ep2 = [grip(-0.001 * i) for i in range(10)] + [grip(-0.01, b=True)]
        ep3 = [released()] * 5 + [grip(0.001 * i) for i in range(9)] + [grip(0.01, a=True)]
        root, _ = self.session("yam", ep1 + ep2 + ep3, cameras=True)

        info = json.loads((root / "meta" / "info.json").read_text())
        self.assertEqual((info["codebase_version"], info["fps"], info["robot_type"]), ("v3.0", 50, "yam"))
        self.assertEqual((info["total_episodes"], info["total_frames"]), (2, 21 + 15))

        ds = self.load(root)
        self.assertEqual(ds.meta.video_keys, ["observation.images.wrist", "observation.images.external"])
        lengths = [ds.meta.episodes[i]["length"] for i in range(2)]
        self.assertEqual(lengths, [21, 15])
        companions = sorted((root / "meta" / "replay").glob("episode_*.npz"))
        self.assertEqual([p.name for p in companions], ["episode_000000.npz", "episode_000001.npz"])
        with np.load(companions[1]) as replay:  # the discarded episode must not leak into the saved one
            self.assertEqual(replay["trace.ee_pos"].shape, (15 + 1, 3))
            np.testing.assert_allclose(replay["trace.ee_pos"][0], ds[21]["observation.ee_pos"].numpy(), atol=1e-6)

        rows = [ds[i] for i in range(len(ds))]
        flags = [float(r["complementary_info.is_intervention"]) for r in rows]
        self.assertEqual(flags, [1.0] * 21 + [0.0] * 5 + [1.0] * 10)
        self.assertEqual({r["task"] for r in rows}, {"Lift the cube."})
        self.assertEqual(rows[0]["observation.state"].shape, (8,))
        self.assertEqual(rows[0]["action"].shape, (10,))
        self.assertEqual(rows[0]["observation.ee_rot6d"].shape, (6,))
        self.assertEqual(rows[0]["action.joint"].shape, (8,))
        self.assertEqual(rows[0]["observation.tactile.left"].shape, (16, 16))
        self.assertEqual(rows[0]["observation.tactile.right"].shape, (16, 16))
        for key in ds.meta.video_keys:
            image = rows[0][key]
            self.assertEqual(tuple(image.shape), (3, 240, 320))
            self.assertGreater(float(image.std()), 0.02, f"{key} looks blank")

        # Each frame stores the observation before the step and the action applied in it, so the
        # last action of episode 1 is the clutch target 4 cm above the anchor (headset +y = world +z).
        start = rows[0]["observation.ee_pos"].numpy()
        target = rows[20]["action"].numpy()[:3]
        np.testing.assert_allclose(target - start, [0, 0, 0.04], atol=1e-5)
        # The arm trails a 4 cm / 0.4 s ramp but must follow it upward.
        rise = [float(rows[i]["observation.ee_pos"][2] - start[2]) for i in (5, 10, 15, 20)]
        self.assertEqual(rise, sorted(rise))
        self.assertGreater(rise[-1], 0.01)
        # Episode 3 starts from a fresh reset, not from where episode 2 was discarded.
        np.testing.assert_allclose(rows[21]["observation.ee_pos"].numpy(), start, atol=2e-3)

    def test_hg_dagger(self):
        # Policy acts while the grip is released; holding the grip hands control to the human.
        frames = [released()] * 10 + [grip(0.001 * i) for i in range(10)] + [released()] * 9 + [released(a=True)]
        from octeleop.envs import ROBOTS
        from octeleop.session import Teleop

        probe = Teleop(ROBOTS["g1"], "cpu")
        start, rot6d = probe.tip(), to_6d(probe.tip_rot())
        probe.env.close()
        policy = FakePolicy((start[0], start[1], start[2] + 0.03, *rot6d))
        root, sent = self.session("g1", frames, cameras=False, policy=policy)

        rows = [self.load(root)[i] for i in range(30)]
        flags = [float(r["complementary_info.is_intervention"]) for r in rows]
        self.assertEqual(flags, [0.0] * 10 + [1.0] * 10 + [0.0] * 10)
        self.assertEqual(policy.calls, 20)
        self.assertEqual(policy.resets, 3)  # session start, human hands back, A resets the episode
        for i, row in enumerate(rows):
            np.testing.assert_allclose(row["action"].numpy()[:3], sent[i][:3], atol=1e-6)
            if not flags[i]:
                np.testing.assert_allclose(row["action"].numpy(), policy.action, atol=1e-6)
        # The human takes over where the policy left the palm, not where the clutch last latched.
        np.testing.assert_allclose(sent[10][:3], rows[10]["observation.ee_pos"].numpy(), atol=1e-5)
        self.assertEqual(rows[0]["action"].shape, (9,))
        self.assertNotIn("observation.tactile.left", rows[0])  # G1's stock hand has no skin


if __name__ == "__main__":
    unittest.main()
