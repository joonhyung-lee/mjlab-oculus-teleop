"""Two official specialist grippers on the desk: the scripted demo places the cube on the tape and lifts the tube, and
the fingertip maps light up where the objects press."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("specialist_description"), "needs specialist_description")
class TabletopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from octeleop.tabletop import Tabletop, bimanual_demo

        cls.timestamp, cls.state = bimanual_demo()
        cls.scene = t = Tabletop(cls.state[0])
        cls.carry_maps, cls.peak = None, 0.0
        for row in cls.state:
            t.step(row)
            cube = t.object_poses()["cube"][2]
            if cube > cls.peak:
                cls.peak, cls.carry_maps = cube, t.maps()
        for _ in range(100):
            t.step(cls.state[-1])

    def test_cube_carried_onto_tape(self):
        from octeleop.tabletop import TAPE, TOP

        cube = self.scene.object_poses()["cube"]
        self.assertGreater(self.peak - TOP, 0.1)
        self.assertLess(np.abs(cube[:2] - TAPE).max(), 0.023)
        self.assertAlmostEqual(cube[2], TOP + 0.015, delta=0.003)

    def test_hands_stay_upright_from_the_first_row(self):
        from octeleop.tabletop import Tabletop

        t = Tabletop(self.state[0])
        for row in self.state[:200]:
            t.step(row)
            for tag, mocap in zip(t.tag, t.mocap):
                self.assertGreater(abs(np.dot(t.data.xquat[tag], t.data.mocap_quat[mocap])), np.cos(np.radians(5) / 2))

    def test_tube_stays_lifted(self):
        from octeleop.tabletop import TOP

        self.assertGreater(self.scene.object_poses()["tube"][2] - TOP - 0.05, 0.08)

    def test_carry_presses_both_right_tips_only_on_tape(self):
        for finger in ("left", "right"):
            depth = self.carry_maps[f"right.{finger}"]
            self.assertGreater(depth.max(), 0.1)
            self.assertEqual(depth[~self.scene.masks[finger]].max(), 0.0)

    def test_taxels_in_grid_order(self):
        for key, points in self.scene.skin.points().items():
            finger = self.scene.model.body(self.scene.patches[key].replace("_tip", "_finger")).id
            rot = self.scene.data.xmat[finger].reshape(3, 3)
            local = ((points - self.scene.data.xpos[finger]) @ rot).reshape(16, 16, 3)
            self.assertTrue((np.diff(local[..., 0], axis=1) > 0).all(), key)
            self.assertTrue((np.diff(local[..., 2], axis=0) > 0).all(), key)

    def test_episode_round_trip(self):
        from octeleop.tabletop import load_episode, save_episode

        with tempfile.TemporaryDirectory() as tmp:
            path = save_episode(Path(tmp) / "ep.npz", self.timestamp, self.state, {"task": "demo"})
            timestamp, setpoint, meta = load_episode(path)
        np.testing.assert_allclose(setpoint, self.state)
        np.testing.assert_allclose(timestamp, self.timestamp)
        self.assertEqual(meta, {"task": "demo"})
        self.assertEqual(setpoint.shape[1:], (2, 8))


if __name__ == "__main__":
    unittest.main()
