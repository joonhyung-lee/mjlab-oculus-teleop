"""The tactile skin reads nothing in free space, lights up when the gripper closes on the cube, and stays lit while lifting."""

import importlib.util
import unittest

import numpy as np

from octeleop.tactile import COLS, ROWS, colorize, grid, heatmap


class GridTests(unittest.TestCase):
    def test_grid_and_colors(self):
        verts, faces = grid()
        self.assertEqual(verts.shape, (ROWS * COLS, 3))
        self.assertEqual(faces.max(), ROWS * COLS - 1)
        np.testing.assert_array_equal(colorize(np.array([0.0, 1.5, 9.0])), [[245, 245, 245], [25, 0, 30], [25, 0, 30]])
        img = heatmap(np.zeros((ROWS, COLS)), cell=10)
        self.assertEqual(img.shape, (ROWS * 10, COLS * 10, 3))
        self.assertEqual((img[10, 0, 0], img[11, 1, 0]), (171, 245))
        self.assertEqual(ROWS, COLS)


@unittest.skipUnless(importlib.util.find_spec("mjlab"), "needs mjlab")
class GraspTests(unittest.TestCase):
    def test_grasp_lights_the_pads(self):
        import torch

        from octeleop.envs import ROBOTS
        from octeleop.session import Teleop

        torch.set_grad_enabled(False)
        teleop = Teleop(ROBOTS["yam"], "cpu")
        self.addCleanup(teleop.env.close)
        m, d = teleop.env.sim.mj_model, teleop.env.sim.data
        cube = m.body("cube/cube").id
        cx, cy, rest = d.xpos[0, cube].tolist()
        control = teleop.clutch()

        def drive(target, opening, steps):
            control.target, control.opening = target, opening
            for _ in range(steps):
                teleop.step(teleop.human_action(control))
            return {side: float(depth.sum()) for side, depth in teleop.skin.maps().items()}

        drive((cx, cy, 0.135), 0.037, 60)
        free = drive((cx, cy, 0.045), 0.037, 60)  # open fingers around the cube
        squeezed = drive((cx, cy, 0.045), 0.0, 45)
        lifted = drive((cx, cy, 0.185), 0.0, 70)

        self.assertEqual(free, {"left": 0.0, "right": 0.0})
        self.assertGreater(squeezed["left"] + squeezed["right"], 1.0)
        self.assertGreater(float(d.xpos[0, cube, 2]) - rest, 0.10)
        self.assertGreater(lifted["left"] + lifted["right"], 1.0)
        points = teleop.skin.points()
        self.assertEqual(points["left"].shape, (ROWS * COLS, 3))
        # Taxels sit on the inner faces: the pads' taxel planes are closer together than the open finger bodies.
        self.assertLess(np.linalg.norm(points["left"].mean(0) - points["right"].mean(0)), 0.06)


if __name__ == "__main__":
    unittest.main()
