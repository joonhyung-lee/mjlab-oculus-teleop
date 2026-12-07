"""PolyUMI: parts land on the right bodies, the trigger linkage stays closed while the fingers travel, and in mjlab the
gripper lifts the cube off the desk with the PolyTouch finger reading the squeeze. The model tests need the converted
model (python -m octeleop.polyumi GLB)."""

import importlib.util
import unittest

import numpy as np

from octeleop import polyumi


class GeometryTests(unittest.TestCase):
    def test_parts_to_bodies(self):
        cases = {
            "mirror": "left_finger",
            "mirror L": "base",
            "mirror L_1": "base",
            "Sensor_12": "left_finger",
            "side window 2": "left_finger",
            "soft_gripper_finger": "right_finger",
            "handle": "trigger",
            "GoPro Hero 12": "base",
        }
        for part, body in cases.items():
            self.assertEqual(polyumi.body_of(part), body, part)

    def test_linkage_fit(self):
        travel = np.linspace(-polyumi.OPEN, 0, 37)
        slide, angle = polyumi.linkage(travel)
        self.assertAlmostEqual(slide[-1], 0.0)
        self.assertLess(slide[0], -0.015)
        for i, exact, atol in ((0, slide, 2e-5), (1, angle, 1e-3)):
            fit = np.polynomial.polynomial.polyval(travel, polyumi.poly(lambda t, i=i: polyumi.linkage(t)[i]))
            np.testing.assert_allclose(fit, exact, atol=atol)


@unittest.skipUnless((polyumi.CACHE / "polyumi.xml").exists(), "needs the converted PolyUMI model")
class MechanismTests(unittest.TestCase):
    def test_closing_keeps_linkage_closed(self):
        import mujoco

        spec = polyumi.gripper_spec()
        spec.option.gravity = (0, 0, 0)
        grip = spec.add_actuator(name="grip", target="left_finger", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        grip.set_to_position(kp=200, kv=5)
        m = spec.compile()
        d = mujoco.MjData(m)
        q = {n: m.jnt_qposadr[m.joint(n).id] for n in ("left_finger", "right_finger", "trigger")}
        d.ctrl[0] = 0.01
        for _ in range(3000):
            mujoco.mj_step(m, d)
        self.assertAlmostEqual(d.qpos[q["left_finger"]], 0.01, delta=1e-3)
        self.assertAlmostEqual(d.qpos[q["right_finger"]], d.qpos[q["left_finger"]], delta=2e-4)
        self.assertLess(d.qpos[q["trigger"]], -0.01)
        for side, crank in (("left", 0.021), ("right", -0.021)):
            gear, link = m.body(f"gear_{side}").id, m.body(f"linkage_{side}").id
            pin = d.xpos[gear] + d.xmat[gear].reshape(3, 3) @ (crank, 0, 0)
            end = d.xpos[link] + d.xmat[link].reshape(3, 3) @ (0, -polyumi.LINK, 0)
            self.assertLess(np.linalg.norm(pin - end), 2e-4, side)

    def test_grasp_site_is_midway_between_the_faces(self):
        import mujoco

        from octeleop.tactile import SKIN, cast

        m = polyumi.gripper_spec().compile()
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        starts = np.array([(polyumi.GRASP[0], y, polyumi.GRASP[2]) for y in np.linspace(*polyumi.WINDOW_Y, 8)])
        left = cast(m, d, m.geom("left_finger_collision").id, starts, np.array([-1.0, 0, 0]))[0][:, 0] - SKIN
        right = cast(m, d, m.geom("right_finger_collision").id, starts, np.array([1.0, 0, 0]))[0][:, 0] + SKIN
        self.assertLess(abs(np.mean((left + right) / 2) - polyumi.GRASP[0]), 5e-4)


@unittest.skipUnless(
    (polyumi.CACHE / "polyumi.xml").exists() and importlib.util.find_spec("mjlab"), "needs the model and mjlab"
)
class GraspTests(unittest.TestCase):
    def test_lifts_cube_from_desk(self):
        import torch

        from octeleop.envs import ROBOTS
        from octeleop.quest import to_6d
        from octeleop.session import Teleop

        torch.set_grad_enabled(False)
        teleop = Teleop(ROBOTS["polyumi"], "cpu")
        self.addCleanup(teleop.env.close)
        x, y, z = teleop.probe()["cube_pos"]
        opening, rot6d = ROBOTS["polyumi"].opening, to_6d(teleop.tip_rot())
        for target, grip, steps in (((x, y, z + 0.12), opening, 60), ((x, y, z), opening, 60), ((x, y, z), 0.0, 40)):
            for _ in range(steps):
                teleop.step([*target, *rot6d, grip])
        maps = teleop.skin.maps()
        self.assertGreater(min(maps["left"].max(), maps["right"].max()), 0.5)
        for _ in range(80):
            teleop.step([x, y, z + 0.15, *rot6d, 0.0])
        state = teleop.probe()
        self.assertGreater(state["cube_pos"][2] - z, 0.12)
        self.assertEqual((state["contact.left"], state["contact.right"]), (1.0, 1.0))

    def test_tracks_a_45_degree_yaw(self):
        import torch

        from octeleop.envs import ROBOTS
        from octeleop.quest import to_6d
        from octeleop.session import Teleop

        torch.set_grad_enabled(False)
        teleop = Teleop(ROBOTS["polyumi"], "cpu")
        self.addCleanup(teleop.env.close)
        c = s = np.sqrt(0.5)
        start = teleop.tip_rot()
        for _ in range(100):
            target = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ start
            teleop.step([*teleop.tip(), *to_6d(target), ROBOTS["polyumi"].opening])
        np.testing.assert_allclose(teleop.tip_rot(), target, atol=0.01)


if __name__ == "__main__":
    unittest.main()
