"""CPU MuJoCo simulation of the two ALOHA arms and OCBench cubes."""

from pathlib import Path

import mujoco as mj
import numpy as np

SIDES = ("left", "right")
JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
TABLE_HEIGHT = 0.02


class Arm:
    def __init__(self, model, side):
        self.model = model
        self.site = model.site(f"{side}/gripper").id
        self.joints = [model.joint(f"{side}/{name}").id for name in JOINTS]
        self.qpos = model.jnt_qposadr[self.joints]
        self.dofs = model.jnt_dofadr[self.joints]
        self.actuators = [model.actuator(f"{side}/{name}").id for name in JOINTS]
        self.finger = model.actuator(f"{side}/gripper").id
        self.fingers = [model.joint(f"{side}/{name}_finger").qposadr[0] for name in SIDES]
        self.lower, self.upper = model.jnt_range[self.joints].T
        self.sign = 1 if side == "left" else -1
        self.rotation = np.array([[0.0, 0.0, self.sign], [0.0, self.sign, 0.0], [-1.0, 0.0, 0.0]])
        self.origin = None
        self.clutch = None
        self.jac_pos = np.empty((3, model.nv))
        self.jac_rot = np.empty_like(self.jac_pos)

    def solve(self, work, xyz, iterations):
        for _ in range(iterations):
            mj.mj_kinematics(self.model, work)
            mj.mj_comPos(self.model, work)
            position_error = xyz - work.site_xpos[self.site]
            orientation = work.site_xmat[self.site].reshape(3, 3)
            rotation_error = np.cross(orientation.T, self.rotation.T).sum(axis=0) * 0.5
            if np.linalg.norm(position_error) < 0.0003 and np.linalg.norm(rotation_error) < 0.005:
                break
            mj.mj_jacSite(self.model, work, self.jac_pos, self.jac_rot, self.site)
            jac = np.vstack((self.jac_pos[:, self.dofs], 0.3 * self.jac_rot[:, self.dofs]))
            error = np.r_[position_error, 0.3 * rotation_error]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.0025 * np.eye(6), error)
            work.qpos[self.qpos] = np.clip(work.qpos[self.qpos] + np.clip(delta, -0.12, 0.12), self.lower, self.upper)
        return work.qpos[self.qpos]

    def reset(self, data):
        self.position = data.site_xpos[self.site].copy()
        self.joint_target = data.qpos[self.qpos].copy()
        self.origin = None
        self.clutch = None

    def update(self, data, work, hand):
        if hand is None:
            self.origin = None
            return
        low, high = self.model.actuator_ctrlrange[self.finger]
        data.ctrl[self.finger] = high + (low - high) * hand.trigger
        if not hand.grip:
            self.origin = None
            return
        if self.origin is None or hand.clutch != self.clutch:
            self.origin = np.array(hand.xyz)
            self.anchor = data.site_xpos[self.site].copy()
            self.clutch = hand.clutch
        dx, dy, dz = np.array(hand.xyz) - self.origin
        xmin, xmax = (-0.35, 0.15) if self.sign == 1 else (-0.15, 0.35)
        target = np.clip(self.anchor + np.array([dx, -dz, dy]), [xmin, -0.25, TABLE_HEIGHT + 0.001], [xmax, 0.28, 0.48])
        if np.linalg.norm(target - self.position) > 0.0002:
            self.position = target
            work.qpos[self.qpos] = self.joint_target
            self.joint_target = self.solve(work, target, 12)

    def drive(self, data, dt):
        current = data.ctrl[self.actuators]
        data.ctrl[self.actuators] = current + np.clip(self.joint_target - current, -3 * dt, 3 * dt)


class Tabletop:
    rate = 100

    def __init__(self):
        scene = Path(__file__).with_name("assets") / "aloha" / "stacking.xml"
        self.model = mj.MjModel.from_xml_path(str(scene))
        self.model.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_AUTORESET)
        for index in range(1, self.model.nbody):
            if self.model.body(index).name.startswith(("left/", "right/")):
                self.model.body_gravcomp[index] = 1
        self.data = mj.MjData(self.model)
        self.work = mj.MjData(self.model)
        self.arms = [Arm(self.model, side) for side in SIDES]
        self.home = self.data.qpos.copy()
        self.work.qpos[:] = self.home
        for arm in self.arms:
            self.work.qpos[arm.qpos] = self.model.key("neutral_pose").qpos[arm.qpos]
            self.work.qpos[arm.fingers] = self.model.actuator_ctrlrange[arm.finger, 1]
            home_xyz = [-0.19 * arm.sign, -0.10, 0.21]
            arm.solve(self.work, home_xyz, 110)
        self.home = self.work.qpos.copy()
        self.reset()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.home
        for arm in self.arms:
            self.data.ctrl[arm.actuators] = self.data.qpos[arm.qpos]
            self.data.ctrl[arm.finger] = self.model.actuator_ctrlrange[arm.finger, 1]
        mj.mj_forward(self.model, self.data)
        self.work.qpos[:] = self.home
        for arm in self.arms:
            arm.reset(self.data)

    def step(self, hands):
        for arm, hand in zip(self.arms, hands, strict=True):
            arm.update(self.data, self.work, hand)
            arm.drive(self.data, 1 / self.rate)
        mj.mj_step(self.model, self.data, nstep=round(1 / (self.rate * self.model.opt.timestep)))
