"""Tabletop scene for handheld-gripper demonstrations, built from the grippers' official descriptions.

Two `specialist_handheld` grippers (github.com/specialist-ai/specialist_description, MIT) are welded to mocap bodies,
the way a person's hands carry them. Each fingertip's grip tape carries a 16 x 16 tactile patch, ray-cast onto the curved tape.
The room is specialist_sim's: desk top at 0.70 m, 0.6 x 1.2 m, operator at -x facing +x, left hand at +y, and a hand's
state is [base-tag position, wxyz, openness (rad)]. A specialist_sim episode therefore replays without any offset.
OPENNESS, PHYSICS_DT, the contact settings, FINGER and TAPE are specialist_sim's; TIP_X, TIP_Z bound the grip tape in
the finger frame; DOWN turns the gripper's approach axis (+x) to world -z.
"""

import json
from pathlib import Path

import numpy as np

from octeleop.tactile import COLS, ROWS, add_patch, cast

TOP, DESK, THICKNESS = 0.70, (0.60, 1.20), 0.025
HANDS, FINGERS = ("left", "right"), ("left", "right")
OPENNESS = (-0.1518, 0.6981)
PHYSICS_DT, ROW_DT = 1 / 1200, 0.01
IMPRATIO, SOLREF, SOLIMP = 100.0, (0.002, 1.0), (0.95, 0.99, 0.001, 0.5, 2.0)
FINGER = (567.5, 7.23)
WELD = (0.01, 1.0)
TIP_X, TIP_Z = (0.03, 0.104), (-0.0185, -0.0015)
DOWN = (0.70710678, 0.0, 0.70710678, 0.0)
OBJECTS = {
    "cube": ("box", (0.015, 0.015, 0.015), (0.06, -0.14), (0.85, 0.22, 0.2, 1)),
    "tube": ("cylinder", (0.016, 0.05, 0), (0.06, 0.15), (0.2, 0.45, 0.85, 1)),
}
TAPE = (0.0, -0.02)


def tip_patch(model, data, finger):
    """Taxels (ROWS*COLS, 3) in the finger frame, SKIN outside the grip tape, and a (ROWS, COLS) mask of the taxels
    that landed on tape (the tip is rounded, so its corners have none)."""
    sign = 1 if finger == "left" else -1
    body = model.body(f"{finger}_finger").id
    rot, origin = data.xmat[body].reshape(3, 3), data.xpos[body]
    local = [(x, -sign * 0.02, z) for z in np.linspace(*TIP_Z, ROWS) for x in np.linspace(*TIP_X, COLS)]
    tape = model.geom(f"{finger}_tip_grip_tape").id
    verts, hits = cast(model, data, tape, origin + np.array(local) @ rot.T, rot @ (0.0, sign, 0.0))
    return (verts - origin) @ rot, hits.reshape(ROWS, COLS)


def gripper_spec():
    """The official specialist_handheld MJCF plus a tactile patch per fingertip and a wrist camera on the lens."""
    import mujoco
    from specialist_description import get_mjcf_path

    spec = mujoco.MjSpec.from_file(str(get_mjcf_path("specialist_handheld")))
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    masks = {}
    for finger in FINGERS:
        verts, masks[finger] = tip_patch(model, data, finger)
        add_patch(spec, spec.body(f"{finger}_finger"), f"{finger}_tip", verts)
    spec.body("camera").add_camera(name="wrist", xyaxes=(0, -1, 0, 0, 0, 1), fovy=100)
    return spec, masks


def add_desk(body):
    """specialist_sim's desk: a 0.6 x 1.2 m top at TOP on four legs that do not collide."""
    import mujoco

    body.add_geom(
        name="desk",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(DESK[0] / 2, DESK[1] / 2, THICKNESS / 2),
        pos=(0, 0, TOP - THICKNESS / 2),
        rgba=(0.84, 0.76, 0.64, 1),
    )
    for x in (-1, 1):
        for y in (-1, 1):
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(0.02, 0.02, (TOP - THICKNESS) / 2),
                pos=(x * (DESK[0] / 2 - 0.05), y * (DESK[1] / 2 - 0.05), (TOP - THICKNESS) / 2),
                rgba=(0.3, 0.3, 0.32, 1),
                contype=0,
                conaffinity=0,
            )


def build():
    """Desk, objects and both hands. Returns (spec, tactile masks by finger). A hand is welded to its mocap setpoint, not
    its child: a mocap child has no velocity, and friction acts on velocity, so a squeezed object would stay behind."""
    import mujoco

    spec = mujoco.MjSpec()
    spec.option.timestep = PHYSICS_DT
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.impratio = IMPRATIO
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = (0.35,) * 3, (0.5,) * 3
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=(0.93, 0.95, 0.98),
        rgb2=(0.76, 0.81, 0.89),
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="floor",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=(0.62, 0.62, 0.64),
        rgb2=(0.57, 0.57, 0.59),
        width=300,
        height=300,
    )
    spec.add_material(name="floor", textures=["", "floor"], texrepeat=(8, 8), texuniform=True)
    world = spec.worldbody
    world.add_light(
        pos=(-0.3, -0.3, 2.2),
        dir=(0.15, 0.15, -1),
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=(0.6,) * 3,
        castshadow=True,
    )
    world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05), material="floor")
    add_desk(world)
    world.add_geom(
        name="tape",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.013, 0.013, 0.0002),
        pos=(*TAPE, TOP + 0.0002),
        rgba=(0.95, 0.8, 0.15, 1),
        contype=0,
        conaffinity=0,
    )
    for name, (kind, size, (x, y), rgba) in OBJECTS.items():
        half_height = size[1] if kind == "cylinder" else size[2]
        body = world.add_body(name=name, pos=(x, y, TOP + half_height + 5e-4))
        body.add_freejoint(name=name)
        body.add_geom(
            name=name,
            type=getattr(mujoco.mjtGeom, f"mjGEOM_{kind.upper()}"),
            size=size,
            rgba=rgba,
            mass=0.03,
            condim=4,
            friction=(1.0, 0.01, 0.001),
        )
    masks = None
    for hand, y in zip(HANDS, (0.16, -0.16)):
        pose = {"pos": (0.0, y, TOP + 0.18), "quat": DOWN}
        world.add_body(name=f"{hand}_hand", mocap=True, **pose)
        gripper, masks = gripper_spec()
        base = world.add_frame(**pose).attach_body(gripper.body("base"), f"{hand}/", "")
        base.add_freejoint(name=f"{hand}/free")
        for body in [base, *base.find_all(mujoco.mjtObj.mjOBJ_BODY)]:
            body.gravcomp = 1
        spec.add_equality(
            type=mujoco.mjtEq.mjEQ_WELD,
            name1=f"{hand}_hand",
            name2=f"{hand}/base",
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            solref=WELD,
            data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
        )
        grip = spec.add_actuator(name=f"{hand}/grip", target=f"{hand}/right_finger", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        grip.set_to_position(kp=FINGER[0], kv=FINGER[1])
    return spec, masks


class Tabletop:
    """The compiled scene: hands follow specialist-format states; read tactile, contact, objects and wrist images."""

    def __init__(self, start=None):
        import mujoco

        from octeleop.tactile import Skin

        spec, self.masks = build()
        self.model = m = spec.compile()
        colliding = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        m.geom_solref[colliding], m.geom_solimp[colliding] = SOLREF, SOLIMP
        m.geom_priority[m.geom_condim == 4] = 1
        self.data = mujoco.MjData(m)
        self.mocap = [m.body_mocapid[m.body(f"{h}_hand").id] for h in HANDS]
        self.grip = [m.actuator(f"{h}/grip").id for h in HANDS]
        self.finger = [m.jnt_qposadr[m.joint(f"{h}/right_finger").id] for h in HANDS]
        self.tag = [m.body(f"{h}/base_tag").id for h in HANDS]
        self.patches = {f"{h}.{f}": f"{h}/{f}_tip" for h in HANDS for f in FINGERS}
        self.skin = Skin(m, self.data, self.patches)
        self.finger_bodies = {
            f"{h}.{f}": {m.body(f"{h}/{f}_finger").id, m.body(f"{h}/{f}_finger_tag").id} for h in HANDS for f in FINGERS
        }
        self.objects = {name: m.body(name).id for name in OBJECTS}
        self.free = [m.jnt_qposadr[m.joint(f"{h}/free").id] for h in HANDS]
        self.coupled = [m.jnt_qposadr[m.joint(f"{h}/left_finger").id] for h in HANDS]
        if start is not None:
            self.place(start)
        mujoco.mj_forward(m, self.data)

    def place(self, state):
        """Put both hands at `state` (2, 8) at rest, so the first row commands no jump. A finger servo snapping
        from closed to open spins the light, welded hand."""
        import mujoco

        d = self.data
        for i, row in enumerate(np.asarray(state, float)):
            d.mocap_pos[self.mocap[i]], d.mocap_quat[self.mocap[i]] = row[:3], row[3:7]
            d.qpos[self.free[i] : self.free[i] + 7] = row[:7]
            d.qpos[self.finger[i]], d.qpos[self.coupled[i]] = -row[7], row[7]
            d.ctrl[self.grip[i]] = -row[7]
        d.qvel[:] = 0
        mujoco.mj_forward(self.model, d)

    def step(self, state):
        """Drive both hands to `state` (2, 8) for one 100 Hz row."""
        import mujoco

        state = np.asarray(state, float)
        for i, (mocap, grip) in enumerate(zip(self.mocap, self.grip)):
            self.data.mocap_pos[mocap], self.data.mocap_quat[mocap] = state[i, :3], state[i, 3:7]
            self.data.ctrl[grip] = -state[i, 7]
        for _ in range(round(ROW_DT / PHYSICS_DT)):
            mujoco.mj_step(self.model, self.data)

    def hands(self):
        """(2, 8) as specialist_sim records them: base-tag position, wxyz, openness = -right finger angle."""
        d = self.data
        return np.stack([np.r_[d.xpos[t], d.xquat[t], -d.qpos[q]] for t, q in zip(self.tag, self.finger)])

    def contacts(self):
        """{hand.finger: total normal force (N) from the objects on that finger}."""
        import mujoco

        m, d, out = self.model, self.data, dict.fromkeys(self.finger_bodies, 0.0)
        objects = set(self.objects.values())
        wrench = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for key, bodies in self.finger_bodies.items():
                if (b1 in bodies and b2 in objects) or (b2 in bodies and b1 in objects):
                    mujoco.mj_contactForce(m, d, i, wrench)
                    out[key] += abs(wrench[0])
        return out

    def maps(self):
        """{hand.finger: (ROWS, COLS) gel compression, mm}; taxels off the rounded tape corners read 0."""
        return {k: np.where(self.masks[k.split(".")[1]], v, 0) for k, v in self.skin.maps().items()}

    def object_poses(self):
        return {name: self.data.xpos[body].copy() for name, body in self.objects.items()}


def save_episode(path, timestamp, state, meta):
    """specialist_sim's episode layout (episode.py): timestamp, state, setpoint, qpos and JSON meta per row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        timestamp=timestamp,
        state=state,
        setpoint=state,
        qpos=np.zeros((len(state), 1)),
        meta=np.array(json.dumps(meta)),
    )
    return path


def load_episode(path):
    """(timestamp (rows,), setpoint (rows, 2, 8), meta) from a specialist_sim episode; setpoints are what hands chased."""
    with np.load(path) as npz:
        return npz["timestamp"] - npz["timestamp"][0], npz["setpoint"], json.loads(str(npz["meta"]))


def _legs(start, legs, dt):
    """Minimum-jerk path through [(xyz, openness, seconds)] from `start` (xyz, openness)."""
    rows = [np.r_[start]]
    for xyz, openness, seconds in legs:
        s = np.linspace(0, 1, max(2, round(seconds / dt)))[1:, None]
        goal = np.r_[xyz, openness]
        rows += list(rows[-1] + (goal - rows[-1]) * (10 * s**3 - 15 * s**4 + 6 * s**5))
    return np.array(rows)


def bimanual_demo(dt=ROW_DT, open_=0.35, shut=OPENNESS[0], let_go=0.0, reach=0.096, behind=0.018):
    """Scripted two-hand episode: the right hand carries the cube onto the tape while the left lifts the tube.
    Grasps line up the middle of the grip tape (18 mm behind the base along world x) with the object's middle."""
    (cx, cy), (tx, ty) = OBJECTS["cube"][2], OBJECTS["tube"][2]
    cube_z, tube_z = TOP + 0.015, TOP + 0.075
    right = _legs(
        (0.0, -0.16, TOP + 0.18, open_),
        [
            ((cx + behind, cy, TOP + 0.20), open_, 1.0),
            ((cx + behind, cy, cube_z + reach), open_, 0.8),
            ((cx + behind, cy, cube_z + reach), shut, 0.5),
            ((cx + behind, cy, TOP + 0.22), shut, 0.8),
            ((TAPE[0] + behind, TAPE[1], TOP + 0.22), shut, 1.0),
            ((TAPE[0] + behind, TAPE[1], cube_z + reach + 0.002), shut, 0.8),
            ((TAPE[0] + behind, TAPE[1], cube_z + reach + 0.002), let_go, 1.0),
            ((TAPE[0] + behind, TAPE[1], TOP + 0.20), let_go, 0.6),
        ],
        dt,
    )
    left = _legs(
        (0.0, 0.16, TOP + 0.18, open_),
        [
            ((tx + behind, ty, TOP + 0.26), open_, 1.0),
            ((tx + behind, ty, tube_z + reach), open_, 0.8),
            ((tx + behind, ty, tube_z + reach), shut, 0.5),
            ((tx + behind, ty, TOP + 0.28), shut, 0.8),
        ],
        dt,
    )
    left = np.concatenate([left, np.repeat(left[-1:], len(right) - len(left), 0)])
    quat = np.tile(DOWN, (len(right), 1))
    state = np.stack([np.c_[left[:, :3], quat, left[:, 3]], np.c_[right[:, :3], quat, right[:, 3]]], 1)
    return np.arange(len(state)) * dt, state


def render(state, out, fps=50, size=(1280, 720)):
    """mp4 of an episode: the desk (left), the right hand's wrist camera and the four fingertip maps (right)."""
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from octeleop.tactile import colorize

    t = Tabletop(state[0])
    width, height = size
    side = width - height * 4 // 3
    scene, wrist = mujoco.Renderer(t.model, height, width - side), mujoco.Renderer(t.model, side * 3 // 4, side)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0.03, 0.0, TOP + 0.06), 0.8, 20, -30
    font = ImageFont.load_default(size=13)
    cell = side // 2 - 12
    every = max(1, round(1 / (fps * ROW_DT)))
    with imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=8) as writer:
        for k, row in enumerate(state):
            t.step(row)
            if k % every:
                continue
            scene.update_scene(t.data, cam)
            wrist.update_scene(t.data, "right/wrist")
            canvas = Image.new("RGB", size, "white")
            canvas.paste(Image.fromarray(scene.render()), (0, 0))
            canvas.paste(Image.fromarray(wrist.render()), (width - side, 0))
            draw = ImageDraw.Draw(canvas)
            draw.text((width - side + 8, 6), "right wrist camera", font=font, fill=(20, 20, 20))
            maps, force = t.maps(), t.contacts()
            y0 = side * 3 // 4 + 8
            for i, key in enumerate(t.patches):
                x, y = width - side + 8 + (i % 2) * (cell + 8), y0 + (i // 2) * (cell + 28)
                hand, finger = key.split(".")
                rgb = colorize(maps[key])
                rgb[~t.masks[finger]] = (200, 200, 205)
                canvas.paste(Image.fromarray(rgb[::-1]).resize((cell, cell), Image.NEAREST), (x, y + 20))
                draw.text((x, y), f"{hand} hand {finger} tip {force[key]:3.0f} N", font=font, fill=(20, 20, 20))
            draw.text((10, 8), f"t = {k * ROW_DT:4.2f} s", font=font, fill=(20, 20, 20))
            writer.append_data(np.asarray(canvas))
    return out


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[1] if len(sys.argv) > 1 else "tabletop.mp4")
    timestamp, state = bimanual_demo()
    save_episode(out.with_suffix(".npz"), timestamp, state, {"task": "bimanual_demo"})
    print(f"Wrote {out.with_suffix('.npz')} and {render(state, out)}")
