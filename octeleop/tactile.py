"""Simulated fingertip tactile skin: MuJoCo's native tactile sensor on an N x N taxel patch at each fingertip.

The patch is the distal 10 x 10 mm of the YAM pad box (lf_down4/rf_down4, gripping face at local y = -0.4 mm). Taxels
sit on a virtual gel layer SKIN thick over that face, because a rigid box-on-box contact patch is smaller than the taxel
spacing. Each taxel reports how far the gel is pressed in, so a pad map is an (N, N) image in mm.
"""

import numpy as np

N = 16
ROWS = COLS = N
SKIN = 0.0015
PAD_FACE_Y, PAD_HALF_WIDTH, PAD_Z = -0.0004 + SKIN, 0.005, (0.074, 0.084)


def grid():
    """Taxel vertices (ROWS*COLS, 3) in the pad body frame and the triangle faces that make them a mesh."""
    xs = np.linspace(-PAD_HALF_WIDTH, PAD_HALF_WIDTH, COLS)
    zs = np.linspace(*PAD_Z, ROWS)
    verts = np.array([(x, PAD_FACE_Y, z) for z in zs for x in xs])
    quads = [
        (r * COLS + c, r * COLS + c + 1, (r + 1) * COLS + c + 1, (r + 1) * COLS + c)
        for r in range(ROWS - 1)
        for c in range(COLS - 1)
    ]
    faces = np.array([tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))])
    return verts, faces


def add_skin(spec, pads):
    """Add one tactile sensor per pad body. MuJoCo re-centers the mesh; a mesh geom absorbs that into its frame."""
    import mujoco

    verts, faces = grid()
    for pad in pads:
        spec.add_mesh(
            name=f"{pad}_taxels",
            uservert=verts.ravel().tolist(),
            userface=faces.ravel().tolist(),
            inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        spec.body(pad).add_geom(
            name=f"{pad}_skin",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"{pad}_taxels",
            contype=0,
            conaffinity=0,
            density=0,
            group=5,
        )
        spec.add_sensor(
            name=f"{pad}_tactile",
            type=mujoco.mjtSensor.mjSENS_TACTILE,
            objtype=mujoco.mjtObj.mjOBJ_MESH,
            objname=f"{pad}_taxels",
            reftype=mujoco.mjtObj.mjOBJ_GEOM,
            refname=f"{pad}_skin",
        )
    return spec


LIGHT, DARK = np.array((244, 247, 252)), np.array((12, 44, 110))


def colorize(depth, vmax=1.5):
    """Depth in mm to uint8 RGB on one hue: near-white at rest, deepening to navy at vmax."""
    t = np.clip(np.asarray(depth, dtype=float) / vmax, 0, 1) ** 0.7
    return (LIGHT + (DARK - LIGHT) * t[..., None]).astype(np.uint8)


class Skin:
    """Reads the pad depth maps and taxel world positions from a running env. pads: {side: body}."""

    def __init__(self, env, pads):
        m = env.sim.mj_model
        self.sides = list(pads)
        pads = list(pads.values())
        self.adr = [int(m.sensor_adr[m.sensor(f"robot/{p}_tactile").id]) for p in pads]
        self.geom = [m.geom(f"robot/{p}_skin").id for p in pads]
        mesh = [m.mesh(f"robot/{p}_taxels").id for p in pads]
        self.local = [m.mesh_vert[m.mesh_vertadr[i] : m.mesh_vertadr[i] + ROWS * COLS] for i in mesh]
        # Compiled vertex order may differ from grid(); sort taxels back into (row, col) by their pad-frame position.
        self.order = [self._order(m, g, v) for g, v in zip(self.geom, self.local)]
        self.data = env.sim.data

    @staticmethod
    def _order(m, geom, local):
        import mujoco

        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[geom])
        body = local @ rot.reshape(3, 3).T + m.geom_pos[geom]
        return np.lexsort((body[:, 0], body[:, 2]))  # rows by z, then columns by x

    def maps(self):
        """{side: (ROWS, COLS) float32 gel compression in mm}."""
        data = self.data.sensordata[0].cpu().numpy()
        n = ROWS * COLS
        return {
            side: (data[adr : adr + n][order] * 1e3).reshape(ROWS, COLS).astype(np.float32)
            for side, adr, order in zip(self.sides, self.adr, self.order)
        }

    def points(self):
        """{side: (ROWS*COLS, 3) taxel world positions}, in the same order as maps()."""
        out = {}
        for side, geom, local, order in zip(self.sides, self.geom, self.local, self.order):
            pos = self.data.geom_xpos[0, geom].cpu().numpy()
            rot = self.data.geom_xmat[0, geom].cpu().numpy().reshape(3, 3)
            out[side] = (local @ rot.T + pos)[order]
        return out
