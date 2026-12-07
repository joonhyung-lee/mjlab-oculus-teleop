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


def faces(rows, cols):
    """Triangles that make a row-major rows x cols vertex grid a mesh."""
    quads = [
        (r * cols + c, r * cols + c + 1, (r + 1) * cols + c + 1, (r + 1) * cols + c)
        for r in range(rows - 1)
        for c in range(cols - 1)
    ]
    return np.array([tri for a, b, c, d in quads for tri in ((a, b, c), (a, c, d))])


def grid():
    """YAM taxel vertices (ROWS*COLS, 3) in the pad body frame and their mesh faces."""
    xs = np.linspace(-PAD_HALF_WIDTH, PAD_HALF_WIDTH, COLS)
    zs = np.linspace(*PAD_Z, ROWS)
    return np.array([(x, PAD_FACE_Y, z) for z in zs for x in xs]), faces(ROWS, COLS)


def add_patch(spec, body, name, verts, rows=ROWS, cols=COLS):
    """One tactile sensor `{name}_tactile` whose taxels are `verts` (rows*cols, 3, row-major) in `body`'s frame.
    MuJoCo re-centers a mesh; a dedicated non-colliding mesh geom absorbs that into its frame."""
    import mujoco

    spec.add_mesh(
        name=f"{name}_taxels",
        uservert=np.asarray(verts).ravel().tolist(),
        userface=faces(rows, cols).ravel().tolist(),
        inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL,
    )
    body.add_geom(
        name=f"{name}_skin",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=f"{name}_taxels",
        contype=0,
        conaffinity=0,
        density=0,
        group=5,
    )
    spec.add_sensor(
        name=f"{name}_tactile",
        type=mujoco.mjtSensor.mjSENS_TACTILE,
        objtype=mujoco.mjtObj.mjOBJ_MESH,
        objname=f"{name}_taxels",
        reftype=mujoco.mjtObj.mjOBJ_GEOM,
        refname=f"{name}_skin",
    )


def cast(model, data, geom, starts, ray):
    """Taxels SKIN short of where rays from `starts` (n, 3, world) along `ray` hit mesh `geom`, and which rays hit.
    A miss reuses the previous hit's depth, so the taxels still form a grid."""
    import mujoco

    verts, hits, depth = [], [], 0.0
    for start in starts:
        dist = mujoco.mj_rayMesh(model, data, geom, start, ray)
        hits.append(dist >= 0)
        depth = dist if dist >= 0 else depth
        verts.append(start + ray * (depth - SKIN))
    return np.array(verts), np.array(hits)


def add_skin(spec, pads):
    """YAM: one tactile patch on each pad body."""
    verts, _ = grid()
    for pad in pads:
        add_patch(spec, spec.body(pad), pad, verts)
    return spec


LIGHT, DARK = np.array((244, 247, 252)), np.array((12, 44, 110))


def colorize(depth, vmax=1.5):
    """Depth in mm to uint8 RGB on one hue: near-white at rest, deepening to navy at vmax."""
    t = np.clip(np.asarray(depth, dtype=float) / vmax, 0, 1) ** 0.7
    return (LIGHT + (DARK - LIGHT) * t[..., None]).astype(np.uint8)


def _host(x):
    """One world of a batched torch array (mjlab), or a plain MjData array as is."""
    return x[0].cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


class Skin:
    """Reads tactile maps and taxel world positions. patches: {side: patch name as compiled, e.g. "robot/lf_down"};
    data: an mjlab sim.data (batched torch) or a mujoco.MjData."""

    def __init__(self, model, data, patches, rows=ROWS, cols=COLS):
        self.sides, self.data, self.shape = list(patches), data, (rows, cols)
        names = list(patches.values())
        self.adr = [int(model.sensor_adr[model.sensor(f"{p}_tactile").id]) for p in names]
        self.geom = [model.geom(f"{p}_skin").id for p in names]
        mesh = [model.mesh(f"{p}_taxels").id for p in names]
        self.local = [model.mesh_vert[model.mesh_vertadr[i] : model.mesh_vertadr[i] + rows * cols] for i in mesh]
        # Compiled vertex order may differ from ours; sort taxels back into (row, col) by their body-frame position.
        self.order = [self._order(model, g, v) for g, v in zip(self.geom, self.local)]

    @staticmethod
    def _order(m, geom, local):
        import mujoco

        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[geom])
        body = (local @ rot.reshape(3, 3).T + m.geom_pos[geom]).round(6)
        across = body[:, np.argmax(np.ptp(body[:, :2], axis=0))]
        return np.lexsort((across, body[:, 2]))  # rows by z, then columns along the patch's longer of x and y

    def maps(self):
        """{side: (rows, cols) float32 gel compression in mm}."""
        data, n = _host(self.data.sensordata), self.shape[0] * self.shape[1]
        return {
            side: (data[adr : adr + n][order] * 1e3).reshape(self.shape).astype(np.float32)
            for side, adr, order in zip(self.sides, self.adr, self.order)
        }

    def points(self):
        """{side: (rows*cols, 3) taxel world positions}, in the same order as maps()."""
        xpos, xmat = _host(self.data.geom_xpos), _host(self.data.geom_xmat)
        return {
            side: (local @ xmat[geom].reshape(3, 3).T + xpos[geom])[order]
            for side, geom, local, order in zip(self.sides, self.geom, self.local, self.order)
        }
