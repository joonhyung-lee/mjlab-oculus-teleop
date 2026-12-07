"""PolyUMI handheld gripper as MJCF, converted from its Onshape assembly exported as one GLB.

The GLB keeps Onshape's assembly frame (m): +y points along the fingers, +z up toward the GoPro, and the left finger
(PolyTouch: a camera-based tactile finger) sits at -x. Each finger holder carries a rack driven by a sector gear. A crank
pin on each gear connects through a link to the T-shaped trigger, so pulling the trigger back (-y) closes both fingers
symmetrically along x. MJCF keeps that: left_finger is the one free joint, and the right finger, the gears, the trigger
and the links follow it through joint equalities. left_finger is the left finger's travel from closed (0) to the
assembly's open pose (OPEN), as YAM's left_finger is. DOWN (wxyz) points the fingers at world -z with the GoPro
facing +x, for a top-down grasp. MIDLINE is the measured x midway between the two contact faces, where the fingers
meet; the thick PolyTouch finger puts it 8.8 mm right of the gears' midpoint.
"""

import json
import re
from pathlib import Path

import numpy as np

from octeleop.tactile import COLS, ROWS, add_patch, cast

CACHE = Path(__file__).resolve().parent.parent / ".cache" / "polyumi"
OPEN = 0.02737
GEAR = {"left": (-0.06265, 0.00703), "right": (0.02135, 0.00703)}
PIN = {"left": (-0.04165, 0.02904), "right": (0.00035, 0.02904)}
CRANK, LINK = PIN["left"][0] - GEAR["left"][0], PIN["left"][1] - GEAR["left"][1]
PITCH = 0.0257
MIDLINE, TIP_Y, TOP_Z = -0.0118, 0.211, 0.08975
DOWN = (0.5, -0.5, 0.5, -0.5)
LENS = (-0.021, 0.001, 0.1602)
WINDOW_Y, WINDOW_Z = (0.106, 0.209), (0.0612, 0.0850)
GRASP = np.array((MIDLINE, TIP_Y - 0.012, (WINDOW_Z[0] + WINDOW_Z[1]) / 2))
BODIES = {
    "left_finger": (
        "finger_holder_polytouch", "finger shell", "mirror", "sensor acrylic", "side window", "side window 2",
        "Board", "Camera Moudule 3 v8", "Housing", "Lens", "Mount", "Rear Components", "Ring", "Sensor",
        "sfw15r3ste1lf",
    ),
    "right_finger": ("finger_holder_right", "soft_gripper_finger"),
    "gear_left": ("gear_left",),
    "gear_right": ("gear_right",),
    "trigger": ("handle",),
    "linkage_left": ("linkage_left",),
    "linkage_right": ("linkage_right",),
}  # fmt: skip
HULLS = {
    "base": ("bottom_plate", "top_cover"),
    "left_finger": ("finger shell", "sensor acrylic"),
    "left_holder": ("finger_holder_polytouch",),
    "right_finger": ("soft_gripper_finger",),
    "right_holder": ("finger_holder_right",),
}
MASS = {"base": 0.9, "left_finger": 0.06, "right_finger": 0.05, "trigger": 0.03}


def body_of(part):
    """The MJCF body a GLB part rides on; anything unlisted is fixed to the base."""
    for body, names in BODIES.items():
        if any(part == n or re.fullmatch(re.escape(n) + r"_\d+", part) for n in names):
            return body
    return "base"


def origin(body):
    """Body frame origin in the assembly frame: the pivot for gears and links, the assembly origin otherwise."""
    for side in ("left", "right"):
        if body == f"gear_{side}":
            return np.r_[GEAR[side], 0.0]
        if body == f"linkage_{side}":
            return np.r_[PIN[side], 0.0]
    return np.zeros(3)


def linkage(travel):
    """(trigger slide, left link angle) for left_finger travel below OPEN (<= 0), from the gear-crank-link geometry."""
    phi = np.asarray(travel) / PITCH
    gx, gy = GEAR["left"]
    px, py = gx + CRANK * np.cos(phi), gy + CRANK * np.sin(phi)
    tx = PIN["left"][0]
    ty = py + np.sqrt(LINK**2 - (tx - px) ** 2)
    return ty - PIN["left"][1], np.arctan2(py - ty, px - tx) + np.pi / 2


def poly(fn):
    """MuJoCo joint-equality coefficients (a0..a4) of fn over left_finger's travel."""
    travel = np.linspace(-OPEN, 0, 60)
    return np.polyfit(travel, fn(travel), 4)[::-1].tolist()


def load_parts(glb):
    """{part name: (trimesh in the assembly frame, rgba)} from the Onshape GLB, whose nodes are faces of parts."""
    import trimesh

    scene = trimesh.load(glb, force="scene")
    pieces, colors = {}, {}
    for node in scene.graph.nodes_geometry:
        transform, geometry = scene.graph[node]
        mesh = scene.geometry[geometry].copy()
        mesh.apply_transform(transform)
        part = re.sub(r"_[0-9a-f]{6}$", "", node)
        pieces.setdefault(part, []).append(mesh)
        rgba = getattr(getattr(mesh.visual, "material", None), "baseColorFactor", None)
        colors.setdefault(part, (np.asarray(rgba, float) / 255).tolist() if rgba is not None else [0.7] * 3 + [1])
    return {p: (trimesh.util.concatenate(m), colors[p]) for p, m in pieces.items()}


def convert(glb, out=CACHE):
    """Write out/polyumi.xml plus out/meshes/*.stl from the GLB; returns the XML path."""
    import mujoco
    import trimesh

    out = Path(out)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    parts = load_parts(glb)
    spec = mujoco.MjSpec()
    spec.modelname = "polyumi"
    spec.meshdir = str(out / "meshes")
    spec.compiler.degree = False
    base = spec.worldbody.add_body(name="base")
    bodies = {"base": base}
    left = bodies["left_finger"] = base.add_body(name="left_finger")
    right = bodies["right_finger"] = base.add_body(name="right_finger")
    left.add_joint(name="left_finger", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(-1, 0, 0), ref=OPEN, range=(0, OPEN))
    right.add_joint(name="right_finger", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(1, 0, 0), ref=OPEN, range=(0, OPEN))
    trigger = bodies["trigger"] = base.add_body(name="trigger")
    trigger.add_joint(name="trigger", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(0, 1, 0))
    for side in ("left", "right"):
        gear = bodies[f"gear_{side}"] = base.add_body(name=f"gear_{side}", pos=origin(f"gear_{side}"))
        gear.add_joint(name=f"gear_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1))
        link = bodies[f"linkage_{side}"] = trigger.add_body(name=f"linkage_{side}", pos=origin(f"linkage_{side}"))
        link.add_joint(name=f"linkage_{side}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1))
    follow = {
        "right_finger": [0, 1, 0, 0, 0],
        "gear_left": [0, 1 / PITCH, 0, 0, 0],
        "gear_right": [0, -1 / PITCH, 0, 0, 0],
        "trigger": poly(lambda t: linkage(t)[0]),
        "linkage_left": poly(lambda t: linkage(t)[1]),
        "linkage_right": poly(lambda t: -linkage(t)[1]),
    }
    for joint, coef in follow.items():
        spec.add_equality(
            type=mujoco.mjtEq.mjEQ_JOINT, name1=joint, name2="left_finger", data=coef + [0] * 6, solref=(0.01, 1)
        )
    for name, body in bodies.items():
        body.explicitinertial = True
        body.mass = MASS.get(name, 0.005)
        body.inertia = [body.mass * 1e-3] * 3
        for joint in body.joints:
            joint.armature = 1e-4
    for part, (mesh, rgba) in sorted(parts.items()):
        body = body_of(part)
        slug = re.sub(r"\W+", "_", part).strip("_").lower()
        mesh.vertices -= origin(body)
        mesh.export(out / "meshes" / f"{slug}.stl")
        spec.add_mesh(name=slug, file=f"{slug}.stl")
        bodies[body].add_geom(
            name=slug, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=slug, rgba=rgba, group=2, contype=0, conaffinity=0
        )
    for name, members in HULLS.items():
        body = name if name in bodies else name.replace("holder", "finger")
        hull = trimesh.util.concatenate([parts[m][0] for m in members]).convex_hull
        hull.export(out / "meshes" / f"{name}_hull.stl")
        spec.add_mesh(name=f"{name}_hull", file=f"{name}_hull.stl")
        finger = name.endswith("_finger")
        bodies[body].add_geom(
            name=f"{name}_collision",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"{name}_hull",
            group=3,
            condim=4 if finger else 3,
            friction=(1.0, 0.01, 0.001),
            priority=1 if finger else 0,
            rgba=(0.5, 0.5, 0.5, 0.3),
        )
    for finger in ("left_finger", "right_finger"):
        spec.add_exclude(bodyname1="base", bodyname2=finger)
    base.add_site(name="grasp_site", pos=GRASP, size=[0.004])
    base.add_site(name="tcp", pos=(MIDLINE, TIP_Y, TOP_Z), quat=(0.70710678, -0.70710678, 0, 0), size=[0.004])
    base.add_camera(name="gopro", pos=LENS, xyaxes=(1, 0, 0, 0, 0, 1), fovy=90)
    for side in ("left", "right"):
        add_patch(spec, bodies[f"{side}_finger"], f"{side}_pad", window_taxels(spec, side))
    path = out / "polyumi.xml"
    path.write_text(re.sub(r'meshdir="[^"]*"', 'meshdir="meshes/"', spec.to_xml()))
    (out / "source.json").write_text(json.dumps({"glb": str(glb), "parts": len(parts)}))
    return path


def window_taxels(spec, side="left"):
    """Taxels (ROWS*COLS, 3) in a finger's frame over the PolyTouch window's span: rows run up z, columns out along
    the finger (+y). Rays from the gap toward -x (left) or +x (right) find the face on that finger's hull."""
    import mujoco

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    starts = np.array([(MIDLINE, y, z) for z in np.linspace(*WINDOW_Z, ROWS) for y in np.linspace(*WINDOW_Y, COLS)])
    ray = np.array([-1.0 if side == "left" else 1.0, 0.0, 0.0])
    return cast(model, data, model.geom(f"{side}_finger_collision").id, starts, ray)[0]


def gripper_spec(path=CACHE / "polyumi.xml"):
    """The converted gripper; run `python -m octeleop.polyumi GLB` once to write it."""
    import mujoco

    if not Path(path).exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m octeleop.polyumi 'PolyUMI Gripper.glb'")
    return mujoco.MjSpec.from_file(str(path))


if __name__ == "__main__":
    import sys

    print(f"Wrote {convert(sys.argv[1], *sys.argv[2:])}")
