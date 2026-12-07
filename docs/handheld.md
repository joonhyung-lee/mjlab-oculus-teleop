# Handheld grippers

## specialist on a tabletop

`octeleop/tabletop.py` puts two official [specialist](https://github.com/specialist-ai/specialist_description) handheld grippers (MIT, MuJoCo MJCF with convex finger hulls) over a desk, the way a person holds them. There is no robot arm. Each gripper is welded to a mocap setpoint, and each fingertip's curved grip tape carries a 16 × 16 tactile patch, ray-cast onto the tape. The 20 taxels that miss the rounded tip read 0. The room, physics settings and episode files follow specialist_sim. The desk top is at 0.70 m, and a hand's state is [base-tag position, wxyz, openness (rad)] at 100 Hz, so a specialist_sim episode replays with no offset.

```bash
python -m octeleop.tabletop out.mp4   # scripted episode: right hand puts the cube on the tape, left hand lifts the tube
```

This writes `out.npz` (specialist_sim's episode layout) and `out.mp4`. The video shows the desk, the right wrist camera, and all four fingertip maps with each tip's contact force.

The gripper is welded to its setpoint instead of being a mocap body's child. A mocap child has no velocity, and MuJoCo friction acts on velocity, so the fingers would slide past a squeezed cube while the hand rises.

## PolyUMI gripper in mjlab

![PolyUMI in mjlab](polyumi-ego.gif)

The PolyUMI CAD is published only on Onshape, so its meshes are not in this repository. Export the gripper assembly from Onshape as one GLB, then convert it once:

```bash
python -m octeleop.polyumi "PolyUMI Gripper.glb"     # writes .cache/polyumi/polyumi.xml and meshes/
python teleop.py --robot polyumi --serial <serial>      # Quest teleop on the desk, Viser view
python render.py polyumi                                # docs/polyumi-ego.gif
```

The converter keeps Onshape's assembly frame and colors, and splits the GLB's parts onto seven bodies. The left finger is PolyTouch: its finger shell, mirror, acrylic window and camera board move together. The right finger is a fin-ray soft finger. Each finger holder is a rack driven by a sector gear. Each gear's crank pin links to the T-shaped trigger, so pulling the trigger back closes both fingers along x. In MJCF, `left_finger` is the only free joint: travel from closed (0) to the assembly's open pose (0.0274 m). The right finger, both gears, the trigger and both links follow it through joint equalities. The gear ratio is the 25.7 mm pitch radius. The trigger and link motions are quartic fits to the crank-link geometry, and the link ends stay on the crank pins to within 0.2 mm. The trigger travels 20 mm from open to closed.

Collision uses convex hulls of the finger shell, the soft finger, both holders and the base plates. PolyTouch's window carries a 16 × 16 tactile patch, `observation.tactile.left`, spanning 103 × 24 mm. The soft finger gets a matching patch, `observation.tactile.right`, ray-cast onto its inner face over the same span. The real soft finger has no sensor, so the right map has no hardware counterpart. The `gopro` camera sits at the lens faceplate, and `tcp` is PolyUMI's tool point: the fingertip midpoint on the fingers' upper surface, with optical axes (z forward, x right, y down). In mjlab there is no arm. The gripper rides a 6-DoF mount over specialist_sim's desk: x/y/z slides, then three hinges that turn about `grasp_site`. It starts with its fingers pointing down, and the IK drives the `grasp_site` pose. The hinges carry 0.1 kg·m² armature. Without it the light gripper's hinge inertia is too small for the 5 ms step, and a squeezed cube is flung out on the lift.

These are measured, not taken from PolyUMI's calibration. In this GLB the fingertips are 211 mm in front of the GoPro faceplate. PolyUMI's `T_gopro_to_fingertip` puts them 259 − 5 = 254 mm in front, so the exported finger version may differ from the one calibrated. The 70.7 mm drop from lens to finger top matches the CAD (70.4 mm).
