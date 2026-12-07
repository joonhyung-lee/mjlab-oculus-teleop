# mjlab Oculus Teleop

Control a simulated YAM arm or Unitree G1 right arm with a Quest 2 right Touch controller over USB. The PC runs mjlab and serves a Viser browser view.

![YAM picks up a cube with a wrist-camera inset in the upper right](docs/yam-ego.gif)

**YAM cube lift.** External view with the simulated D405 wrist camera in the upper right. Scripted Quest input lifts the cube about 13 cm.

![Unitree G1 reaches and sweeps its right palm from its head camera](docs/g1-ego.gif)

**Unitree G1 preview.** Head-mounted camera with an external inset. Scripted Quest input drives a right-arm reach with the stock G1 palm.

## Quick start

Install once on Ubuntu x86_64:

```bash
git clone https://github.com/joonhyung-lee/mjlab-oculus-teleop.git
cd mjlab-oculus-teleop
bash setup.sh --install-only
```

Both robots use the same Quest input. [Enable Quest Developer Mode](https://developers.meta.com/vr/documentation/native/android/mobile-device-setup/), connect a USB data cable, and approve USB debugging in the headset. Hold the right side grip to move the hand; release it to hold the last target. Press **Ctrl+C** to exit.

- **YAM arm.** The right hand moves `grasp_site`, and the index trigger closes the gripper.

  ```bash
  bash setup.sh                    # live teleop; open the Viser URL it prints
  ROBOT=yam bash setup.sh --smoke  # headset-free physics check
  ```

- **Unitree G1 right arm.** The right hand moves `right_palm` on the fixed-base G1 through the shoulder, elbow, and wrist joints. The stock hand has no gripper action.

  ```bash
  ROBOT=g1 bash setup.sh           # live teleop
  ROBOT=g1 bash setup.sh --smoke   # headset-free physics check
  ```

Run `bash setup.sh --reader` to print controller input only. With several USB devices, select one with `ANDROID_SERIAL=<serial>`.

### Run `teleop.py` directly

`setup.sh` connects the headset, installs and starts the Quest app, then calls `teleop.py`. After one `bash setup.sh` run, call `teleop.py` directly with the serial from `adb devices`:

```bash
.venv/bin/python teleop.py --robot yam --serial <serial>   # live YAM
.venv/bin/python teleop.py --robot g1  --serial <serial>   # live G1
.venv/bin/python teleop.py --robot g1  --smoke             # no headset
.venv/bin/python teleop.py --serial <serial> --reader      # controller input only
```

## Record demonstrations

`--record DIR` writes a [LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) at 50 Hz. Press **A** to save the episode or **B** to discard it; both reset the scene. An env timeout or **Ctrl+C** discards the unsaved episode.

```bash
.venv/bin/python teleop.py --robot yam --serial <serial> --record data/yam-lift
```

| Key | Shape (YAM / G1) | Contents |
|---|---|---|
| `observation.state` | 8 / 29 | joint positions |
| `observation.ee_pos` | 3 | measured `grasp_site` / `right_palm` position |
| `observation.tactile.left`, `.right` | 16×16 / – | gel compression per taxel (mm); YAM both pads, PolyUMI `.left` only |
| `observation.images.wrist` | 240×320×3 video | D405 wrist camera / head camera |
| `observation.images.external` | 240×320×3 video | fixed world camera |
| `action` | 4 / 3 | commanded target $p^\star$, world frame, m (+ left-finger slide target, m, YAM) |
| `action.joint` | 8 / 29 | joint position targets after IK |
| `complementary_info.is_intervention` | 1 | 1 while the grip is held |

`action` is a command, never a reading. `x, y, z` is the commanded `grasp_site` / `right_palm` position in the world frame, in meters. YAM's `gripper` is the commanded left-finger slide position, in meters (0 closed, 0.037 open). Frame $t$ pairs `observation.*` sampled before control step $t$ with the action held for all of step $t$ (4 physics substeps, 20 ms). Its effect first shows in frame $t+1$. The achieved states are `observation.ee_pos` and `observation.state`. `meta/replay/` holds what the [replay audit](#audit-a-demonstration-replay) needs.

Train with LeRobot as usual, for example `lerobot-train --dataset.repo_id=local/yam-lift --dataset.root=data/yam-lift --policy.type=act`.

### Human-gated DAgger

`--policy` runs a LeRobot checkpoint while the grip is released. Holding the grip takes over through the clutch from wherever the policy left the hand; releasing it hands control back and flushes the policy's queued action chunk. The intervention flag marks the human frames, as in HG-DAgger [(Kelly et al., 2019)](https://arxiv.org/abs/1810.02890).

```bash
.venv/bin/python teleop.py --robot yam --serial <serial> \
  --policy outputs/train/act/checkpoints/last/pretrained_model --record data/yam-dagger
```

## Audit a demonstration replay

`audit.py` checks that a recorded episode is executable. It works in three steps:

1. It rebuilds the episode's initial state in a fresh env.
2. It executes the `action` column as `LeRobotDataset` returns it, one env step per frame at the recorded 50 Hz.
3. It compares the result with the reference trace saved at record time.

You need no headset, corpus or policy. `example` records one YAM cube lift by feeding scripted controller frames through the same clutch, session loop and recorder that a live Quest session uses.

```bash
.venv/bin/python audit.py example data/audit/clean   # scripted Quest frames -> one recorded episode
.venv/bin/python audit.py check data/audit/clean     # verdict; exit 0 only if reproduced
.venv/bin/python audit.py view data/audit/clean      # http://127.0.0.1:8080
```

A Quest recording is audited the same way: `audit.py check data/yam-lift --episode 3`.

Recording writes `meta/replay/` next to the LeRobot metadata. It holds two kinds of file:

- `info.json` gives the fps, step_dt, decimation, IK parameters and the action definition.
- `episode_NNNNNN.npz` exists for each saved episode. Its `init.*` arrays hold MuJoCo `qpos`, `qvel`, `qacc_warmstart`, `ctrl` and the startup-randomized `geom_friction`, all taken just before frame 0. Its `trace.*` arrays hold T + 1 samples of achieved state: grasp-site position, left-finger position, left and right finger–cube contact and force, cube position and full `qpos`.

Replay uses the trace only for comparison.

The verdict answers two separate questions:

- **Outcome:** did both executions lift the cube, ending at least 5 cm above its lowest point?
- **Trajectory:** did every signal stay within tolerance?

A difference counts as a divergence once it lasts 3 samples (60 ms). The report gives the earliest divergence: its time, signal, recorded value and replayed value. It also lists when each signal first diverged. `view` shows the recorded run on the left and the replay on the right, with one shared timeline slider and a **Jump to first divergence** button.

| Verdict | Outcome | Trajectory |
|---|---|---|
| `REPRODUCED` | match | match |
| `OUTCOME ONLY` | match | diverged |
| `NOT REPRODUCED` | mismatch | – |

### Tolerances

`audit.py calibrate DIR` runs clean replays and reports the largest error for each signal. Three replays in fresh processes on CPU were bit-identical to the recording, so they show no spread. To stand in for float differences across machines, three further replays start from an initial `qpos` jittered with σ = 1e-5. Each tolerance is about 10× the largest jittered error. A contact mismatch counts only if it lasts 3 samples.

| Signal | Fresh-process replays (×3) | Jittered replays (×3) | Tolerance |
|---|---|---|---|
| `ee_pos` | 0 | 7.9e-5 m | 1e-3 m |
| `gripper` | 0 | 1.9e-5 m | 2e-4 m |
| `contact.left`, `.right` | 0 | 0 | flip lasting 3 samples |
| `cube_pos` | 0 | 5.6e-5 m | 1e-3 m |

### Catching corrupted demonstrations

`corrupt` copies a dataset and changes only its `action` column. The reference trace is left intact.

```bash
.venv/bin/python audit.py corrupt data/audit/clean data/audit/delay1 --delay 1      # gripper command 1 frame late
.venv/bin/python audit.py corrupt data/audit/clean data/audit/delay55 --delay 55    # 55 frames (1.1 s) late
.venv/bin/python audit.py corrupt data/audit/clean data/audit/achieved --achieved   # xyz = achieved observation.ee_pos
```

| Episode | Verdict | Cube rise, recorded / replayed | First divergence |
|---|---|---|---|
| clean | `REPRODUCED` | 12.7 / 12.7 cm | none; every error is 0 |
| gripper 1 frame late | `OUTCOME ONLY` | 12.7 / 12.8 cm | 2.42 s, `gripper`: 0.0364 vs 0.0367 m |
| gripper 55 frames late | `NOT REPRODUCED` | 12.7 / 0.5 cm | 2.42 s, `gripper`: 0.0364 vs 0.0367 m |
| commanded xyz = achieved | `NOT REPRODUCED` | 12.7 / 0.5 cm | 0.12 s, `ee_pos`: 1.4 mm apart |

The audit measures symptoms: which signal departed, and when. It does not report causes. In these copies the cause is known, so they show what each defect looks like.

A one-frame gripper delay does not change the grasp. Finger contact starts one sample later, which is too short to count as a contact divergence, and the cube still rises 12.8 cm. Only the gripper position exceeds its tolerance.

Contact onset follows the delay almost sample for sample. Delays of 3, 10 and 45 frames move it by 3, 9–10 and 45 samples. The lift still succeeds up to 50 frames. At 55 frames the left finger never touches the cube, and the cube stays on the table. A likely reason, not tested: the squeeze phase lasts 45 frames, so a later close still catches the cube early in the lift, until the fingers have risen too far.

When the achieved pose replaces the command, `ee_pos` departs within 0.12 s and the cube is never lifted. A likely reason, not tested: each command is where the recorded arm already was, so the IK error stays small and the arm falls further behind at every step.

## Tactile skin

Each YAM fingertip carries a 16 × 16 taxel grid (10 × 10 mm) using MuJoCo's native `tactile` sensor. The taxels sit on a virtual 1.5 mm gel layer over the rigid pad, and each one reports how far that gel is pressed in (mm). The viewer's **Tactile** folder shows both pads as heatmaps with a rolling grip-force plot, and the taxels appear as colored points on the fingertips. Recording adds `observation.tactile.left` and `observation.tactile.right`, each 16 × 16 float32. Darker blue means deeper compression.

The gel layer exists because a rigid box-on-box contact patch is smaller than the taxel spacing, so taxels on the bare face rarely land inside it. G1's stock hand has no skin.

## Handheld grippers on a tabletop

`octeleop/tabletop.py` puts two official [specialist](https://github.com/specialist-ai/specialist_description) handheld grippers (MIT, MuJoCo MJCF with convex finger hulls) over a desk, the way a person holds them. There is no robot arm. Each gripper is welded to a mocap setpoint, and each fingertip's curved grip tape carries a 16 × 16 tactile patch, ray-cast onto the tape. The 20 taxels that miss the rounded tip read 0. The room, physics settings and episode files follow specialist_sim. The desk top is at 0.70 m, and a hand's state is [base-tag position, wxyz, openness (rad)] at 100 Hz, so a specialist_sim episode replays with no offset.

```bash
python -m octeleop.tabletop out.mp4   # scripted episode: right hand puts the cube on the tape, left hand lifts the tube
```

This writes `out.npz` (specialist_sim's episode layout) and `out.mp4`. The video shows the desk, the right wrist camera, and all four fingertip maps with each tip's contact force.

The gripper is welded to its setpoint instead of being a mocap body's child. A mocap child has no velocity, and MuJoCo friction acts on velocity, so the fingers would slide past a squeezed cube while the hand rises.

## PolyUMI gripper in mjlab

![PolyUMI in mjlab](docs/polyumi-ego.gif)

The PolyUMI CAD is published only on Onshape, so its meshes are not in this repository. Export the gripper assembly from Onshape as one GLB, then convert it once:

```bash
python -m octeleop.polyumi "PolyUMI Gripper.glb"     # writes .cache/polyumi/polyumi.xml and meshes/
python teleop.py --robot polyumi --serial <serial>      # Quest teleop on the desk, Viser view
python render.py polyumi                                # docs/polyumi-ego.gif
```

The converter keeps Onshape's assembly frame and colors, and splits the GLB's parts onto seven bodies. The left finger is PolyTouch: its finger shell, mirror, acrylic window and camera board move together. The right finger is a fin-ray soft finger. Each finger holder is a rack driven by a sector gear. Each gear's crank pin links to the T-shaped trigger, so pulling the trigger back closes both fingers along x. In MJCF, `left_finger` is the only free joint: travel from closed (0) to the assembly's open pose (0.0274 m). The right finger, both gears, the trigger and both links follow it through joint equalities. The gear ratio is the 25.7 mm pitch radius. The trigger and link motions are quartic fits to the crank-link geometry, and the link ends stay on the crank pins to within 0.2 mm. The trigger travels 20 mm from open to closed.

Collision uses convex hulls of the finger shell, the soft finger, both holders and the base plates. PolyTouch's window carries a 16 × 16 tactile patch, `observation.tactile.left`, spanning 103 × 24 mm. The soft finger has no skin, as on the real gripper. The `gopro` camera sits at the lens faceplate, and `tcp` is PolyUMI's tool point: the fingertip midpoint on the fingers' upper surface, with optical axes (z forward, x right, y down). In mjlab there is no arm. The gripper rides an x/y/z slide mount over specialist_sim's desk with its fingers pointing down, and the IK drives `grasp_site`.

These are measured, not taken from PolyUMI's calibration. In this GLB the fingertips are 211 mm in front of the GoPro faceplate. PolyUMI's `T_gopro_to_fingertip` puts them 259 − 5 = 254 mm in front, so the exported finger version may differ from the one calibrated. The 70.7 mm drop from lens to finger top matches the CAD (70.4 mm).

## Render the previews

`render.py` replays scripted controller input, captures mjlab Viser in headless Chromium, and writes 960 × 540 GIFs to `docs/`.

```bash
uv pip install --python .venv/bin/python playwright
.venv/bin/python -m playwright install chromium
.venv/bin/python render.py        # or: render.py yam / render.py g1
```

## Control

Both demos track a 3D position target with one damped least-squares IK step per control step. Orientation is not tracked.

| Symbol | Meaning |
|---|---|
| $q \in \mathbb{R}^n$ | arm joint positions |
| $p(q) \in \mathbb{R}^3$ | tracked frame position (`grasp_site` or `right_palm`) |
| $J(q) = \partial p / \partial q \in \mathbb{R}^{3 \times n}$ | translational Jacobian |
| $h \in \mathbb{R}^3$ | right Touch position, headset frame |
| $\underline q, \bar q$ | joint limits |

### Target

Holding the side grip engages a clutch. At engagement time $t_0$, the clutch latches $p(q_{t_0})$ and $h_{t_0}$. While engaged, the target follows the controller displacement:

```math
p^\star = p(q_{t_0}) + R\,(h - h_{t_0}),
\qquad
R = \begin{bmatrix} 0 & 0 & -1 \\ -1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}.
```

$R$ maps headset axes to world axes. Releasing the grip freezes $p^\star$.

### IK step

The task error is $e = p^\star - p(q)$. Removing it in one step requires $J\Delta q = e$. Two terms regularize this least-squares problem: damping and soft joint limits.

```math
\min_{\Delta q}\; \lVert J\Delta q - e \rVert^2 + w_\ell^2 \lVert S(\Delta q - r) \rVert^2 + \lambda^2 \lVert \Delta q \rVert^2 .
```

Here $`r_i = \min(0, \bar q_i - q_i) + \max(0, \underline q_i - q_i)`$ is the limit violation, and $`S = \mathrm{diag}(\mathbf{1}[r_i \neq 0])`$ keeps only violated joints. Setting the gradient to zero gives

```math
\boxed{\big(J^\top J + w_\ell^2 S + \lambda^2 I\big)\,\Delta q = J^\top e + w_\ell^2 S\, r.}
```

The step is clipped and sent to the position actuators as $`q^{\mathrm{des}} = q + \mathrm{clip}(\Delta q, \pm\Delta q_{\max})`$. MuJoCo then integrates the forward dynamics.

### Gripper (YAM)

The index trigger $u \in [0, 1]$ sets the left finger target. A coupling drives the right finger.

```math
q^{\mathrm{des}}_{\mathrm{finger}} = s_{\mathrm{open}}(1 - u).
```

### Parameters

| | frame | $\lambda$ | $w_\ell$ | $\Delta q_{\max}$ | $s_{\mathrm{open}}$ |
|---|---|---|---|---|---|
| YAM | `grasp_site` | 0.05 | 0.1 | 0.12 rad | 0.037 m |
| G1 right arm | `right_palm` | 0.035 | 0.1 | 0.12 rad | – |

The stock G1 hand moves rigidly with the wrist. Both robots are gravity-compensated so the position servo has no static tracking error.

[mjlab](https://github.com/mujocolab/mjlab) · [RAIL Oculus Reader](https://github.com/rail-berkeley/oculus_reader)
