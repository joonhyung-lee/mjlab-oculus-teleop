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
| `observation.tactile.left`, `.right` | 24×6 / – | gel compression per taxel (mm), YAM only |
| `observation.images.wrist` | 240×320×3 video | D405 wrist camera / head camera |
| `observation.images.external` | 240×320×3 video | fixed world camera |
| `action` | 4 / 3 | commanded target $p^\star$ (+ gripper opening for YAM) |
| `action.joint` | 8 / 29 | joint position targets after IK |
| `complementary_info.is_intervention` | 1 | 1 while the grip is held |

Each frame pairs the observation before a control step with the action applied in it. Train with LeRobot as usual, for example `lerobot-train --dataset.repo_id=local/yam-lift --dataset.root=data/yam-lift --policy.type=act`.

### Human-gated DAgger

`--policy` runs a LeRobot checkpoint while the grip is released. Holding the grip takes over through the clutch from wherever the policy left the hand; releasing it hands control back and flushes the policy's queued action chunk. The intervention flag marks the human frames, as in HG-DAgger [(Kelly et al., 2019)](https://arxiv.org/abs/1810.02890).

```bash
.venv/bin/python teleop.py --robot yam --serial <serial> \
  --policy outputs/train/act/checkpoints/last/pretrained_model --record data/yam-dagger
```

## Tactile skin

Each YAM finger pad carries a 24 × 6 taxel grid using MuJoCo's native `tactile` sensor. The taxels sit on a virtual 1.5 mm gel layer over the rigid pad, and each one reports how far that gel is pressed in (mm). The viewer's **Tactile** folder shows both pads as heatmaps with a rolling grip-force plot, and the taxels appear as colored points on the fingertips. Recording adds `observation.tactile.left` and `observation.tactile.right`, each 24 × 6 float32.

The gel layer exists because a rigid box-on-box contact patch is smaller than the taxel spacing, so taxels on the bare face rarely land inside it. G1's stock hand has no skin.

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
