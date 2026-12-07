# mjlab Oculus Teleop

Control a simulated YAM arm with a Quest 2 right Touch controller over USB. The PC runs mjlab and serves a Viser browser view.

![YAM picks up a cube with a wrist-camera inset in the upper right](docs/yam-ego.gif)

**YAM cube lift.** External view with the simulated D405 wrist camera in the upper right. Scripted Quest input lifts the cube about 13 cm.

![Unitree G1 reaches and sweeps its right palm from its head camera](docs/g1-ego.gif)

**Unitree G1 preview.** Head-mounted camera with an external inset. The fixed-base simulation replays a scripted right-arm reach with the stock G1 palm.

## Run YAM teleoperation

On Ubuntu x86_64, [enable Quest Developer Mode](https://developers.meta.com/vr/documentation/native/android/mobile-device-setup/), connect a USB data cable, and approve USB debugging in the headset.

```bash
git clone https://github.com/joonhyung-lee/mjlab-oculus-teleop.git
cd mjlab-oculus-teleop
bash setup.sh
```

Open the Viser URL from the terminal. Hold the right side grip to move the arm and squeeze the index trigger to close the gripper. Release the side grip to hold the last target. Press **Ctrl+C** to exit.

Run `bash setup.sh --smoke` for a headset-free physics check or `bash setup.sh --reader` to check controller input. Use `ANDROID_SERIAL=<serial> bash setup.sh` to select a headset when multiple devices are connected.

## Render the previews

Both scripts capture mjlab Viser in headless Chromium and write 960 × 540 GIFs to `docs/`.

```bash
uv pip install --python .venv/bin/python playwright
.venv/bin/python -m playwright install chromium
.venv/bin/python render_teaser.py
.venv/bin/python render_g1.py
```

## Control

Both demos use **position-only differential IK**. The side grip anchors the measured end-effector position. While held, right Touch displacement sets a relative XYZ target.

```math
p_{target} = p_0 + (-\Delta z_h, -\Delta x_h, \Delta y_h)
```

mjlab solves a damped least-squares step using the translational Jacobian, adds soft joint-limit regularization, and caps the joint step. Position actuators follow the resulting joint targets and MuJoCo advances the forward dynamics.

```math
(J^T J + \lambda^2 I) \Delta q = J^T (p_{target} - p(q))
```

### YAM gripper

Live Quest input and the scripted cube lift target the gripper's `grasp_site`. The index trigger `u` ranges from 0 to 1 and scales the open slide position `s_open` to set the left finger target. A mechanical coupling drives the other finger.

```math
q_{finger} = s_{open}(1-u)
```

<!-- YAM tuning: s_open = 0.037 m (quest.py). IK damping = 0.05, max joint step = 0.12 rad, joint-limit weight = 0.1 (teleop.py). -->

### G1 right hand

The fixed-base preview replays scripted controller motion to move `right_palm` through the right shoulder, elbow, and wrist joints. The stock palm and fingers move rigidly with the wrist.

<!-- G1 tuning: IK damping = 0.035, max joint step = 0.12 rad, joint-limit weight = 0.1 (render_g1.py). -->

[mjlab](https://github.com/mujocolab/mjlab) · [RAIL Oculus Reader](https://github.com/rail-berkeley/oculus_reader)
