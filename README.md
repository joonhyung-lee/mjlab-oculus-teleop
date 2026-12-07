# mjlab Oculus Teleop

Control a simulated YAM arm with a Quest 2 right Touch controller over USB. The PC runs mjlab and serves a Viser browser view.

![YAM picks up a cube from the operator's viewpoint](docs/yam-ego.gif)

**YAM cube lift.** Operator-eye view with an external inset. Scripted Quest input lifts the cube about 13 cm.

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

[mjlab](https://github.com/mujocolab/mjlab) · [RAIL Oculus Reader](https://github.com/rail-berkeley/oculus_reader)
