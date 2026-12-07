# mjlab Oculus Teleop

Control a simulated YAM arm with a Quest 2 right Touch controller over USB. The PC runs mjlab and serves a Viser browser view.

![YAM picks up a cube from the operator's viewpoint](docs/yam-ego.gif)

**YAM cube lift.** Operator-eye view rendered with mjlab. Scripted Quest input lifts the cube about 13 cm. [External view](docs/teaser.gif)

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

After setup, with a working MuJoCo OpenGL context, run `.venv/bin/python render_teaser.py` for YAM or `.venv/bin/python render_g1.py` for G1. Both use mjlab's offscreen renderer with MuJoCo and write GIFs to `docs/`.

[mjlab](https://github.com/mujocolab/mjlab) · [RAIL Oculus Reader](https://github.com/rail-berkeley/oculus_reader)
