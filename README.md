# mjlab Oculus Teleop

Teleoperate simulated robots with Quest 2 Touch controllers. Use the Ubuntu mjlab workflow for LeRobot datasets and replay audits, or use the macOS WebXR workflow to stack cubes with both ALOHA arms and record an MP4.

**TL;DR**
- **Teleop.** The grip clutches the hand's 6-DoF pose and the trigger closes the gripper. A Viser view runs in the browser.
- **Embodiments.**
  - YAM arm
  - Unitree G1 right arm
  - PolyUMI handheld gripper, converted from its Onshape CAD
  - specialist handheld grippers, two of them on a tabletop
- **Data.** A LeRobotDataset v3.0 at 50 Hz: pose actions with 6D rotation, wrist and external cameras, 16×16 tactile maps. HG-DAgger is built in.
- **Audit.** `audit.py` re-executes a recorded episode and reports `REPRODUCED`, `OUTCOME ONLY` or `NOT REPRODUCED`, with the first divergence.

## Videos

| YAM cube lift | PolyUMI on the desk |
|---|---|
| ![YAM](docs/yam-ego.gif) | ![PolyUMI](docs/polyumi-ego.gif) |
| **G1 right-arm reach** | **Two specialist grippers, 4 tactile tips** ([mp4](docs/tabletop.mp4)) |
| ![G1](docs/g1-ego.gif) | ![specialist tabletop](docs/tabletop.gif) |

## Ubuntu mjlab quick start

On Ubuntu x86_64, enable [Quest Developer Mode](https://developers.meta.com/vr/documentation/native/android/mobile-device-setup/), plug the headset in by USB, and approve USB debugging.

```bash
git clone https://github.com/joonhyung-lee/mjlab-oculus-teleop.git && cd mjlab-oculus-teleop
bash setup.sh --install-only          # once: uv, mjlab, lerobot, the Quest app
bash setup.sh                         # live YAM teleop; open the Viser URL it prints
ROBOT=g1 bash setup.sh --smoke        # no headset: physics check
```

`bash setup.sh --reader` prints the raw controller input. With several USB devices, pick one with `ANDROID_SERIAL=<serial>`. Press **Ctrl+C** to exit.

The setup run puts the environment in `.venv/`. After that, call the scripts directly:

```bash
.venv/bin/python teleop.py --robot yam --serial <serial>                         # teleop (yam | g1 | polyumi)
.venv/bin/python teleop.py --robot yam --serial <serial> --record data/yam-lift  # A save, B discard
.venv/bin/python teleop.py --robot yam --serial <serial> --record data/dagger --policy <pretrained_model>
.venv/bin/python audit.py example data/audit/clean && .venv/bin/python audit.py check data/audit/clean
```

PolyUMI needs its CAD once. Export the gripper assembly from [Onshape](https://cad.onshape.com/documents/51445b7d15b8d189878323f1) as one GLB, then run `python -m octeleop.polyumi "PolyUMI Gripper.glb"`.

## macOS ALOHA cube stacking

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [cloudflared](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/downloads/). From the cloned repository, run:

```bash
bash setup.sh --webxr
```

1. Wait for **Send to Quest from your Mac or phone** in the terminal. The public hostname can take time to resolve after Cloudflare registers the tunnel.
2. Open the link on your Mac or phone. Sign in to the Meta account on your Quest and select the headset.
3. In Quest Browser, select **Start VR**.

| Quest control | Action |
|---|---|
| Side grip on either controller | Hold to move the corresponding arm. Let go to reposition your hand. |
| Index trigger on either controller | Close the corresponding gripper. |
| Left X or Y | Reset both arms and both cubes. |
| Right A | Start recording. Press again to save the MP4. |

Stack the two 40 mm OCBench cubes in the marked area. Both grippers point down at the table. The scene persists through idle time, controller disconnects, and WebXR session restarts while the server runs. X or Y resets the running scene.

MP4 recordings contain the simulation view, trigger levels, and reset count. The terminal prints the saved path under `recordings/`. Stop recording with A or exit with **Ctrl+C** to finalize the file. Use `--record` to start recording after connection or `--record-dir DIR` to change the output folder.

For a wired connection, enable Quest Developer Mode, connect a USB data cable, and approve USB debugging in the headset. Run `bash setup.sh --webxr --usb` and open the printed `http://localhost:…` URL in Quest Browser. For a Mac-only preview, run `bash setup.sh --webxr --local`.

The WebXR launcher installs CPU MuJoCo 3.11.0 in its own environment and loads the dylib from that wheel on macOS. This avoids the [MuJoCo package collision that affected fresh mjlab 1.6.0 installs](https://github.com/mujocolab/mjlab/releases/tag/v1.6.1). The Cloudflare path retries startup failures and prints the headset URL after an HTTPS probe reaches the local server. The browser sends each reset or recording press with an ID so retrying a request does not repeat the action.

## What's inside

| Path | What it does |
|---|---|
| `teleop.py` | Quest stream → clutch → IK → mjlab env, with an optional recorder and policy |
| `audit.py` | `example`, `check`, `view`, `corrupt` and `calibrate` for the replay audit |
| `render.py` | Viser previews in `docs/*.gif` from scripted controller input |
| `octeleop/envs.py` | Robot registry: YAM, G1 and PolyUMI on a 6-DoF mount over the desk |
| `octeleop/polyumi.py` | Onshape GLB → MJCF, with the rack-gear-trigger linkage, the PolyTouch skin and the GoPro camera |
| `octeleop/tabletop.py` | Two specialist grippers on specialist_sim's desk, in its episode format. `python -m octeleop.tabletop out.mp4` |
| `octeleop/tactile.py` | MuJoCo `tactile` taxel patches and the skin reader |
| `octeleop/webxr/` | ALOHA scene and IK, Quest Browser input and video, HTTPS and USB transport, and local MP4 recording |

## Docs

- [Recording, DAgger and replay audit](docs/recording.md): dataset keys, verdicts, tolerances, corrupted-demo cases
- [Handheld grippers](docs/handheld.md): the specialist tabletop, the PolyUMI conversion, and a calibration mismatch
- [Control and tactile](docs/control.md): the clutch and IK math, parameters, the gel skin, rendering
- [ALOHA and OCBench asset sources](octeleop/webxr/assets/README.md)

[mjlab](https://github.com/mujocolab/mjlab) · [RAIL Oculus Reader](https://github.com/rail-berkeley/oculus_reader) · [specialist_description](https://github.com/specialist-ai/specialist_description)
