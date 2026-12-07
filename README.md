# mjlab Oculus Teleop

Control the simulated YAM robot arm with a Quest 2 right Touch controller over USB. mjlab runs on the PC, and the Viser browser view shows the arm, the cube, and the commanded gripper position.

![MuJoCo replay of scripted Quest input driving YAM to grasp a cube and lift it off the floor](docs/teaser.gif)

*YAM approaches the cube, closes its gripper around it, and holds it at least 10 cm above its resting position. The MuJoCo replay uses scripted controller input through the live teleoperation control path.*

## Quick start

You need an Ubuntu x86_64 PC, a Quest 2 with a right Touch controller, and a USB data cable. The first run needs internet access and permission to install missing system packages.

1. Pair the headset in the Meta Horizon app and [enable Developer Mode](https://developers.meta.com/vr/documentation/native/android/mobile-device-setup/) with a verified Meta developer account.
2. Connect the headset over USB and approve USB debugging inside the headset.
3. Clone the repository with your GitHub credentials and run the installer.

```bash
git clone https://github.com/joonhyung-lee/mjlab-oculus-teleop.git
cd mjlab-oculus-teleop
bash setup.sh
```

4. Open the Viser URL printed in the terminal. Put on the headset, face forward, and wake the right controller.

The installer creates a local `.venv` using the pinned mjlab v1.6.0 revision and its lockfile. It selects CUDA 12.8 when it detects an NVIDIA GPU and CPU otherwise. It verifies the RAIL reader APK checksum before installing and launching the app on the selected headset. Later runs reuse the setup.

## Controls

| Right controller | Action |
| --- | --- |
| Hold the side grip and move | Move the gripper target relative to where you pressed the grip |
| Squeeze the index trigger while holding the side grip | Close the gripper proportionally |
| Release the side grip | Hold the last position and opening while you reposition your hand |

Press **Ctrl+C** in the PC terminal to exit. Tracking loss also holds the last target. The arm controls XYZ translation and wrist orientation is unconstrained. Quest right, up, and back map to robot −Y, +Z, and −X. Move your hand up about 10 cm first and check that the target axes and gripper rise together. Outside the reachable workspace, the target can move farther than the gripper.

## Verify and troubleshoot

| Command | What it checks |
| --- | --- |
| `bash setup.sh --smoke` | Runs the YAM simulation without a headset and checks that the gripper approaches a target 4 cm above its starting position |
| `bash setup.sh --install-only` | Prepares the environment and downloads the APK without connecting a headset |
| `bash setup.sh --reader` | Prints right controller position, grip, and trigger values |
| `python3 -m unittest -v test_quest` | Checks packet parsing, clutch behavior, and ADB stream timeout using the standard library |

- Run `adb devices -l` to check USB access. For multiple devices, select the headset with `ANDROID_SERIAL=<serial> bash setup.sh`.
- For `unauthorized`, approve USB debugging in the headset. If the device list is empty, check the cable and Developer Mode. For `no permissions`, check Ubuntu's Android udev rules and your user groups, then reconnect.
- If Viser stays on **Waiting for tracking**, wear the headset, wake the controller, and try `--reader`. If APK installation fails, check the ADB error for Horizon OS compatibility or policy details.

## Render the teaser

After setup, run `.venv/bin/python render_teaser.py` on a machine with a working MuJoCo OpenGL context. The script checks that the cube stays raised throughout the final hold before writing `docs/teaser.gif`. It runs without a headset.

Built with [mjlab](https://github.com/mujocolab/mjlab) and the [Berkeley RAIL Oculus Reader](https://github.com/rail-berkeley/oculus_reader).
