# Recording, DAgger and replay audit

`--record DIR` writes a [LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) at 50 Hz. Press **A** to save the episode or **B** to discard it; both reset the scene. An env timeout or **Ctrl+C** discards the unsaved episode.

```bash
.venv/bin/python teleop.py --robot yam --serial <serial> --record data/yam-lift
```

| Key | Shape (YAM / G1) | Contents |
|---|---|---|
| `observation.state` | 8 / 29 | joint positions |
| `observation.ee_pos` | 3 | measured `grasp_site` / `right_palm` position |
| `observation.ee_rot6d` | 6 | measured orientation, first two rotation-matrix columns |
| `observation.tactile.left`, `.right` | 16×16 / – | gel compression per taxel (mm); YAM both pads, PolyUMI `.left` only |
| `observation.images.wrist` | 240×320×3 video | D405 wrist camera / head camera |
| `observation.images.external` | 240×320×3 video | fixed world camera |
| `action` | 10 / 9 | commanded pose: $p^\star$ (m) and $C^\star$ in 6D, world frame (+ left-finger slide target, m) |
| `action.joint` | 8 / 29 | joint position targets after IK |
| `complementary_info.is_intervention` | 1 | 1 while the grip is held |

`action` is a command, never a reading. `x, y, z` is the commanded `grasp_site` / `right_palm` position in the world frame, in meters. `r00, r10, r20, r01, r11, r21` are the first two columns of the commanded orientation $C^\star$ ([control](control.md#target)). YAM's `gripper` is the commanded left-finger slide position, in meters (0 closed, 0.037 open). Frame $t$ pairs `observation.*` sampled before control step $t$ with the action held for all of step $t$ (4 physics substeps, 20 ms). Its effect first shows in frame $t+1$. The achieved states are `observation.ee_pos`, `observation.ee_rot6d` and `observation.state`. `meta/replay/` holds what the [replay audit](#audit-a-demonstration-replay) needs.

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

`audit.py calibrate DIR` runs clean replays and reports the largest error for each signal. Three replays in fresh processes on CPU were bit-identical to the recording, so they show no spread. To stand in for float differences across machines, three further replays start from an initial `qpos` jittered with σ = 1e-5. Each tolerance is at least 6× the largest jittered error. A contact mismatch counts only if it lasts 3 samples.

| Signal | Fresh-process replays (×3) | Jittered replays (×3) | Tolerance |
|---|---|---|---|
| `ee_pos` | 0 | 2.5e-5 m | 1e-3 m |
| `ee_rot6d` | 0 | 1.5e-4 | 1e-3 |
| `gripper` | 0 | 3.5e-5 m | 2e-4 m |
| `contact.left`, `.right` | 0 | 0 | flip lasting 3 samples |
| `cube_pos` | 0 | 3.2e-5 m | 1e-3 m |

### Catching corrupted demonstrations

`corrupt` copies a dataset and changes only its `action` column. The reference trace is left intact.

```bash
.venv/bin/python audit.py corrupt data/audit/clean data/audit/delay1 --delay 1      # gripper command 1 frame late
.venv/bin/python audit.py corrupt data/audit/clean data/audit/delay55 --delay 55    # 55 frames (1.1 s) late
.venv/bin/python audit.py corrupt data/audit/clean data/audit/achieved --achieved   # pose = achieved observation.ee_pos, ee_rot6d
```

| Episode | Verdict | Cube rise, recorded / replayed | First divergence |
|---|---|---|---|
| clean | `REPRODUCED` | 12.4 / 12.4 cm | none; every error is 0 |
| gripper 1 frame late | `OUTCOME ONLY` | 12.4 / 12.4 cm | 2.42 s, `gripper`: 0.0364 vs 0.0367 m |
| gripper 55 frames late | `NOT REPRODUCED` | 12.4 / 0.5 cm | 2.42 s, `gripper`: 0.0364 vs 0.0367 m |
| commanded pose = achieved | `NOT REPRODUCED` | 12.4 / 0.5 cm | 0.10 s, `ee_rot6d`; `ee_pos` one sample later |

The audit measures symptoms: which signal departed, and when. It does not report causes. In these copies the cause is known, so they show what each defect looks like.

A one-frame gripper delay does not change the grasp. Finger contact starts one sample later, which is too short to count as a contact divergence, and the cube still rises 12.4 cm. The gripper position leaves its tolerance first (2.42 s), and the hand orientation follows at 2.62 s, while the fingers squeeze the cube.

Contact onset follows the delay almost sample for sample. Delays of 3, 10 and 45 frames move it by 3, 10 and 45 samples. The lift still succeeds up to 50 frames. At 55 frames the left finger never touches the cube, and the cube stays on the table. A likely reason, not tested: the squeeze phase lasts 45 frames, so a later close still catches the cube early in the lift, until the fingers have risen too far.

When the achieved pose replaces the command, `ee_rot6d` departs at 0.10 s, `ee_pos` at 0.12 s, and the cube is never lifted. A likely reason, not tested: each command is where the recorded arm already was, so the IK error stays small and the arm falls further behind at every step.
