"""Replay audit: re-execute a recorded episode's actions from its saved initial state and compare to its reference trace."""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from octeleop.quest import Frame, controller_offset

SIGNALS = ("ee_pos", "ee_rot6d", "gripper", "contact.left", "contact.right", "cube_pos")
UNITS = {"ee_pos": "m", "ee_rot6d": "", "gripper": "m", "contact.left": "", "contact.right": "", "cube_pos": "m"}
TOL = {
    "ee_pos": 1e-3,
    "ee_rot6d": 1e-3,
    "gripper": 2e-4,
    "contact.left": 0.5,
    "contact.right": 0.5,
    "cube_pos": 1e-3,
}  # see calibrate()
PERSIST = 3  # samples a difference must last before it counts as a divergence
LIFT = 0.05  # final cube height above its lowest point, m, that counts as a lift
JITTER = 1e-5  # std of the initial-qpos noise calibrate() uses to stand in for cross-machine float differences


class ScriptedStream:
    """Stands in for QuestStream: one scripted frame per sample(); a new generation on every grip press."""

    def __init__(self, frames):
        self.frames, self.index, self.generation, self.held = frames, 0, 0, False

    def sample(self):
        frame = self.frames[self.index]
        self.index += 1
        grip = frame is not None and frame.grip
        if grip and not self.held:
            self.generation += 1
        self.held = grip
        return frame, self.generation


def lift_plan(teleop):
    """Quest frames (grip held throughout) that hover over the cube, descend open, squeeze, lift, hold, then press A."""
    tip = np.array(teleop.tip())
    cx, cy, _ = teleop.env.scene["cube"].data.root_link_pos_w[0].tolist()
    legs = [((cx, cy, 0.135), 0.0, 60), ((cx, cy, 0.045), 0.0, 60), ((cx, cy, 0.045), 1.0, 45)]
    legs += [((cx, cy, 0.185), 1.0, 70), ((cx, cy, 0.185), 1.0, 25)]
    frames, start = [], tip
    for goal, trigger, steps in legs:
        goal = np.array(goal)
        for s in range(1, steps + 1):
            frames.append(Frame(controller_offset(start + (goal - start) * s / steps - tip), True, trigger))
        start = goal
    frames[-1] = Frame(frames[-1].xyz, True, 1.0, a=True)
    return frames


def record_example(root, robot="yam"):
    """Record one scripted episode through the live session loop (Quest clutch, Recorder) into a new dataset."""
    from octeleop.envs import ROBOTS
    from octeleop.record import Recorder
    from octeleop.session import Teleop, run

    teleop = Teleop(ROBOTS[robot], "cpu")
    recorder = Recorder(Path(root), teleop, robot)
    try:
        frames = lift_plan(teleop)
        run(teleop, ScriptedStream(frames), recorder=recorder, steps=len(frames), realtime=False)
    finally:
        recorder.close()
        teleop.env.close()


def load(root, episode=0):
    """Actions through the training-facing LeRobotDataset loader; initial state and reference trace from the companion."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    ds = LeRobotDataset(f"local/{root.name}", root=root, episodes=[episode], video_backend="pyav")
    items = [ds[i] for i in range(len(ds))]
    if [int(x["episode_index"]) for x in items] != [episode] * len(items):
        raise ValueError(f"loader returned frames from other episodes than {episode}")
    if [int(x["frame_index"]) for x in items] != list(range(len(items))):
        raise ValueError("loader frames are not in order")
    actions = np.stack([x["action"].numpy() for x in items])
    info = json.loads((root / "meta/replay/info.json").read_text())
    with np.load(root / f"meta/replay/episode_{episode:06d}.npz") as npz:
        init = {k.removeprefix("init."): npz[k] for k in npz.files if k.startswith("init.")}
        trace = {k.removeprefix("trace."): npz[k] for k in npz.files if k.startswith("trace.")}
    if len(trace["ee_pos"]) != len(actions) + 1:
        raise ValueError(f"reference trace has {len(trace['ee_pos'])} samples for {len(actions)} actions")
    return info, init, actions, trace


def replay(info, init, actions):
    """Fresh env, restored initial state, one env step per action at the recorded step_dt; returns the achieved trace."""
    import torch

    from octeleop.envs import ROBOTS
    from octeleop.session import Teleop

    torch.set_grad_enabled(False)
    teleop = Teleop(ROBOTS[info["robot"]], "cpu")
    try:
        if not np.isclose(teleop.env.step_dt, info["step_dt"]) or teleop.env.cfg.decimation != info["decimation"]:
            raise ValueError(f"env runs at {teleop.env.step_dt} s / {teleop.env.cfg.decimation}, recording at {info}")
        teleop.restore(init)
        states = [teleop.probe()]
        for action in actions:
            ended = teleop.step(action.tolist())
            states.append(teleop.probe())
            if ended:
                break
    finally:
        teleop.env.close()
    return {key: np.stack([s[key] for s in states]) for key in states[0]}


def errors(ref, rep):
    """Per-signal error at each shared sample: Euclidean distance for positions, absolute difference otherwise."""
    n = min(len(ref["ee_pos"]), len(rep["ee_pos"]))
    out = {}
    for key in SIGNALS:
        diff = np.asarray(ref[key][:n], float) - np.asarray(rep[key][:n], float)
        out[key] = np.linalg.norm(diff, axis=-1) if diff.ndim > 1 else np.abs(diff)
    return out


def rise(trace):
    """Final cube height above its lowest point; the cube spawns slightly above the table and settles first."""
    return float(trace["cube_pos"][-1, 2] - trace["cube_pos"][:, 2].min())


@dataclass
class Report:
    step_dt: float
    samples: tuple  # (recorded, replayed)
    outcome: tuple  # (recorded lifted, replayed lifted)
    rise: tuple  # final cube rise, m, (recorded, replayed)
    max_error: dict
    onsets: dict  # signal -> first sample of a persistent divergence
    first: dict | None  # earliest persistent divergence over all signals

    @property
    def outcome_match(self):
        return self.outcome[0] == self.outcome[1]

    @property
    def trajectory_match(self):
        return self.first is None and self.samples[0] == self.samples[1]

    @property
    def verdict(self):
        if self.trajectory_match and self.outcome_match:
            return "REPRODUCED"
        return "OUTCOME ONLY" if self.outcome_match else "NOT REPRODUCED"

    def text(self):
        word = {True: "lifted", False: "not lifted"}
        recorded, replayed = (f"{word[o]} ({r * 100:+.1f} cm)" for o, r in zip(self.outcome, self.rise))
        outcome = "match" if self.outcome_match else "MISMATCH"
        trajectory = "match" if self.trajectory_match else "DIVERGED"
        samples = f"{self.samples[0]} recorded / {self.samples[1]} replayed samples"
        lines = [
            f"verdict     {self.verdict}",
            f"outcome     recorded {recorded}, replayed {replayed}: {outcome}",
            f"trajectory  {trajectory} ({samples}, tolerance held {PERSIST} samples)",
        ]
        if self.first:
            f = self.first
            lines.append(
                f"first       t={f['time']:.2f} s (sample {f['sample']}) {f['signal']}: "
                f"recorded {fmt(f['recorded'])}, replayed {fmt(f['replayed'])} {UNITS.get(f['signal'], '')}".rstrip()
            )
        if self.onsets:
            lines.append("diverged    " + ", ".join(f"{k} at {t * self.step_dt:.2f} s" for k, t in self.onsets.items()))
        lines.append("max error   " + ", ".join(f"{k} {v:.2g}" for k, v in self.max_error.items()))
        return "\n".join(lines)


def fmt(value):
    value = np.atleast_1d(np.asarray(value, float))
    return "(" + ", ".join(f"{v:.4f}" for v in value) + ")" if value.size > 1 else f"{value[0]:.4f}"


def compare(ref, rep, step_dt, tol=TOL):
    """Outcome (cube lifted or not) and trajectory (first signal whose error stays above tolerance) comparison."""
    err = errors(ref, rep)
    onsets = {}
    for key in SIGNALS:
        held = np.flatnonzero(np.convolve(err[key] > tol[key], np.ones(PERSIST, int), "valid") == PERSIST)
        if held.size:
            onsets[key] = int(held[0])
    first = None
    if onsets:
        key = min(onsets, key=onsets.get)
        t = onsets[key]
        first = {"sample": t, "time": t * step_dt, "signal": key, "recorded": ref[key][t], "replayed": rep[key][t]}
    n = (len(ref["ee_pos"]), len(rep["ee_pos"]))
    if first is None and n[0] != n[1]:
        t = min(n) - 1
        first = {"sample": t, "time": t * step_dt, "signal": "episode end", "recorded": n[0], "replayed": n[1]}
    up = (rise(ref), rise(rep))
    outcome = (up[0] > LIFT, up[1] > LIFT)
    return Report(step_dt, n, outcome, up, {k: float(v.max()) for k, v in err.items()}, onsets, first)


def audit(root, episode=0):
    """Load, replay in a fresh env, compare. Returns (report, reference trace, replayed trace)."""
    info, init, actions, ref = load(root, episode)
    rep = replay(info, init, actions)
    return compare(ref, rep, info["step_dt"]), ref, rep


def calibrate(root, episode=0, runs=3, jitter=JITTER, seed=0):
    """Largest per-signal error over clean replays with the initial qpos jittered by `jitter` (std, rad or m).
    Exact clean replays are bit-identical here, so jitter stands in for cross-machine float differences."""
    info, init, actions, ref = load(root, episode)
    rng = np.random.default_rng(seed)
    worst = dict.fromkeys(SIGNALS, 0.0)
    for _ in range(runs):
        noisy = {**init, "qpos": init["qpos"] + rng.normal(0, jitter, init["qpos"].shape).astype(init["qpos"].dtype)}
        for key, err in errors(ref, replay(info, noisy, actions)).items():
            worst[key] = max(worst[key], float(err.max()))
    return worst


def corrupt(src, dst, kind, delay=1):
    """Copy a dataset and damage its action column only: 'delay' lags the gripper command by `delay` frames,
    'achieved' replaces the commanded pose with the achieved observation.ee_pos and ee_rot6d. The reference trace stays intact."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    shutil.copytree(src, dst)
    for path in sorted(Path(dst, "data").rglob("*.parquet")):
        table = pq.read_table(path)
        action = np.stack(table["action"].to_numpy(zero_copy_only=False)).astype(np.float32)
        episodes = table["episode_index"].to_numpy()
        for episode in np.unique(episodes):
            rows = np.flatnonzero(episodes == episode)
            if kind == "delay":
                gripper = action[rows, -1]
                action[rows, -1] = np.concatenate([np.repeat(gripper[:1], delay), gripper])[: len(rows)]
            elif kind == "achieved":
                for cols, key in ((slice(0, 3), "observation.ee_pos"), (slice(3, 9), "observation.ee_rot6d")):
                    action[rows, cols] = np.stack(table[key].to_numpy(zero_copy_only=False))[rows]
            else:
                raise ValueError(kind)
        column = pa.array(action.tolist(), type=table.schema.field("action").type)
        pq.write_table(table.set_column(table.schema.get_field_index("action"), "action", column), path)


def _self_check():
    t = np.arange(10, dtype=float)
    ref = {"ee_pos": np.zeros((10, 3)), "ee_rot6d": np.zeros((10, 6)), "gripper": t * 0, "cube_pos": np.zeros((10, 3))}
    ref |= {"contact.left": t * 0, "contact.right": t * 0}
    rep = {k: v.copy() for k, v in ref.items()}
    rep["gripper"][[2, 6, 7, 8]] = 0.01  # one blip, then a held divergence from sample 6
    report = compare(ref, rep, 0.02)
    assert report.first["signal"] == "gripper" and report.first["sample"] == 6, report.first
    assert report.onsets == {"gripper": 6}
    assert report.outcome_match and report.verdict == "OUTCOME ONLY"
    assert compare(ref, ref, 0.02).verdict == "REPRODUCED"


def view(report, ref, rep, robot="yam", port=8080, offset=0.5):
    """Viser: recorded (left) and replayed (right, +y offset) executions on one timeline slider; jump to divergence."""
    import time

    import mujoco
    import viser
    from mjlab.viewer.viser.scene import MjlabViserScene

    from octeleop.envs import ROBOTS, make_env

    env = make_env(ROBOTS[robot], "cpu")
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    server = viser.ViserServer(host="127.0.0.1", port=port, label="Replay audit")
    scene = MjlabViserScene(server, model, num_envs=2)
    scene.create_scene_gui(camera_distance=1.6, camera_azimuth=180.0, camera_elevation=20.0)
    shift = np.array([0.0, offset, 0.0])
    server.scene.add_label("/label/recorded", "recorded", position=(0.3, 0.0, 0.45))
    server.scene.add_label("/label/replayed", "replayed", position=(0.3, offset, 0.45))
    last = min(len(ref["qpos"]), len(rep["qpos"])) - 1
    with server.gui.add_folder("Audit"):
        server.gui.add_markdown(
            "\n\n".join(f"**{line[:11].strip()}** {line[12:]}" for line in report.text().splitlines())
        )
        slider = server.gui.add_slider("t (sample)", min=0, max=last, step=1, initial_value=0)
        play = server.gui.add_checkbox("Play", initial_value=False)
        jump = server.gui.add_button("Jump to first divergence", disabled=report.first is None)
        values = server.gui.add_markdown("")

    def pose(trace, t):
        data.qpos[:] = trace["qpos"][t]
        mujoco.mj_kinematics(model, data)
        return data.xpos.copy(), data.xmat.reshape(-1, 3, 3).copy()

    def show(t):
        (p0, r0), (p1, r1) = pose(ref, t), pose(rep, t)
        p1[1:] += shift
        scene.update_from_arrays(np.stack([p0, p1]), np.stack([r0, r1]))
        rows = [f"t = {t * report.step_dt:.2f} s", "", "| signal | recorded | replayed |", "|---|---|---|"]
        rows += [f"| {k} | {fmt(ref[k][t])} | {fmt(rep[k][t])} |" for k in SIGNALS]
        values.content = "\n".join(rows)

    slider.on_update(lambda _: show(int(slider.value)))
    jump.on_click(lambda _: setattr(slider, "value", report.first["sample"]))
    show(0)
    print(f"Viewer at http://127.0.0.1:{port} (Ctrl+C to quit)", flush=True)
    try:
        while True:
            if play.value:
                slider.value = (int(slider.value) + 1) % (last + 1)
            time.sleep(report.step_dt)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        env.close()
