"""Right Touch input: parse the RAIL Quest APK's ADB log stream and clutch it into a 6-DoF target. Meters.

Orientations travel as the 6D representation of Zhou et al. (2019): the first two columns of the rotation matrix.
It is continuous, unlike quaternions or Euler angles, so it is what the dataset and policies see.
"""

import math
import subprocess
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

TRACKING_TIMEOUT = 0.35
GRIPPER_OPENING = 0.037


@dataclass(frozen=True)
class Frame:
    """One right Touch sample. rot is the row-major 3x3 controller orientation in the headset frame."""

    xyz: tuple[float, float, float]
    grip: bool
    trigger: float
    a: bool = False  # save episode
    b: bool = False  # discard episode
    rot: tuple | None = None


def parse_frame(line):
    poses, separator, keys = line.strip().partition("&")
    if not separator:
        return None
    buttons = keys.split(",")
    if "R" not in buttons:
        return None
    for item in poses.split("|"):
        side, _, values = item.partition(":")
        if side != "r":
            continue
        try:
            matrix = [float(value) for value in values.split()]
            trigger = float("RTr" in buttons)
            for token in buttons:
                if token.startswith("rightTrig "):
                    trigger = float(token.removeprefix("rightTrig "))
        except ValueError:
            return None
        if len(matrix) != 16 or not all(map(math.isfinite, matrix)):
            return None
        if not math.isfinite(trigger):
            return None
        return Frame(
            (matrix[3], matrix[7], matrix[11]),
            "RG" in buttons,
            min(1.0, max(0.0, trigger)),
            "A" in buttons,
            "B" in buttons,
            (*matrix[0:3], *matrix[4:7], *matrix[8:11]),
        )
    return None


class QuestStream:
    def __init__(self, serial):
        self.serial = serial
        self.lock = threading.Lock()
        self.latest = None
        self.updated = 0.0
        self.generation = 0
        self.pressed = {"a": False, "b": False}

    def __enter__(self):
        self.proc = subprocess.Popen(
            ["adb", "-s", self.serial, "logcat", "-T", "1", "-v", "raw", "wE9ryARX:V", "*:S"],
            stdout=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            if "&" not in line:
                continue
            frame = parse_frame(line)
            now = time.monotonic()
            with self.lock:
                # A release, dropped hand or long gap may happen between sim steps.
                if self.latest is None or frame is None or not frame.grip or now - self.updated > TRACKING_TIMEOUT:
                    self.generation += 1
                self.latest, self.updated = frame, now
                # A tap can be shorter than a slow sim step; hold it until sample() reports it.
                if frame is not None:
                    self.pressed = {"a": self.pressed["a"] or frame.a, "b": self.pressed["b"] or frame.b}

    def sample(self):
        if self.proc.poll() is not None:
            raise RuntimeError("ADB stream ended. Reconnect the headset and rerun setup.sh.")
        with self.lock:
            fresh = time.monotonic() - self.updated <= TRACKING_TIMEOUT
            frame = self.latest if fresh else None
            if frame is not None:
                frame, self.pressed = replace(frame, **self.pressed), {"a": False, "b": False}
            return frame, self.generation

    def __exit__(self, *_):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.thread.join(timeout=2)
        self.proc.stdout.close()


def controller_offset(world):
    """Inverse of Clutch's map: the controller displacement that moves the target by `world`."""
    wx, wy, wz = world
    return (-wy, wz, -wx)


HEADSET_TO_WORLD = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def to_6d(rotation):
    """(6,) first two columns of a 3x3 rotation."""
    return np.asarray(rotation, float).reshape(3, 3)[:, :2].T.ravel()


def from_6d(six):
    """3x3 rotation from a 6D vector by Gram-Schmidt; any non-degenerate input, e.g. a policy output, is valid."""
    a, b = np.asarray(six[:3], float), np.asarray(six[3:6], float)
    x = a / np.linalg.norm(a)
    y = b - x * (x @ b)
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


class Clutch:
    """Latch tip pose and controller pose on grip press; while held, target = anchor + R (h - h0) and
    rotation = R (H H0^T) R^T anchor_rot. A frame without orientation (scripted input) keeps the rotation."""

    def __init__(self, initial, rotation, full=GRIPPER_OPENING):
        self.target = tuple(initial)
        self.rotation = np.asarray(rotation, float).reshape(3, 3)
        self.origin = None
        self.generation = None
        self.full = self.opening = full

    def update(self, frame, generation, tip, tip_rot):
        if frame is None or not frame.grip:
            self.origin = None
            return
        if self.origin is None or generation != self.generation:
            self.origin, self.origin_rot = frame.xyz, frame.rot
            self.anchor, self.anchor_rot = tuple(tip), np.asarray(tip_rot, float).reshape(3, 3)
            self.generation = generation
        dx, dy, dz = (p - q for p, q in zip(frame.xyz, self.origin))
        x, y, z = self.anchor
        self.target = (x - dz, y - dx, z + dy)
        if frame.rot is not None and self.origin_rot is not None:
            turn = np.reshape(frame.rot, (3, 3)) @ np.reshape(self.origin_rot, (3, 3)).T
            self.rotation = HEADSET_TO_WORLD @ turn @ HEADSET_TO_WORLD.T @ self.anchor_rot
        self.opening = self.full * (1.0 - frame.trigger)
