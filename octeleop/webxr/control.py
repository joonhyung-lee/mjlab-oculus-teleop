"""Validation for the two Quest Touch controller samples."""

import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    xyz: tuple[float, float, float]
    grip: bool
    trigger: float
    clutch: str

    @classmethod
    def parse(cls, sample):
        if sample is None:
            return None
        xyz = sample["xyz"]
        grip = sample["grip"]
        trigger = sample["trigger"]
        clutch = sample["clutch"]
        if not isinstance(xyz, list) or len(xyz) != 3 or type(grip) is not bool:
            raise ValueError("invalid controller position or grip")
        if not all(type(value) in (int, float) and math.isfinite(value) for value in [*xyz, trigger]):
            raise ValueError("invalid controller number")
        if not 0 <= trigger <= 1 or not isinstance(clutch, str) or not 0 < len(clutch) <= 48:
            raise ValueError("invalid trigger or clutch")
        return cls(tuple(xyz), grip, trigger, clutch)


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.hands = (None, None)
        self.updated = 0.0
        self.picture = b""
        self.commands = deque()
        self.seen = OrderedDict()

    def submit(self, record):
        hands = record["hands"]
        if not isinstance(hands, list) or len(hands) != 2:
            raise ValueError("expected the left and right hand")
        hands = tuple(Frame.parse(hand) for hand in hands)
        command = record.get("command")
        if command is not None:
            kind, event = command["kind"], command["id"]
            if kind not in ("reset", "record") or not isinstance(event, str) or not 0 < len(event) <= 48:
                raise ValueError("invalid command")
        now = time.monotonic()
        with self.lock:
            self.hands, self.updated = hands, now
            if command is not None and event not in self.seen:
                self.seen[event] = None
                if len(self.seen) > 128:
                    self.seen.popitem(last=False)
                self.commands.append(kind)
            return self.picture

    def sample(self):
        with self.lock:
            hands = self.hands if time.monotonic() - self.updated <= 0.5 else (None, None)
            commands = tuple(self.commands)
            self.commands.clear()
            return hands, commands
