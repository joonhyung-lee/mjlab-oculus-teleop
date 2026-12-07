import contextlib
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from octeleop.quest import Clutch, Frame, QuestStream, controller_offset, from_6d, parse_frame, to_6d

PACKET = "r:1 0 0 0.1 0 1 0 0.2 0 0 1 -0.3 0 0 0 1&R,RG,rightTrig 0.75"


class QuestTests(unittest.TestCase):
    def test_packet(self):
        self.assertEqual(parse_frame(PACKET), Frame((0.1, 0.2, -0.3), True, 0.75, rot=(1, 0, 0, 0, 1, 0, 0, 0, 1)))
        self.assertIsNone(parse_frame(PACKET.replace("&R,", "&L,")))
        self.assertIsNone(parse_frame(PACKET.replace("0.2", "nan")))
        frame = parse_frame(PACKET + ",A,B")
        self.assertEqual((frame.a, frame.b), (True, True))
        self.assertEqual((parse_frame(PACKET).a, parse_frame(PACKET).b), (False, False))

    def test_malformed_packet(self):
        for packet in (
            PACKET.replace("0.2", "invalid"),
            PACKET.replace("0.75", "invalid"),
            PACKET.replace("0.75", "inf"),
            PACKET.replace("0.75", " ,RG"),
        ):
            with self.subTest(packet=packet):
                self.assertIsNone(parse_frame(packet))

    def test_clutch(self):
        clutch = Clutch((1, 2, 3), np.eye(3))
        tip = (1, 2, 3)
        clutch.update(Frame((0, 0, 0), True, 0), 1, tip, np.eye(3))
        clutch.update(Frame((1, 2, 3), True, 1), 1, tip, np.eye(3))
        self.assertEqual(clutch.target, (-2, 1, 5))
        self.assertEqual(clutch.opening, 0)
        clutch.update(None, 1, tip, np.eye(3))
        self.assertEqual(clutch.target, (-2, 1, 5))
        clutch.update(Frame((8, 8, 8), True, 0), 2, tip, np.eye(3))
        self.assertEqual(clutch.target, tip)
        clutch.update(Frame((9, 9, 9), True, 0), 3, tip, np.eye(3))
        self.assertEqual(clutch.target, tip)
        clutch.update(Frame(np.add((9, 9, 9), controller_offset((0.1, -0.2, 0.3))), True, 0), 3, tip, np.eye(3))
        np.testing.assert_allclose(clutch.target, np.add(tip, (0.1, -0.2, 0.3)))

    def test_clutch_rotation(self):
        """Turning the controller 90 degrees about headset up (+y) turns the target 90 degrees about world up (+z)."""
        anchor = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        clutch = Clutch((0, 0, 0), anchor)
        clutch.update(Frame((0, 0, 0), True, 0, rot=tuple(np.eye(3).ravel())), 1, (0, 0, 0), anchor)
        turn = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        clutch.update(Frame((0, 0, 0), True, 0, rot=tuple(turn.ravel())), 1, (0, 0, 0), anchor)
        world_up = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(clutch.rotation, world_up @ anchor, atol=1e-12)
        clutch.update(Frame((0, 0, 0), True, 0), 1, (0, 0, 0), anchor)
        np.testing.assert_allclose(clutch.rotation, world_up @ anchor, atol=1e-12)

    def test_6d_round_trip(self):
        rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(from_6d(to_6d(rotation)), rotation, atol=1e-12)
        np.testing.assert_allclose(from_6d(2 * to_6d(rotation) + [0, 0, 0, 0.3, 0, 0]), rotation, atol=1e-12)

    @contextlib.contextmanager
    def stream(self, *packets):
        """QuestStream over a fake adb that prints the packets, then stays alive."""
        with tempfile.TemporaryDirectory() as folder:
            adb = Path(folder, "adb")
            adb.write_text("#!/bin/sh\n" + "".join(f"printf '%s\\n' '{p}'\n" for p in packets) + "exec sleep 10\n")
            adb.chmod(0o755)
            with patch.dict(os.environ, PATH=folder + os.pathsep + os.environ["PATH"]), QuestStream("fixture") as s:
                yield s

    def test_stream_timeout(self):
        # Drive the actual subprocess transport with one recorded-format packet.
        with self.stream(PACKET) as stream:
            deadline = time.monotonic() + 2
            while stream.sample()[0] is None and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(stream.sample()[0], parse_frame(PACKET))
            time.sleep(0.4)
            self.assertIsNone(stream.sample()[0])

    def test_stream_holds_button_tap(self):
        # The A packet is overwritten by a later packet before the first sample; it must still be reported once.
        with self.stream(PACKET + ",A", PACKET) as stream:
            deadline = time.monotonic() + 2
            while (frame := stream.sample()[0]) is None and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertTrue(frame.a)
            self.assertFalse(stream.sample()[0].a)


if __name__ == "__main__":
    unittest.main()
