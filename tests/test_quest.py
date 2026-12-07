import contextlib
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from octeleop.quest import Clutch, Frame, QuestStream, controller_offset, parse_frame

PACKET = "r:1 0 0 0.1 0 1 0 0.2 0 0 1 -0.3 0 0 0 1&R,RG,rightTrig 0.75"


class QuestTests(unittest.TestCase):
    def test_packet(self):
        self.assertEqual(parse_frame(PACKET), Frame((0.1, 0.2, -0.3), True, 0.75))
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
        clutch = Clutch((1, 2, 3))
        tip = (1, 2, 3)
        clutch.update(Frame((0, 0, 0), True, 0), 1, tip)
        clutch.update(Frame((1, 2, 3), True, 1), 1, tip)
        self.assertEqual(clutch.target, (-2, 1, 5))
        self.assertEqual(clutch.opening, 0)
        clutch.update(None, 1, tip)
        self.assertEqual(clutch.target, (-2, 1, 5))
        clutch.update(Frame((8, 8, 8), True, 0), 2, tip)
        self.assertEqual(clutch.target, tip)
        clutch.update(Frame((9, 9, 9), True, 0), 3, tip)
        self.assertEqual(clutch.target, tip)
        clutch.update(Frame(np.add((9, 9, 9), controller_offset((0.1, -0.2, 0.3))), True, 0), 3, tip)
        np.testing.assert_allclose(clutch.target, np.add(tip, (0.1, -0.2, 0.3)))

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
