"""Replay audit: a clean scripted episode reproduces in a fresh process; damaged action columns are caught."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from octeleop import audit

REPO = Path(__file__).resolve().parents[1]


class CompareTests(unittest.TestCase):
    def test_self_check(self):
        audit._self_check()


@unittest.skipUnless(importlib.util.find_spec("lerobot") and importlib.util.find_spec("mjlab"), "needs lerobot + mjlab")
class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.clean = Path(cls.tmp.name, "clean")
        audit.record_example(cls.clean)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def damaged(self, name, kind, delay=None):
        out = Path(self.tmp.name, name)
        audit.corrupt(self.clean, out, kind, delay)
        report, _, _ = audit.audit(out)
        return report

    def test_clean_reproduces_in_fresh_process(self):
        result = subprocess.run(
            [sys.executable, "audit.py", "check", str(self.clean)],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("verdict     REPRODUCED", result.stdout)
        self.assertIn("recorded lifted", result.stdout)

    def test_achieved_state_as_command_is_caught(self):
        report = self.damaged("achieved", "achieved")
        self.assertEqual(report.verdict, "NOT REPRODUCED")
        self.assertIn(report.first["signal"], ("ee_pos", "ee_rot6d"))
        self.assertLess(report.first["time"], 0.5)

    def test_one_frame_gripper_delay_keeps_the_outcome(self):
        report = self.damaged("delay1", "delay", 1)
        self.assertEqual(report.verdict, "OUTCOME ONLY")
        self.assertEqual(report.first["signal"], "gripper")

    def test_long_gripper_delay_loses_the_grasp(self):
        report = self.damaged("delay55", "delay", 55)
        self.assertEqual(report.verdict, "NOT REPRODUCED")
        self.assertEqual(report.outcome, (True, False))
        self.assertEqual(report.first["signal"], "gripper")
        self.assertIn("cube_pos", report.onsets)


if __name__ == "__main__":
    unittest.main()
