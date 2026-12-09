import unittest

from octeleop.webxr.control import Frame, State


class WebXRTests(unittest.TestCase):
    def test_both_hands_and_one_reset_per_event(self):
        state = State()
        left = {"xyz": [1, 2, 3], "grip": True, "trigger": 0.5, "clutch": "left-grip"}
        right = {"xyz": [-1, 2, 3], "grip": False, "trigger": 0.25, "clutch": "right-grip"}
        packet = {"hands": [left, right], "command": {"kind": "reset", "id": "press-x"}}
        state.submit(packet)
        state.submit(packet)
        self.assertEqual(
            state.sample(),
            ((Frame((1, 2, 3), True, 0.5, "left-grip"), Frame((-1, 2, 3), False, 0.25, "right-grip")), ("reset",)),
        )
        state.submit(packet)
        self.assertEqual(state.sample()[1], ())
        state.submit({"hands": [None, None]})
        self.assertEqual(state.sample(), ((None, None), ()))
