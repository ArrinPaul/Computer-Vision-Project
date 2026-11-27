import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hand_fixtures import make_landmarks, make_state
from core.hand_tracker_enhanced import HandPose
from core.interaction import Button, DwellSelector, PinchDetector, PinchTracker


def shrink(lm, factor):
    """Scale a hand about its wrist, as if it were farther from the camera."""
    wx, wy = lm[0][0], lm[0][1]
    return [[wx + (p[0] - wx) * factor, wy + (p[1] - wy) * factor, p[2]] for p in lm]


class PinchDetectorTests(unittest.TestCase):
    def test_pinch_and_open(self):
        d = PinchDetector()
        self.assertFalse(d.update(make_landmarks(fingers=(0, 1, 0, 0, 0))))
        self.assertTrue(d.update(make_landmarks(fingers=(0, 1, 0, 0, 0), pinch=True)))

    def test_scale_invariant(self):
        far = shrink(make_landmarks(fingers=(0, 1, 0, 0, 0), pinch=True), 0.3)
        self.assertTrue(PinchDetector().update(far))
        far_open = shrink(make_landmarks(fingers=(0, 1, 0, 0, 0)), 0.3)
        self.assertFalse(PinchDetector().update(far_open))

    def test_hysteresis_holds_pinch_until_clearly_released(self):
        d = PinchDetector(engage=0.25, release=0.40)
        lm = make_landmarks(fingers=(0, 1, 0, 0, 0), pinch=True)
        self.assertTrue(d.update(lm))
        # open the gap to ~0.33 x hand size: between engage and release
        scale = 0.3
        lm[4] = [lm[8][0] + 0.33 * scale, lm[8][1], 0.0]
        self.assertTrue(d.update(lm))  # still pinching (hysteresis)
        lm[4] = [lm[8][0] + 0.6 * scale, lm[8][1], 0.0]
        self.assertFalse(d.update(lm))  # clearly released
        lm[4] = [lm[8][0] + 0.33 * scale, lm[8][1], 0.0]
        self.assertFalse(d.update(lm))  # same gap no longer starts a pinch

    def test_no_hand(self):
        d = PinchDetector()
        d.update(make_landmarks(pinch=True))
        self.assertFalse(d.update(None))


class DwellSelectorTests(unittest.TestCase):
    def setUp(self):
        self.buttons = [Button("a", "A", (0, 0, 100, 100)), Button("b", "B", (200, 0, 100, 100))]
        self.sel = DwellSelector(dwell=1.0, lockout=0.5)

    def test_hold_activates_after_dwell_and_reports_progress(self):
        r = self.sel.update(self.buttons, (50, 50), False, 10.0)
        self.assertEqual((r.hovered, r.activated), ("a", None))
        r = self.sel.update(self.buttons, (50, 50), False, 10.5)
        self.assertAlmostEqual(r.progress, 0.5)
        r = self.sel.update(self.buttons, (50, 50), False, 11.0)
        self.assertEqual(r.activated, "a")

    def test_leaving_resets_the_hold(self):
        self.sel.update(self.buttons, (50, 50), False, 10.0)
        self.sel.update(self.buttons, (500, 500), False, 10.8)
        r = self.sel.update(self.buttons, (50, 50), False, 11.0)
        self.assertIsNone(r.activated)

    def test_new_pinch_clicks_immediately(self):
        self.sel.update(self.buttons, (250, 50), False, 10.0)
        r = self.sel.update(self.buttons, (250, 50), True, 10.1)
        self.assertEqual(r.activated, "b")

    def test_pinch_already_held_when_entering_does_not_click(self):
        self.sel.update(self.buttons, (500, 500), True, 10.0)
        r = self.sel.update(self.buttons, (50, 50), True, 10.1)
        self.assertIsNone(r.activated)

    def test_lockout_blocks_double_activation(self):
        self.sel.update(self.buttons, (50, 50), False, 10.0)
        self.assertEqual(self.sel.update(self.buttons, (50, 50), False, 11.0).activated, "a")
        self.assertIsNone(self.sel.update(self.buttons, (50, 50), False, 11.2).activated)
        self.assertEqual(self.sel.update(self.buttons, (50, 50), False, 12.2).activated, "a")


class PinchTrackerTests(unittest.TestCase):
    def test_multi_hand_tracking(self):
        tracker = PinchTracker()
        h0 = make_state(HandPose.POINT, hand_id=0)
        h0.landmarks = make_landmarks(fingers=(0, 1, 0, 0, 0), pinch=True)
        h1 = make_state(HandPose.POINT, hand_id=1)
        h1.landmarks = make_landmarks(fingers=(0, 1, 0, 0, 0), pinch=False)

        res = tracker.update([h0, h1])
        self.assertTrue(res[0])
        self.assertFalse(res[1])
        self.assertTrue(tracker.is_pinching(0))
        self.assertFalse(tracker.is_pinching(1))

    def test_pruning_vanished_hands(self):
        tracker = PinchTracker()
        h0 = make_state(HandPose.POINT, hand_id=0)
        h1 = make_state(HandPose.POINT, hand_id=1)
        tracker.update([h0, h1])
        self.assertEqual(len(tracker.detectors), 2)

        # Hand 1 disappears
        tracker.update([h0])
        self.assertEqual(len(tracker.detectors), 1)
        self.assertIn(0, tracker.detectors)
        self.assertNotIn(1, tracker.detectors)
        self.assertFalse(tracker.is_pinching(1))


if __name__ == "__main__":
    unittest.main()
