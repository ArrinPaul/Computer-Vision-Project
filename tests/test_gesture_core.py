"""Gesture core tests (hand tracker pose rules + gesture engine).
Runs without a webcam: landmarks are synthetic and time is controlled."""

import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from core import gesture_engine
from core.gesture_engine import GestureEngine, GestureType
from hand_fixtures import make_landmarks, make_state
from core.hand_tracker_enhanced import HandPose, HandTrackerEnhanced


class PoseClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tracker = HandTrackerEnhanced()

    @classmethod
    def tearDownClass(cls):
        cls.tracker.cleanup()

    def pose(self, **kw):
        return self.tracker._classify_pose(make_landmarks(**kw), "Right")[0]

    def test_basic_poses(self):
        self.assertEqual(self.pose(fingers=(0, 0, 0, 0, 0)), HandPose.CLOSED_FIST)
        self.assertEqual(self.pose(fingers=(1, 1, 1, 1, 1)), HandPose.OPEN_PALM)
        self.assertEqual(self.pose(fingers=(0, 1, 1, 0, 0)), HandPose.PEACE)
        self.assertEqual(self.pose(fingers=(0, 1, 0, 0, 0)), HandPose.POINT)
        self.assertEqual(self.pose(fingers=(1, 0, 0, 0, 0)), HandPose.THUMBS_UP)

    def test_pinch_wins_over_other_poses(self):
        self.assertEqual(self.pose(fingers=(0, 1, 0, 0, 0), pinch=True), HandPose.PINCH)

    def test_blank_frames_find_no_hands_and_never_repeat_timestamps(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        for _ in range(20):  # faster than 1 ms per frame must still be accepted
            _, hands = self.tracker.find_hands(frame, draw=False)
            self.assertEqual(hands, [])
        self.assertGreaterEqual(self.tracker._last_timestamp_ms, 20)

    def test_hand_id_is_stable_for_a_nearby_hand_and_new_for_a_far_one(self):
        t = self.tracker
        t.hand_states.clear()
        first = t._match_hand((0.5, 0.5), "Right")
        t.hand_states[first] = make_state(HandPose.POINT, hand_id=first, center=(0.5, 0.5))
        self.assertEqual(t._match_hand((0.55, 0.52), "Right"), first)
        self.assertNotEqual(t._match_hand((0.9, 0.9), "Right"), first)
        self.assertNotEqual(t._match_hand((0.5, 0.5), "Left"), first)


class GestureEngineTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        patcher = mock.patch.object(gesture_engine.time, "time", lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = GestureEngine()

    def kinds(self, events):
        return [e.gesture_type for e in events]

    def test_static_pose_becomes_a_gesture_event(self):
        events = self.engine.detect_gestures([make_state(HandPose.PEACE)])
        self.assertIn(GestureType.PEACE, self.kinds(events))

    def test_cooldown_suppresses_repeats_then_allows_again(self):
        state = make_state(HandPose.PEACE)
        self.engine.detect_gestures([state])
        self.now += 0.1
        self.assertNotIn(GestureType.PEACE, self.kinds(self.engine.detect_gestures([state])))
        self.now += 0.5
        self.assertIn(GestureType.PEACE, self.kinds(self.engine.detect_gestures([state])))

    def test_low_confidence_pose_is_ignored(self):
        events = self.engine.detect_gestures([make_state(HandPose.PEACE, confidence=0.4)])
        self.assertNotIn(GestureType.PEACE, self.kinds(events))

    def test_fast_horizontal_motion_is_a_swipe(self):
        seen = []
        for i in range(8):
            self.now += 0.03
            state = make_state(
                HandPose.UNKNOWN, center=(0.2 + 0.08 * i, 0.5), velocity=(2.5, 0.0)
            )
            seen += self.kinds(self.engine.detect_gestures([state]))
        self.assertIn(GestureType.SWIPE_RIGHT, seen)
        self.assertNotIn(GestureType.SWIPE_LEFT, seen)

    def test_slow_motion_is_not_a_swipe(self):
        seen = []
        for i in range(8):
            self.now += 0.03
            state = make_state(
                HandPose.UNKNOWN, center=(0.2 + 0.08 * i, 0.5), velocity=(0.3, 0.0)
            )
            seen += self.kinds(self.engine.detect_gestures([state]))
        self.assertFalse([k for k in seen if k.value.startswith("swipe")])

    def test_losing_the_hand_clears_its_history(self):
        self.engine.detect_gestures([make_state(HandPose.POINT, hand_id=3)])
        self.assertIn(3, self.engine.hand_positions)
        self.engine.detect_gestures([])
        self.assertNotIn(3, self.engine.hand_positions)


if __name__ == "__main__":
    unittest.main()
