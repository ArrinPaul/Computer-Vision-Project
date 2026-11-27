"""Tests for multi-user / multi-hand stability and safety across all modes."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase
from core.gesture_app import CANVAS
from hand_fixtures import make_hand_at


class MultiUserSafetyTests(AppTestCase):
    def test_step_handles_many_hands_gracefully(self):
        """Webcam with multiple people in view (up to 6 hands) must never crash."""
        many_hands = [
            make_hand_at(0.2, 0.3, hand_id=1, confidence=0.9),
            make_hand_at(0.4, 0.5, hand_id=2, confidence=0.85),
            make_hand_at(0.6, 0.4, hand_id=3, confidence=0.8),
            make_hand_at(0.8, 0.7, hand_id=4, confidence=0.75),
            make_hand_at(0.1, 0.9, hand_id=5, confidence=0.7),
            make_hand_at(0.9, 0.2, hand_id=6, confidence=0.65),
        ]
        # Step through 30 frames with all 6 hands
        for _ in range(30):
            frame = self.step(many_hands)
            self.assertEqual(frame.shape, (720, 1280, 3))

    def test_primary_hand_remains_locked_with_background_people(self):
        """User's hand (id=1) must stay locked even if a background hand (id=2) has high confidence."""
        hand1 = make_hand_at(0.5, 0.5, hand_id=1, confidence=0.85)
        self.step([hand1])
        self.assertEqual(self.app._primary_id, 1)

        # Background hand enters with higher confidence
        hand2 = make_hand_at(0.2, 0.2, hand_id=2, confidence=0.98)
        self.step([hand1, hand2])
        # Must retain hand1 as primary
        self.assertEqual(self.app._primary_id, 1)

    def test_canvas_navigation_with_three_or_more_hands(self):
        """Three hands pinching simultaneously must safely handle points without crashing."""
        self.app.open_mode(CANVAS)
        h1 = make_hand_at(0.3, 0.5, pinch=True, hand_id=1)
        h2 = make_hand_at(0.7, 0.5, pinch=True, hand_id=2)
        h3 = make_hand_at(0.5, 0.2, pinch=True, hand_id=3)

        for _ in range(15):
            frame = self.step([h1, h2, h3])
            self.assertEqual(frame.shape, (720, 1280, 3))


if __name__ == "__main__":
    unittest.main()
