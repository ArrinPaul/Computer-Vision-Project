"""Tests for multi-user / multi-hand stability and safety across all modes."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase
from gesture_app import AIR_MOUSE, CANVAS, PRESENTER
from hand_fixtures import make_hand_at, make_state
from hand_tracker_enhanced import HandPose
from input_backend import FakeInput, SafeInput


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

    def test_air_mouse_multi_hand_isolation(self):
        """Air mouse must follow the primary user and not jump when another person enters."""
        self.app.open_mode(AIR_MOUSE)
        air_screen = self.app.screens[AIR_MOUSE]
        fake_backend = SafeInput(FakeInput(size=(1920, 1080)))
        air_screen.air_mouse.backend = fake_backend

        # User engages clutch with hand 1
        h1 = make_state(HandPose.OPEN_PALM, hand_id=1, confidence=0.9)
        for _ in range(35):
            self.step([h1])
        self.assertEqual(air_screen.air_mouse.state, "engaged")
        self.assertEqual(air_screen.air_mouse._primary_id, 1)

        # Background person enters waving hand 2
        h2 = make_state(HandPose.CLOSED_FIST, hand_id=2, confidence=0.95)
        for _ in range(10):
            self.step([h1, h2])
        # Clutch must remain engaged for user 1 (ignoring background person's fist)
        self.assertEqual(air_screen.air_mouse.state, "engaged")
        self.assertEqual(air_screen.air_mouse._primary_id, 1)

    def test_presenter_multi_hand_isolation(self):
        """Presenter mode must not bounce between presenter's hand and audience hands."""
        self.app.open_mode(PRESENTER)
        pres_screen = self.app.screens[PRESENTER]
        pres_screen.presenter.hud = None

        # Presenter arms with hand 1 (thumbs-up for 1s)
        h1 = make_state(HandPose.THUMBS_UP, hand_id=1, confidence=0.9)
        for _ in range(35):
            self.step([h1])
        self.assertTrue(pres_screen.presenter.armed)
        self.assertEqual(pres_screen.presenter._primary_id, 1)

        # Audience member (hand 2) raises a hand (open palm or fist)
        h1_normal = make_hand_at(0.5, 0.5, hand_id=1, confidence=0.9)
        h2_audience = make_state(HandPose.CLOSED_FIST, hand_id=2, confidence=0.95)
        for _ in range(10):
            self.step([h1_normal, h2_audience])
        # Must not trigger black screen or disarm
        self.assertTrue(pres_screen.presenter.armed)
        self.assertEqual(pres_screen.presenter._primary_id, 1)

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
