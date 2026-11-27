"""Integration tests for Voice-Gesture Bridge in GestureApp."""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase
from core.gesture_app import CAMERA, CANVAS, MEDIA, MENU, VOICE
from hand_fixtures import make_state
from core.hand_tracker_enhanced import HandPose
from voice.voice_bridge import AppCommand, VoiceBridge


class FakeSpeechRecognizer:
    def __init__(self, text="undo", status="success", delay=0.5):
        self.text = text
        self.status = status
        self.delay = delay
        self.calls = 0

    def recognize_speech(self):
        self.calls += 1
        if self.delay > 0:
            time.sleep(self.delay)
        return self.text, self.status


class VoiceGestureBridgeTests(AppTestCase):
    def setUp(self):
        super().setUp()
        self.fake_rec = FakeSpeechRecognizer(text="undo", delay=0.5)
        self.bridge = VoiceBridge(recognizer_factory=lambda: self.fake_rec)
        self.app.voice_bridge = self.bridge

    def test_rock_gesture_initiates_listening(self):
        # 1. Short hold (< 0.6s): does not start listening
        for _ in range(10):  # 10 * 0.033s = 0.33s
            self.step(make_state(HandPose.ROCK, confidence=0.9))
        self.assertFalse(self.bridge.listening)

        # 2. Hold >= 0.6s: starts listening and plays listen_on cue
        for _ in range(12):  # additional 0.4s (total > 0.7s)
            self.step(make_state(HandPose.ROCK, confidence=0.9))
        self.assertTrue(self.bridge.listening)
        self.assertIn("listen_on", self.sound.played)

        # 3. Holding rock indefinitely does not create a new session
        token_before = self.bridge._session_token
        for _ in range(10):
            self.step(make_state(HandPose.ROCK, confidence=0.9))
        self.assertEqual(self.bridge._session_token, token_before)

    def test_rock_gesture_blocked_on_voice_screen(self):
        self.voice.exit_after = 100
        self.app.open_mode(VOICE)
        for _ in range(25):
            self.step(make_state(HandPose.ROCK, confidence=0.9))
        self.assertFalse(self.bridge.listening)
        self.assertIn("Voice screen owns the microphone", self.app._toast[0])

    def test_v_key_push_to_talk(self):
        self.assertFalse(self.bridge.listening)
        # Press 'v' to start listening
        self.app.handle_key(ord("v"))
        self.assertTrue(self.bridge.listening)
        self.assertIn("listen_on", self.sound.played)

        # Press 'v' again to cancel
        self.app.handle_key(ord("v"))
        self.assertFalse(self.bridge.listening)
        self.assertIn("Listening cancelled", self.app._toast[0])

    def test_dispatcher_canvas_commands(self):
        self.app.open_mode(CANVAS)

        # Color change
        res = self.app.run_app_command(AppCommand("canvas_color", {"color": "blue"}), self.t)
        self.assertTrue(res)
        self.assertEqual(self.app.canvas.current_tool.color, (255, 0, 0))

        # Size change
        res = self.app.run_app_command(AppCommand("canvas_size", {"size": 18}), self.t)
        self.assertTrue(res)
        self.assertEqual(self.app.canvas.current_tool.size, 18)

        # Delta size
        res = self.app.run_app_command(AppCommand("canvas_size", {"delta": -4}), self.t)
        self.assertTrue(res)
        self.assertEqual(self.app.canvas.current_tool.size, 14)

        # Undo on a stroke
        self.app.canvas._draw_line((100, 100), (200, 200))
        self.app._ink_dirty = True
        res = self.app.run_app_command(AppCommand("canvas_undo"), self.t)
        self.assertTrue(res)

    def test_dispatcher_refuses_wrong_screen_command(self):
        self.app.open_mode(CAMERA)
        # Attempt canvas command on Camera screen
        res = self.app.run_app_command(AppCommand("canvas_undo"), self.t)
        self.assertFalse(res)
        self.assertIn("That only works on the Canvas screen", self.app._toast[0])

    def test_dispatcher_camera_and_media_commands(self):
        # Camera capture
        self.app.open_mode(CAMERA)
        res = self.app.run_app_command(AppCommand("camera_capture"), self.t)
        self.assertTrue(res)
        self.assertTrue(self.app.camera.counting_down)

        # Continuous capture
        res = self.app.run_app_command(AppCommand("camera_continuous", {"state": "on"}), self.t)
        self.assertTrue(res)
        self.assertTrue(self.app.camera.continuous)

        # Media next
        self.app.open_mode(MEDIA)
        res = self.app.run_app_command(AppCommand("media_next"), self.t)
        self.assertTrue(res)
        self.assertIn("next_track", self.media_actions.ran)

    def test_dispatcher_navigation_commands(self):
        self.assertEqual(self.app.mode, MENU)
        self.app.run_app_command(AppCommand("go_to", {"mode": "canvas"}), self.t)
        self.assertEqual(self.app.mode, CANVAS)

        self.app.run_app_command(AppCommand("back"), self.t)
        self.assertEqual(self.app.mode, MENU)

    def test_speech_result_poll_and_dispatch(self):
        self.fake_rec.delay = 0.05
        self.app.open_mode(CANVAS)
        self.fake_rec.text = "clear canvas"

        # Start listening
        self.app.handle_key(ord("v"))
        self.assertTrue(self.bridge.listening)

        # Wait for thread to finish and poll via step
        time.sleep(0.08)
        self.step()

        self.assertFalse(self.bridge.listening)
        self.assertIn("Heard: clear canvas", self.app._toast[0])
        self.assertIn("listen_off", self.sound.played)

    def test_gemini_fallback_dispatched_when_grammar_returns_none(self):
        self.fake_rec.delay = 0.05
        self.app.open_mode(CANVAS)
        self.fake_rec.text = "paint it with blue color"

        # Mock gemini fallback to return AppCommand("canvas_color", {"color": "blue"})
        def fake_gemini(text, mode):
            if "blue" in text:
                return AppCommand("canvas_color", {"color": "blue"})
            return None

        self.bridge.gemini_fallback = fake_gemini
        self.app.handle_key(ord("v"))
        time.sleep(0.08)
        self.step()

        self.assertFalse(self.bridge.listening)
        self.assertEqual(self.app.canvas.current_tool.color, (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
