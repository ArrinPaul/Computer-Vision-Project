"""Tests for GameScreen UI flow, consent gating, and game interaction."""

import os
import random
import sys
import time
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase, H, W
from core.gesture_app import CANVAS, GAME, MENU
from hand_fixtures import make_hand_at
from screens.game import STATE_CONSENT, STATE_QUIT_CONFIRM, GameScreen
from modes.words import WordBank


class GameScreenTests(AppTestCase):
    def setUp(self):
        super().setUp()
        self.bank = WordBank(random.Random(123))

        # Setup mock guesser
        self.last_guessed_image = None

        def mock_guesser(img):
            self.last_guessed_image = img
            return [self.game_screen.session.word]

        self.mock_guesser = mock_guesser
        self.game_screen = GameScreen(self.app, guesser_fn=self.mock_guesser, bank=self.bank)
        self.app.screens[GAME] = self.game_screen

    def click_button(self, button):
        cx, cy = (button.rect[0] + button.rect[2] / 2) / W, (button.rect[1] + button.rect[3] / 2) / H
        # DwellSelector lockout is 0.7s; 30 steps @ 30fps = 1.0s, clearing lockout and settling cursor
        for _ in range(30):
            self.step(make_hand_at(cx, cy, pinch=False))
        for _ in range(5):
            self.step(make_hand_at(cx, cy, pinch=True))

    def test_menu_tile_opens_game(self):
        self.assertEqual(self.app.mode, MENU)
        tile_labels = [b.label for b in self.app.menu_buttons]
        self.assertIn("Game", tile_labels)

        # Open Game mode
        self.app.open_mode(GAME)
        self.assertEqual(self.app.mode, GAME)

    def test_consent_screen_shown_when_unset(self):
        self.settings.set("ai_drawings_consent", None)
        self.app.open_mode(GAME)
        self.assertEqual(self.game_screen.ui_state, STATE_CONSENT)

        b_no = next(b for b in self.game_screen._consent_buttons if b.id == "consent_no")
        self.click_button(b_no)
        self.assertFalse(self.settings.ai_drawings_consent)
        self.assertEqual(self.game_screen.ui_state, "intro")

    def test_game_flow_with_ai_guesser(self):
        self.settings.set("ai_drawings_consent", True)
        self.app.open_mode(GAME)
        self.assertEqual(self.game_screen.ui_state, "intro")

        # Step through intro (3s) -> DRAWING
        for _ in range(100):
            self.step()
        self.assertEqual(self.game_screen.ui_state, "drawing")

        # Draw a quick stroke
        self.step(make_hand_at(0.5, 0.5, pinch=True))
        self.step(make_hand_at(0.55, 0.5, pinch=True))
        self.step(make_hand_at(0.55, 0.5, pinch=False))

        # Click "Done"
        b_done = next(b for b in self.game_screen._drawing_buttons if b.id == "done")
        self.click_button(b_done)

        # Wait for background thread and step -> RESULT
        time.sleep(0.05)
        for _ in range(5):
            self.step()
        self.assertEqual(self.game_screen.ui_state, "result")
        res = self.game_screen.session.last_result
        self.assertIsNotNone(res)
        self.assertTrue(res.matched)
        self.assertGreater(res.total_points, 100)

    def test_friend_mode_flow(self):
        self.settings.set("ai_drawings_consent", False)
        self.app.open_mode(GAME)

        # Intro -> DRAWING
        for _ in range(100):
            self.step()
        self.assertEqual(self.game_screen.ui_state, "drawing")

        # Click "Done"
        b_done = next(b for b in self.game_screen._drawing_buttons if b.id == "done")
        self.click_button(b_done)

        # Guessing in friend mode shows friend judgment buttons
        self.assertEqual(self.game_screen.ui_state, "guessing")
        b_ok = next(b for b in self.game_screen._friend_buttons if b.id == "friend_ok")
        self.click_button(b_ok)

        self.assertEqual(self.game_screen.ui_state, "result")
        self.assertTrue(self.game_screen.session.last_result.matched)

    def test_quit_game_confirmation(self):
        self.settings.set("ai_drawings_consent", True)
        self.app.open_mode(GAME)
        for _ in range(100):
            self.step()
        self.assertEqual(self.game_screen.ui_state, "drawing")

        # Click Quit
        b_quit = next(b for b in self.game_screen._drawing_buttons if b.id == "quit_game")
        self.click_button(b_quit)
        self.assertEqual(self.game_screen.ui_state, STATE_QUIT_CONFIRM)

        # Click Keep playing
        b_keep = next(b for b in self.game_screen._confirm_buttons if b.id == "confirm_quit_no")
        self.click_button(b_keep)
        self.assertEqual(self.game_screen.ui_state, "drawing")

    def test_canvas_identify_respects_consent(self):
        """Canvas identify must not call AI analyzer unless ai_drawings_consent is True."""
        self.app.open_mode(CANVAS)
        canvas_screen = self.app.screens[CANVAS]

        # Draw a little line
        self.app.canvas._draw_line((300, 300), (350, 300))
        self.app._ink_dirty = True

        from unittest.mock import patch
        with patch("screens.canvas.detect_shape", return_value=("mystery", 0.4)):
            # 1. With consent unset or False: analyzer is NOT called
            self.settings.set("ai_drawings_consent", None)
            self.analyzer.calls = 0
            canvas_screen._identify(now=self.t)
            self.assertEqual(self.analyzer.calls, 0)

            self.settings.set("ai_drawings_consent", False)
            canvas_screen._identify(now=self.t)
            self.assertEqual(self.analyzer.calls, 0)

            # 2. With consent True: analyzer IS called
            self.settings.set("ai_drawings_consent", True)
            self.app._analyzer = self.analyzer
            self.app._analyzer_tried = True
            canvas_screen._identify(now=self.t)
            # Wait a moment for background thread if any
            time.sleep(0.05)
            self.assertGreater(self.analyzer.calls, 0)


if __name__ == "__main__":
    unittest.main()
