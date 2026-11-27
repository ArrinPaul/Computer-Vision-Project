"""Settings screen: reachability, toggles, and the ai_drawings_consent reset path."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase, H, W  # noqa: F401
from core.gesture_app import MENU, SETTINGS


class SettingsScreenTests(AppTestCase):
    def test_reachable_from_menu_and_back(self):
        self.hold("settings")
        self.assertEqual(self.app.mode, SETTINGS)
        out = self.step()
        self.assertEqual(out.shape, (H, W, 3))

        self.hold("back")
        self.assertEqual(self.app.mode, MENU)

    def test_sound_toggle_persists(self):
        self.hold("settings")
        self.assertTrue(self.sound.enabled)
        self.hold("sound")
        self.assertFalse(self.sound.enabled)
        self.assertFalse(self.settings.sound)

    def test_skeleton_toggle_updates_app_and_settings(self):
        self.hold("settings")
        self.assertTrue(self.app.show_skeleton)
        self.hold("skeleton")
        self.assertFalse(self.app.show_skeleton)
        self.assertFalse(self.settings.show_skeleton)

    def test_preferred_hand_cycles(self):
        self.hold("settings")
        start = self.settings.dominant_hand
        self.hold("hand")
        self.assertNotEqual(self.settings.dominant_hand, start)

    def test_high_score_reset(self):
        self.settings.set("game_high_score", 500)
        self.hold("settings")
        self.hold("highscore")
        self.assertEqual(self.settings.game_high_score, 0)

    def test_ai_consent_cycles_through_and_back_to_none(self):
        """Regression test: Settings.set(key, None) used to be silently dropped
        because _clean() used None for both 'invalid' and 'valid None', so the
        'ask next time' state could never be restored via set()."""
        self.hold("settings")
        self.assertIsNone(self.settings.ai_drawings_consent)

        self.hold("consent")
        self.assertIs(self.settings.ai_drawings_consent, True)

        self.hold("consent")
        self.assertIs(self.settings.ai_drawings_consent, False)

        self.hold("consent")
        self.assertIsNone(self.settings.ai_drawings_consent)


if __name__ == "__main__":
    unittest.main()
