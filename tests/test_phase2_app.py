"""Phase 2 behaviour inside the whole app: tutorial, calibration, preferred hand,
keys, help screen and sound cues."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase, H, W
from core.gesture_app import CALIBRATE, CAMERA, CANVAS, MENU
from hand_fixtures import make_hand_at
from core.hand_tracker_enhanced import HandPose
from core.settings import Settings


class TutorialAppTests(AppTestCase):
    tutorial_done = False

    def test_menu_does_not_open_modes_during_the_tutorial(self):
        self.hold(CANVAS, seconds=2.5)
        self.assertEqual(self.app.mode, MENU)

    def test_walkthrough_completes_saves_and_unlocks_the_menu(self):
        box = self.app._tutorial_box()
        bx, by = (box[0] + box[2] / 2) / W, (box[1] + box[3] / 2) / H
        for _ in range(int(1.0 / 0.033)):          # show the hand
            self.step(make_hand_at(0.5, 0.9))
        for _ in range(int(1.5 / 0.033)):          # cursor into the box
            self.step(make_hand_at(bx, by))
        self.step(make_hand_at(bx, by, pinch=True))  # pinch
        self.assertTrue(self.app.tutorial.finished)
        self.assertTrue(Settings.load(self.settings_path).tutorial_done)
        self.assertIn("ok", self.sound.played)
        self.idle(4.0)                                # final message disappears
        self.assertIsNone(self.app.tutorial)
        self.hold(CANVAS)
        self.assertEqual(self.app.mode, CANVAS)

    def test_s_skips_and_remembers(self):
        self.app.handle_key(ord("s"))
        self.step()
        self.assertTrue(Settings.load(self.settings_path).tutorial_done)
        self.assertIsNone(self.app.tutorial)

    def test_t_replays_the_tutorial(self):
        self.app.handle_key(ord("s"))
        self.step()
        self.app.handle_key(ord("t"))
        self.assertIsNotNone(self.app.tutorial)
        self.hold(CANVAS, seconds=2.5)
        self.assertEqual(self.app.mode, MENU)


class CalibrationAppTests(AppTestCase):
    def go_to(self, x, y, seconds=1.5):
        for _ in range(int(seconds / 0.033)):
            self.step(make_hand_at(x, y))

    def test_four_corners_set_save_and_apply_the_active_area(self):
        self.app.handle_key(ord("c"))
        self.assertEqual(self.app.mode, CALIBRATE)
        for x, y in [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]:
            self.go_to(x, y)
        self.assertEqual(self.app.mode, MENU)
        area = self.app.area.as_tuple()
        for got, want in zip(area, (0.2, 0.2, 0.8, 0.8)):
            self.assertAlmostEqual(got, want, places=2)
        saved = Settings.load(self.settings_path).active_area
        self.assertAlmostEqual(saved[0], 0.2, places=2)

        # the cursor now spans the whole screen from the smaller hand area
        for _ in range(60):  # let the cursor smoothing settle
            self.step(make_hand_at(0.2, 0.2))
        self.assertEqual(self.app._ui[0], (0, 0))
        for _ in range(60):
            self.step(make_hand_at(0.8, 0.8))
        self.assertEqual(self.app._ui[0], (W - 1, H - 1))

    def test_too_small_area_is_rejected_and_restarts(self):
        self.app.handle_key(ord("c"))
        for x, y in [(0.40, 0.40), (0.50, 0.40), (0.50, 0.50), (0.40, 0.50)]:
            self.go_to(x, y)
        self.assertEqual(self.app.mode, CALIBRATE)
        self.assertEqual(self.app.calibrator.index, 0)
        self.assertIn("too close", self.app._toast[0])
        self.assertEqual(self.app.area.as_tuple(), (0.0, 0.0, 1.0, 1.0))

    def test_cancel_returns_to_menu_without_changing_the_area(self):
        self.app.handle_key(ord("c"))
        self.hold("cancel", seconds=2.0)
        self.assertEqual(self.app.mode, MENU)
        self.assertEqual(self.app.area.as_tuple(), (0.0, 0.0, 1.0, 1.0))

    def test_calibrate_button_in_the_menu(self):
        self.hold("calibrate", seconds=2.0)
        self.assertEqual(self.app.mode, CALIBRATE)

    def test_c_from_canvas_goes_through_the_menu_cleanly(self):
        self.enter_canvas()
        self.app.handle_key(ord("c"))
        self.assertEqual(self.app.mode, CALIBRATE)

    def test_drawing_uses_the_calibrated_area(self):
        self.enter_canvas()
        # an off-centre area, so the mapped and unmapped positions differ in x and y
        self.app.area = type(self.app.area)((0.1, 0.2, 0.7, 0.6))
        self.stroke([(0.4 + 0.01 * i, 0.4) for i in range(8)])
        layer = self.app.canvas.canvas.merge_layers()
        ys, xs = layer.any(axis=2).nonzero()
        want_x = (0.435 - 0.1) / 0.6 * W   # ~714 (an unmapped hand would draw at ~557)
        want_y = (0.4 - 0.2) / 0.4 * H     # 360 (an unmapped hand would draw at ~288)
        self.assertLess(abs(xs.mean() - want_x), 40)
        self.assertLess(abs(ys.mean() - want_y), 20)


class PreferredHandTests(AppTestCase):
    def two_hands(self, left_conf=0.8, right_conf=0.95):
        left = make_hand_at(0.3, 0.5, confidence=left_conf, hand_id=1)
        left.handedness = "Left"
        right = make_hand_at(0.7, 0.5, confidence=right_conf, hand_id=2)
        right.handedness = "Right"
        return left, right

    def test_any_picks_the_most_confident_hand(self):
        left, right = self.two_hands()
        self.step([left, right])
        self.assertIs(self.app._ui_hand, right)

    def test_left_preference_wins_over_confidence(self):
        self.settings.set("dominant_hand", "left")
        left, right = self.two_hands()
        self.step([left, right])
        self.assertIs(self.app._ui_hand, left)

    def test_falls_back_when_the_preferred_hand_is_not_visible(self):
        self.settings.set("dominant_hand", "left")
        _, right = self.two_hands()
        self.step([right])
        self.assertIs(self.app._ui_hand, right)

    def test_keeps_following_the_same_hand_when_the_other_gets_more_confident(self):
        left, right = self.two_hands(left_conf=0.9, right_conf=0.8)
        self.step([left, right])
        self.assertIs(self.app._ui_hand, left)
        left2, right2 = self.two_hands(left_conf=0.75, right_conf=0.99)
        self.step([left2, right2])
        self.assertIs(self.app._ui_hand, left2)  # no cursor jump

    def test_l_cycles_and_persists(self):
        seen = []
        for _ in range(3):
            self.app.handle_key(ord("l"))
            seen.append(self.settings.dominant_hand)
        self.assertEqual(seen, ["right", "left", "any"])
        self.assertEqual(Settings.load(self.settings_path).dominant_hand, "any")


class KeysHelpSoundTests(AppTestCase):
    def test_h_toggles_hand_lines(self):
        self.assertTrue(self.app.show_skeleton)
        self.app.handle_key(ord("h"))
        self.assertFalse(self.app.show_skeleton)

    def test_m_toggles_sound_and_persists(self):
        self.app.handle_key(ord("m"))
        self.assertFalse(self.sound.enabled)
        self.assertFalse(Settings.load(self.settings_path).sound)
        self.app.handle_key(ord("m"))
        self.assertTrue(self.sound.enabled)

    def test_unknown_and_out_of_range_keys_are_ignored(self):
        for key in (-1, 255, 1000, ord("z")):
            self.app.handle_key(key)
        self.assertEqual(self.app.mode, MENU)

    def test_help_overlay_opens_blocks_the_menu_and_closes(self):
        self.app.handle_key(ord("?"))
        self.assertTrue(self.app.help_open)
        self.hold(CANVAS, seconds=2.2)
        self.assertEqual(self.app.mode, MENU, "menu icons must be inactive while help is open")
        self.hold("help_close", seconds=2.0)
        self.assertFalse(self.app.help_open)
        self.idle(1.0)
        self.hold(CANVAS)
        self.assertEqual(self.app.mode, CANVAS)

    def test_help_button_in_the_menu_opens_help(self):
        self.hold("help", seconds=2.0)
        self.assertTrue(self.app.help_open)

    def test_help_text_reflects_current_settings(self):
        self.settings.set("dominant_hand", "left")
        joined = " ".join(t for _, t in self.app._help_lines())
        self.assertIn("preferred hand (left)", joined)

    def test_select_and_back_cues(self):
        self.hold(CANVAS)
        self.assertIn("select", self.sound.played)
        self.idle(1.0)
        self.hold("back")
        self.assertIn("back", self.sound.played)

    def test_camera_countdown_ticks_and_shutter(self):
        self.hold(CAMERA)
        self.idle(1.0)
        self.hold("capture", seconds=1.7)
        for _ in range(int(3.6 / 0.033)):
            self.step()
        self.assertEqual(self.sound.played.count("tick"), 3)
        self.assertEqual(self.sound.played.count("shutter"), 1)

    def test_no_cues_when_sound_is_off(self):
        self.app.handle_key(ord("m"))
        self.hold(CANVAS)
        self.assertEqual(self.sound.played, [])


if __name__ == "__main__":
    unittest.main()
