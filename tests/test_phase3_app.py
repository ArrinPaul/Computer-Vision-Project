"""Phase 3 in the whole app: Media mode, personal gestures and canvas upgrades.
Nothing here can press a real key: media actions go to a fake."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase, H, W
from core.gesture_app import CANVAS, GESTURES, MEDIA, MENU
from hand_fixtures import make_hand_at
from core.hand_tracker_enhanced import HandPose
from test_gesture_trainer import PEACE, samples_of

PALM = dict(pose=HandPose.OPEN_PALM, fingers=(1, 1, 1, 1, 1))


def palm_at(px, py):
    """An open palm whose palm centre (landmark 9) is at normalized (px, py)."""
    return make_hand_at(px - 0.09, py - 0.25, **PALM)


def peace_hand(y=0.7):
    return make_hand_at(0.5, y, fingers=PEACE, pose=HandPose.UNKNOWN)


class MediaModeTests(AppTestCase):
    def enter_media(self):
        self.hold(MEDIA)
        self.assertEqual(self.app.mode, MEDIA)
        self.idle(1.0)

    def test_menu_has_a_media_item_that_opens_and_goes_back(self):
        self.enter_media()
        self.hold("back")
        self.assertEqual(self.app.mode, MENU)

    def test_on_screen_buttons_run_the_matching_actions(self):
        self.enter_media()
        for bid in ("m_prev", "m_play", "m_next", "m_vol_down", "m_vol_up", "m_mute"):
            self.hold(bid, seconds=1.8)
        self.assertEqual(self.media_actions.ran,
                         ["prev_track", "play_pause", "next_track", "volume_down", "volume_up", "mute"])

    def test_swipe_right_is_next_and_swipe_left_is_previous(self):
        self.enter_media()
        for i in range(8):
            self.step(make_hand_at(0.2 + 0.08 * i, 0.7, velocity=(2.5, 0.0)))
        self.assertIn("next_track", self.media_actions.ran)
        self.idle(1.5)
        for i in range(8):
            self.step(make_hand_at(0.8 - 0.08 * i, 0.7, velocity=(-2.5, 0.0)))
        self.assertIn("prev_track", self.media_actions.ran)

    def test_palm_hold_toggles_play_pause_once(self):
        self.enter_media()
        for _ in range(int(2.0 / 0.033)):
            self.step(make_hand_at(0.5, 0.7, **PALM))
        self.assertEqual(self.media_actions.ran, ["play_pause"])

    def test_pinch_and_move_changes_the_volume(self):
        self.enter_media()
        for _ in range(8):
            self.step(make_hand_at(0.5, 0.7, pinch=True))
        for i in range(12):
            self.step(make_hand_at(0.5, 0.7 - 0.01 * i, pinch=True))
        self.assertGreater(self.media_actions.volume(), 55)

    def test_media_gestures_do_nothing_outside_media_mode(self):
        for _ in range(int(2.0 / 0.033)):
            self.step(make_hand_at(0.5, 0.75, **PALM))
        self.assertEqual(self.media_actions.ran, [])

    def test_works_when_media_control_is_unavailable(self):
        self.media_actions.available = False
        self.enter_media()
        out = self.step(make_hand_at(0.5, 0.7))
        self.assertEqual(out.shape, (H, W, 3))


class PersonalGestureTests(AppTestCase):
    def open_gestures(self):
        self.app.open_mode(MEDIA)
        self.idle(1.0)
        self.hold("gestures")
        self.assertEqual(self.app.mode, GESTURES)
        self.idle(1.0)

    def record(self, hand_fn, seconds=6.0):
        self.hold("record")
        for _ in range(int(seconds / 0.033)):
            self.step(hand_fn())

    def test_recording_creates_a_gesture_and_selects_it(self):
        self.open_gestures()
        self.record(lambda: peace_hand(0.55))
        self.assertEqual(self.library.names(), ["Gesture 1"])
        self.assertEqual(self.app._selected, "Gesture 1")
        self.assertGreaterEqual(len(self.library.get("Gesture 1").samples), 12)

    def test_recording_without_a_hand_fails_cleanly(self):
        self.open_gestures()
        self.hold("record")
        self.idle(6.0)
        self.assertEqual(self.library.names(), [])
        self.assertFalse(self.app.recorder.active)

    def test_cancel_stops_a_recording(self):
        self.open_gestures()
        self.hold("record")
        self.assertTrue(self.app.recorder.active)
        self.hold("cancel", seconds=2.0)
        self.assertFalse(self.app.recorder.active)
        self.assertEqual(self.library.names(), [])

    def test_action_button_cycles_the_selected_gestures_action(self):
        self.library.add(samples_of(PEACE), "peace")
        self.open_gestures()
        self.hold("action", seconds=1.8)
        self.assertEqual(self.library.get("peace").action, "none", "nothing is selected yet")
        self.hold("g:peace", seconds=1.8)
        self.assertEqual(self.app._selected, "peace")
        self.hold("action", seconds=1.8)
        self.assertEqual(self.library.get("peace").action, "play_pause")

    def test_delete_needs_a_second_confirmation(self):
        self.library.add(samples_of(PEACE), "peace")
        self.open_gestures()
        self.hold("g:peace", seconds=1.8)
        self.hold("delete", seconds=1.8)
        self.assertEqual(self.library.names(), ["peace"], "one press must not delete")
        self.hold("delete", seconds=2.0)
        self.assertEqual(self.library.names(), [])

    def test_a_taught_gesture_runs_its_action_in_media_mode(self):
        self.library.add(samples_of(PEACE), "peace")
        self.library.set_action("peace", "mute")
        self.app.open_mode(MEDIA)
        for _ in range(int(2.0 / 0.033)):
            self.step(peace_hand(0.75))
        self.assertEqual(self.media_actions.ran, ["mute"])

    def test_a_taught_gesture_does_nothing_in_the_menu_or_on_the_canvas(self):
        self.library.add(samples_of(PEACE), "peace")
        self.library.set_action("peace", "mute")
        for _ in range(int(2.0 / 0.033)):
            self.step(peace_hand(0.85))
        self.enter_canvas()
        for _ in range(int(2.0 / 0.033)):
            self.step(peace_hand(0.85))
        self.assertEqual(self.media_actions.ran, [])

    def test_recognition_is_shown_on_the_gestures_screen(self):
        self.library.add(samples_of(PEACE), "peace")
        self.open_gestures()
        for _ in range(5):
            self.step(peace_hand(0.55))
        # no crash and the screen still renders with a recognised pose
        self.assertEqual(self.app.mode, GESTURES)


class CanvasUpgradeTests(AppTestCase):
    def draw_line(self, y=0.5):
        self.stroke([(0.3 + 0.01 * i, y) for i in range(19)])
        self.stroke([(0.5, 0.9)], pinch=False)

    def test_open_palm_erases_and_undo_brings_it_back(self):
        self.enter_canvas()
        self.draw_line()
        before = self.ink()
        self.assertGreater(before, 100)
        for _ in range(10):                       # hold the palm still first
            self.step(palm_at(0.26, 0.5))
        for i in range(60):                        # then sweep across the stroke
            self.step(palm_at(0.26 + 0.005 * i, 0.5))
        self.step()
        self.assertEqual(self.ink(), 0)
        self.hold("undo")
        self.assertGreater(self.ink(), 100, "one undo should restore the whole erased sweep")

    def test_a_palm_that_is_not_over_ink_changes_nothing_and_a_quick_wave_does_not_erase(self):
        self.enter_canvas()
        self.draw_line()
        before = self.ink()
        for _ in range(5):                         # 0.15s: shorter than the hold
            self.step(palm_at(0.4, 0.5))
        self.step()
        self.assertEqual(self.ink(), before)

    def test_redo_button(self):
        self.enter_canvas()
        self.draw_line()
        ink = self.ink()
        self.hold("undo", seconds=1.8)
        self.assertEqual(self.ink(), 0)
        self.hold("redo", seconds=1.8)
        self.assertEqual(self.ink(), ink)

    def test_pen_size_buttons_change_the_stroke_width(self):
        self.enter_canvas()
        self.draw_line(y=0.4)
        thin = self.ink()
        self.hold("size+", seconds=3.4)            # two activations: size 3 -> 7
        self.assertEqual(self.app.canvas.current_tool.size, 7)
        self.app.canvas.canvas.clear()
        self.app._ink_dirty = True
        self.draw_line(y=0.4)
        self.assertGreater(self.ink(), thin * 1.8)
        self.hold("size-", seconds=3.4)
        self.assertEqual(self.app.canvas.current_tool.size, 3)

    def test_pen_size_is_limited(self):
        self.enter_canvas()
        self.app.canvas.set_brush_size(1)
        self.hold("size-", seconds=1.8)
        self.assertEqual(self.app.canvas.current_tool.size, 1)

    def test_leaving_the_canvas_mid_erase_resets_the_eraser(self):
        self.enter_canvas()
        for _ in range(20):
            self.step(palm_at(0.5, 0.6))
        self.assertTrue(self.app._erasing)
        self.app.open_mode(MENU)
        self.assertFalse(self.app._erasing)
        self.assertIsNone(self.app._eraser_pos)


if __name__ == "__main__":
    unittest.main()
