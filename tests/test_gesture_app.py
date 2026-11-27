"""End-to-end app tests (menu, canvas, camera, identify) with scripted synthetic hands."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase, FakeLegacyMode, H, W  # noqa: F401
from core.gesture_app import CAMERA, CANVAS, MENU, VOICE
from hand_fixtures import make_hand_at
from core.hand_tracker_enhanced import HandPose


class MenuTests(AppTestCase):
    def test_starts_in_menu_and_renders(self):
        out = self.step()
        self.assertEqual(self.app.mode, MENU)
        self.assertEqual(out.shape, (H, W, 3))

    def test_hold_opens_canvas(self):
        self.hold(CANVAS)
        self.assertEqual(self.app.mode, CANVAS)

    def test_pinch_click_opens_voice_and_its_exit_returns_to_menu(self):
        cx, cy = self.center(VOICE)
        self.step(make_hand_at(cx, cy))
        self.step(make_hand_at(cx, cy, pinch=True))
        self.assertEqual(self.app.mode, VOICE)
        for _ in range(5):
            self.step(make_hand_at(0.5, 0.9))
        self.assertEqual(self.app.mode, MENU)
        self.assertTrue(self.voice.cleaned)

    def test_hand_lines_are_drawn_and_can_be_hidden(self):
        hand = make_hand_at(0.5, 0.8)
        self.app.show_skeleton = True
        with_lines = self.step(hand)
        self.app.show_skeleton = False
        without = self.step(hand)

        def green(img):
            return int(((img[:, :, 1] == 255) & (img[:, :, 0] == 0) & (img[:, :, 2] == 0)).sum())

        self.assertGreater(green(with_lines), green(without) + 100)

    def test_debug_overlay_toggle_and_draw(self):
        hand = make_hand_at(0.5, 0.8)
        self.assertFalse(self.app.show_debug)
        self.app.handle_key(ord("d"))
        self.assertTrue(self.app.show_debug)
        out = self.step(hand)
        self.assertEqual(out.shape, (720, 1280, 3))
        self.app.handle_key(ord("d"))
        self.assertFalse(self.app.show_debug)

    def test_hand_elsewhere_does_nothing(self):
        for _ in range(100):
            self.step(make_hand_at(0.05, 0.95))
        self.assertEqual(self.app.mode, MENU)


class CanvasTests(AppTestCase):
    def test_pinch_draws_and_open_hand_does_not(self):
        self.enter_canvas()
        self.stroke(self.line(0.2), pinch=False)
        self.assertEqual(self.ink(), 0)
        self.stroke(self.line(0.2), pinch=True)
        self.assertGreater(self.ink(), 100)

    def test_separate_strokes_are_not_joined(self):
        self.enter_canvas()
        self.stroke([(0.2 + 0.01 * i, 0.5) for i in range(6)])
        self.stroke([(0.5, 0.5)], pinch=False)  # release
        self.stroke([(0.8 + 0.01 * i, 0.5) for i in range(6)])
        layer = self.app.canvas.canvas.merge_layers()
        gap = layer[int(0.5 * H) - 30: int(0.5 * H) + 30, int(0.45 * W): int(0.75 * W)]
        self.assertEqual(int(gap.sum()), 0, "a line was drawn between the two strokes")

    def test_pinching_on_the_toolbar_clicks_instead_of_drawing(self):
        self.enter_canvas()
        cx, cy = self.center("undo")
        self.step(make_hand_at(cx, cy))
        self.stroke([(cx, cy)] * 5)
        self.assertEqual(self.ink(), 0)

    def test_colour_button_changes_ink_colour(self):
        self.enter_canvas()
        self.hold("color:green")
        self.stroke(self.line(0.3))
        pix = self.app.canvas.canvas.merge_layers()
        drawn = pix[pix.any(axis=2)]
        self.assertTrue((drawn == (0, 255, 0)).all(axis=1).any())
        self.assertFalse((drawn == (0, 0, 255)).all(axis=1).any())

    def test_undo(self):
        self.enter_canvas()
        self.stroke(self.line(0.3))
        self.stroke([(0.5, 0.5)], pinch=False)
        self.assertGreater(self.ink(), 0)
        self.hold("undo")
        self.assertEqual(self.ink(), 0)

    def test_save_writes_a_png(self):
        self.enter_canvas()
        self.stroke(self.line(0.3))
        self.stroke([(0.5, 0.5)], pinch=False)
        self.hold("save")
        files = [f for _, _, names in os.walk(self.tmp.name) for f in names if f.endswith(".png")]
        self.assertEqual(len(files), 1)

    def test_back_returns_to_menu_and_reenter_keeps_drawing(self):
        self.enter_canvas()
        self.stroke(self.line(0.3))
        self.stroke([(0.5, 0.5)], pinch=False)
        ink = self.ink()
        self.hold("back")
        self.assertEqual(self.app.mode, MENU)
        for _ in range(30):
            self.step()
        self.hold(CANVAS)
        self.assertEqual(self.app.mode, CANVAS)
        self.assertEqual(self.ink(), ink)


if __name__ == "__main__":
    unittest.main()


class CameraAppTests(AppTestCase):
    def enter_camera(self):
        self.hold(CAMERA)
        self.assertEqual(self.app.mode, CAMERA)
        for _ in range(30):
            self.step()

    def photos(self):
        out = []
        for root, _, files in os.walk(self.tmp.name):
            out += [os.path.join(root, f) for f in files if f.endswith(".jpg")]
        return out

    def test_peace_sign_takes_a_clean_photo(self):
        import cv2

        self.frame[:] = 100  # recognisable camera content
        self.enter_camera()
        peace = make_hand_at(0.5, 0.5, pose=HandPose.PEACE)
        for _ in range(int(5.0 / 0.033)):  # hold 0.8s, count down 3s
            self.step(peace)
        files = self.photos()
        self.assertEqual(len(files), 1)
        img = cv2.imread(files[0])
        self.assertEqual(img.shape, (H, W, 3))
        self.assertLess(abs(float(img.mean()) - 100), 3, "photo contains overlays")

    def test_capture_button_and_back(self):
        self.enter_camera()
        self.hold("capture", seconds=1.7)
        for _ in range(int(3.5 / 0.033)):
            self.step()
        self.assertEqual(len(self.photos()), 1)
        self.hold("back")
        self.assertEqual(self.app.mode, MENU)

    def test_reentering_camera_starts_a_new_session(self):
        self.enter_camera()
        self.hold("capture", seconds=1.7)
        for _ in range(int(3.5 / 0.033)):
            self.step()
        self.assertEqual(len(self.app.camera.photos), 1)
        self.hold("back")
        for _ in range(30):
            self.step()
        self.hold(CAMERA)
        self.assertEqual(self.app.camera.photos, [])


class IdentifyTests(AppTestCase):
    def draw_circle(self):
        import math

        self.enter_canvas()
        pts = [
            (0.5 + 0.12 * math.cos(a / 20 * 2 * math.pi), 0.55 + 0.2 * math.sin(a / 20 * 2 * math.pi))
            for a in range(22)
        ]
        self.stroke(pts)
        self.stroke([(0.5, 0.9)], pinch=False)

    def test_identify_empty_canvas(self):
        self.enter_canvas()
        self.hold("identify")
        self.assertIn("Draw something", self.app._toast[0])

    def test_identify_confident_shape_does_not_call_the_ai(self):
        self.draw_circle()
        self.hold("identify")
        self.assertIn("circle", self.app._toast[0])
        self.assertEqual(self.analyzer.calls, 0)

    def test_identify_unsure_shape_asks_the_ai(self):
        import time

        self.settings.set("ai_drawings_consent", True)
        self.enter_canvas()
        self.stroke([(0.5 + 0.004 * i, 0.5 + 0.004 * (i % 3)) for i in range(6)])  # a tiny mark
        self.stroke([(0.5, 0.9)], pinch=False)
        self.hold("identify")
        for _ in range(50):
            if self.analyzer.calls:
                break
            time.sleep(0.02)
        # A tiny mark is not confidently classifiable, so Gemini is consulted
        self.assertEqual(self.analyzer.calls, 1)
