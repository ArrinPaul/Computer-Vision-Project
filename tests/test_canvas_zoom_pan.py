"""Integration tests for Canvas two-hand zoom and pan."""

import os
import sys
import time
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase, H, W
from modes.canvas_view import View
from core.gesture_app import CANVAS
from hand_fixtures import make_hand_at
from core.hand_tracker_enhanced import HandPose
from screens.canvas import CanvasScreen


class CanvasZoomPanAppTests(AppTestCase):
    def setUp(self):
        super().setUp()
        self.enter_canvas()
        self.canvas_screen: CanvasScreen = self.app.screens[CANVAS]

    def test_two_hand_pinch_zooms_and_suppresses_drawing(self):
        """Pinching with both hands initiates navigation; drawing is suppressed and ink count remains 0."""
        self.assertEqual(self.ink(), 0)
        self.assertTrue(self.canvas_screen.view.identity)

        # Hold two pinching hands for > 0.25s
        for _ in range(10):  # ~0.33s
            h0 = make_hand_at(0.40, 0.50, pinch=True, hand_id=0)
            h1 = make_hand_at(0.60, 0.50, pinch=True, hand_id=1)
            self.step([h0, h1])

        self.assertTrue(self.canvas_screen.navigator.active)
        self.assertEqual(self.ink(), 0)  # Drawing suppressed!

        # Spread hands wider (distance grows from 0.20 to 0.40)
        for _ in range(10):
            h0 = make_hand_at(0.30, 0.50, pinch=True, hand_id=0)
            h1 = make_hand_at(0.70, 0.50, pinch=True, hand_id=1)
            self.step([h0, h1])

        self.assertGreater(self.canvas_screen.view.scale, 1.5)
        self.assertEqual(self.ink(), 0)  # Still no ink

    def test_lockout_after_one_hand_releases(self):
        """When one hand releases pinch, the remaining pinching hand cannot draw until released and re-pinched."""
        # 1. Engage navigation
        for _ in range(10):
            h0 = make_hand_at(0.40, 0.50, pinch=True, hand_id=0)
            h1 = make_hand_at(0.60, 0.50, pinch=True, hand_id=1)
            self.step([h0, h1])
        self.assertTrue(self.canvas_screen.navigator.active)

        # 2. Hand 1 releases, Hand 0 continues moving while pinching
        for i in range(10):
            h0 = make_hand_at(0.40 + 0.01 * i, 0.50, pinch=True, hand_id=0)
            h1 = make_hand_at(0.60, 0.50, pinch=False, hand_id=1)
            self.step([h0, h1])

        self.assertFalse(self.canvas_screen.navigator.active)
        self.assertEqual(self.ink(), 0)  # Lockout prevented Hand 0 from drawing!

        # 3. Release Hand 0
        h0_open = make_hand_at(0.50, 0.50, pinch=False, hand_id=0)
        self.step([h0_open])
        self.assertFalse(self.canvas_screen._draw_lockout)

        # 4. Now a fresh pinch draws successfully
        for i in range(5):
            h0_draw = make_hand_at(0.50 + 0.02 * i, 0.50, pinch=True, hand_id=0)
            self.step([h0_draw])
        self.assertGreater(self.ink(), 0)

    def test_drawing_while_zoomed_lands_at_canvas_coords(self):
        """Drawing while zoomed 2x about center lands at expected canvas coordinates."""
        # Zoom 2x about center (640, 360) starting from identity
        self.canvas_screen.view = View().zoomed_about(640, 360, 2.0)
        self.app.canvas.view_scale = 2.0

        # Draw a small horizontal line across screen center
        # Screen coords: x from 600 to 680 at y=360
        # Canvas coords under 2x zoom about (640, 360):
        # cx = (sx - ox) / scale. Since sx=640 => cx=640.
        for sx in range(600, 680, 5):
            norm_x = sx / (W - 1)
            norm_y = 360.0 / (H - 1)
            h = make_hand_at(norm_x, norm_y, pinch=True, hand_id=0)
            self.step([h])

        # Verify pixels on canvas layer near (640, 360)
        layer = self.app.canvas.canvas.get_active_layer()
        self.assertIsNotNone(layer)
        # Check that center area has ink
        center_region = layer[355:365, 620:660]
        self.assertTrue(center_region.any())

    def test_pen_thickness_constant_on_screen(self):
        """At 2x zoom, canvas thickness is halved so on-screen rendered thickness is constant."""
        self.canvas_screen.view = View(scale=2.0)
        self.app.canvas.view_scale = 2.0
        self.app.canvas.current_tool.size = 6

        # Draw line
        self.app.canvas._draw_line((100, 100), (200, 100))
        layer = self.app.canvas.canvas.get_active_layer()

        # Canvas line thickness with thickness parameter 3 fills 5 pixel rows in OpenCV
        ink_rows = np.where(layer[:, 150].any(axis=1))[0]
        self.assertEqual(len(ink_rows), 5)

    def test_zoom_reset_button(self):
        """Clicking '1:1' button resets zoom and pan back to identity."""
        self.canvas_screen.view = View(scale=2.5, ox=120.0, oy=-80.0)
        self.app.canvas.view_scale = 2.5
        self.assertFalse(self.canvas_screen.view.identity)

        # Trigger zoom_reset action
        self.canvas_screen._run_canvas_action("zoom_reset", now=self.t)
        self.assertTrue(self.canvas_screen.view.identity)
        self.assertEqual(self.app.canvas.view_scale, 1.0)

    def test_warp_cache_is_reused(self):
        """Warp cache is reused when ink and view have not changed."""
        self.canvas_screen.view = View(scale=2.0, ox=10.0, oy=10.0)
        # Stroke some ink
        self.app.canvas._draw_line((100, 100), (200, 100))
        self.app._ink_dirty = True

        # Frame 1: populates warp cache
        self.step()
        self.assertIsNotNone(self.canvas_screen._warp_cache)
        cache_first = self.canvas_screen._warp_cache

        # Frame 2: no changes, same cache tuple
        self.step()
        self.assertIs(self.canvas_screen._warp_cache, cache_first)


    def test_eraser_scales_and_cleans_canvas_coords(self):
        """Erasing while zoomed 2x maps screen palm coords to canvas coords and scales radius."""
        # Draw some ink at (200, 200)
        self.app.canvas._draw_line((180, 200), (220, 200))
        self.app._ink_dirty = True
        self.assertGreater(self.ink(), 0)

        # Set zoom 2x
        self.canvas_screen.view = View(scale=2.0, ox=0.0, oy=0.0)
        self.app.canvas.view_scale = 2.0

        # Erase: hand palm (landmark 9) at screen (400, 400), which corresponds to canvas (200, 200)
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM, hand_id=0)
        palm.landmarks[9] = [400.0 / (W - 1), 400.0 / (H - 1), 0.0]
        for _ in range(15):  # hold palm for > 0.25s
            self.step([palm])

        # Ink near (200, 200) should be erased
        layer = self.app.canvas.canvas.get_active_layer()
        self.assertEqual(int(layer[195:205, 180:220].any(axis=2).sum()), 0)

    def test_save_and_identify_use_unzoomed_raster(self):
        """Saving and shape identify operate on the full 1280x720 canvas, not the viewport."""
        self.canvas_screen.view = View(scale=3.0, ox=-500.0, oy=-300.0)

        # Draw on canvas
        self.app.canvas._draw_line((300, 300), (400, 300))
        self.app._ink_dirty = True

        # Call identify
        self.canvas_screen._identify(now=self.t)
        # Toast should not say "Draw something first" because unzoomed raster has ink
        self.assertNotIn("Draw something first", self.app._toast[0])

    def test_undo_redo_work_while_zoomed(self):
        """Undo and redo work correctly while canvas is zoomed."""
        self.canvas_screen.view = View(scale=2.5, ox=100.0, oy=100.0)

        self.stroke(self.line(0.3))
        ink_drawn = self.ink()
        self.assertGreater(ink_drawn, 0)

        # Undo
        self.canvas_screen._run_canvas_action("undo", now=self.t)
        self.assertEqual(self.ink(), 0)

        # Redo
        self.canvas_screen._run_canvas_action("redo", now=self.t)
        self.assertEqual(self.ink(), ink_drawn)


if __name__ == "__main__":
    unittest.main()
