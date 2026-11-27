"""Unit tests for canvas view affine math and two-hand navigator."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modes.canvas_view import TwoHandNavigator, View


class CanvasViewMathTests(unittest.TestCase):
    def test_round_trip_screen_to_canvas(self):
        """to_canvas(to_screen(p)) == p across multiple scales and offsets."""
        views = [
            View(scale=1.0, ox=0.0, oy=0.0),
            View(scale=2.0, ox=100.0, oy=-50.0),
            View(scale=0.5, ox=-200.0, oy=300.0),
            View(scale=3.5, ox=450.0, oy=120.0),
        ]
        test_points = [(0.0, 0.0), (640.0, 360.0), (1280.0, 720.0), (-50.0, 800.0)]
        for v in views:
            for p in test_points:
                sp = v.to_screen(*p)
                cp = v.to_canvas(*sp)
                self.assertAlmostEqual(cp[0], p[0], places=5)
                self.assertAlmostEqual(cp[1], p[1], places=5)

    def test_zoomed_about_pivot_preserves_canvas_point(self):
        """zoomed_about(pivot, k): the canvas point under pivot remains fixed."""
        v = View(scale=1.0, ox=0.0, oy=0.0)
        pivot = (640.0, 360.0)
        target_cp = v.to_canvas(*pivot)

        v2 = v.zoomed_about(pivot[0], pivot[1], new_scale=2.5)
        self.assertAlmostEqual(v2.scale, 2.5)

        # The canvas point under the same screen pivot must be unchanged
        cp2 = v2.to_canvas(*pivot)
        self.assertAlmostEqual(cp2[0], target_cp[0], places=5)
        self.assertAlmostEqual(cp2[1], target_cp[1], places=5)

    def test_panned(self):
        """panned(dx, dy) shifts ox and oy without changing scale."""
        v = View(scale=2.0, ox=100.0, oy=50.0)
        v2 = v.panned(25.0, -10.0)
        self.assertEqual(v2.scale, 2.0)
        self.assertEqual(v2.ox, 125.0)
        self.assertEqual(v2.oy, 40.0)

    def test_clamp_limits(self):
        """Scale clamped to [0.5, 4.0] and at least 25% of canvas stays on screen."""
        w, h = 1280, 720

        # Scale limits
        v_too_small = View(scale=0.1, ox=0, oy=0).clamped(w, h, min_scale=0.5, max_scale=4.0)
        self.assertEqual(v_too_small.scale, 0.5)

        v_too_large = View(scale=10.0, ox=0, oy=0).clamped(w, h, min_scale=0.5, max_scale=4.0)
        self.assertEqual(v_too_large.scale, 4.0)

        # Extreme pans: keep at least 25% on screen
        v_far_left = View(scale=1.0, ox=-2000.0, oy=0.0).clamped(w, h, keep=0.25)
        # min_ox = 0.25 * 1280 - 1280 = -960
        self.assertEqual(v_far_left.ox, -960.0)

        v_far_right = View(scale=1.0, ox=2000.0, oy=0.0).clamped(w, h, keep=0.25)
        # max_ox = 1280 - 0.25 * 1280 = 960
        self.assertEqual(v_far_right.ox, 960.0)

    def test_matrix_mapping(self):
        """Affine matrix maps canvas point (cx, cy) to expected screen point."""
        v = View(scale=2.0, ox=100.0, oy=50.0)
        M = v.matrix()
        self.assertEqual(M.shape, (2, 3))

        cx, cy = 200.0, 150.0
        # Screen point according to affine matrix:
        sx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
        sy = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]

        expected_sx, expected_sy = v.to_screen(cx, cy)
        self.assertAlmostEqual(sx, expected_sx)
        self.assertAlmostEqual(sy, expected_sy)

    def test_identity_property(self):
        self.assertTrue(View().identity)
        self.assertTrue(View(scale=1.0, ox=0.0, oy=0.0).identity)
        self.assertFalse(View(scale=1.1, ox=0.0, oy=0.0).identity)
        self.assertFalse(View(scale=1.0, ox=5.0, oy=0.0).identity)


class TwoHandNavigatorTests(unittest.TestCase):
    def setUp(self):
        self.nav = TwoHandNavigator(hold=0.2, deadband_px=6.0, deadband_ratio=0.03, width=1280, height=720)

    def test_start_hold_threshold(self):
        """Navigator starts only after hold (0.2s) of continuous two-hand pinch."""
        v0 = View(scale=1.0, ox=0.0, oy=0.0)
        p1 = (500.0, 360.0)
        p2 = (700.0, 360.0)

        # First frame: not active
        v = self.nav.update((p1, p2), v0, now=1.0)
        self.assertFalse(self.nav.active)
        self.assertEqual(v, v0)

        # 0.1s later: still not active
        v = self.nav.update((p1, p2), v0, now=1.1)
        self.assertFalse(self.nav.active)

        # 0.2s reached: active
        v = self.nav.update((p1, p2), v0, now=1.2)
        self.assertTrue(self.nav.active)

    def test_release_ends_navigation(self):
        """points=None ends navigation immediately and returns current view."""
        v0 = View(scale=1.0, ox=0.0, oy=0.0)
        p1 = (500.0, 360.0)
        p2 = (700.0, 360.0)

        self.nav.update((p1, p2), v0, now=1.0)
        self.nav.update((p1, p2), v0, now=1.25)
        self.assertTrue(self.nav.active)

        # Hand releases
        v_final = self.nav.update(None, View(scale=1.5, ox=50.0, oy=50.0), now=1.3)
        self.assertFalse(self.nav.active)
        self.assertEqual(v_final.scale, 1.5)

    def test_spreading_hands_doubles_scale(self):
        """Doubling the distance between hands doubles the view scale."""
        v0 = View(scale=1.0, ox=0.0, oy=0.0)
        p1 = (540.0, 360.0)
        p2 = (740.0, 360.0)  # distance = 200

        self.nav.update((p1, p2), v0, now=1.0)
        self.nav.update((p1, p2), v0, now=1.25)
        self.assertTrue(self.nav.active)

        # Spread to distance = 400 about the same midpoint (640, 360)
        p1_spread = (440.0, 360.0)
        p2_spread = (840.0, 360.0)
        v = self.nav.update((p1_spread, p2_spread), v0, now=1.3)

        self.assertAlmostEqual(v.scale, 2.0, places=2)
        # Midpoint is still (640, 360)
        cp_mid = v.to_canvas(640.0, 360.0)
        self.assertAlmostEqual(cp_mid[0], 640.0, places=1)
        self.assertAlmostEqual(cp_mid[1], 360.0, places=1)

    def test_moving_both_hands_pans_without_scaling(self):
        """Translating both hands by (+50, +30) pans the view without changing scale."""
        v0 = View(scale=1.0, ox=0.0, oy=0.0)
        p1 = (540.0, 360.0)
        p2 = (740.0, 360.0)

        self.nav.update((p1, p2), v0, now=1.0)
        self.nav.update((p1, p2), v0, now=1.25)

        # Pan hands by (+50, +30)
        p1_pan = (590.0, 390.0)
        p2_pan = (790.0, 390.0)
        v = self.nav.update((p1_pan, p2_pan), v0, now=1.3)

        self.assertAlmostEqual(v.scale, 1.0, places=2)
        self.assertAlmostEqual(v.ox, 50.0, places=1)
        self.assertAlmostEqual(v.oy, 30.0, places=1)

    def test_deadband_ignores_tiny_jitter(self):
        """Tiny distance and translation changes below deadband thresholds are ignored."""
        v0 = View(scale=1.0, ox=0.0, oy=0.0)
        p1 = (540.0, 360.0)
        p2 = (740.0, 360.0)

        self.nav.update((p1, p2), v0, now=1.0)
        self.nav.update((p1, p2), v0, now=1.25)

        # Jitter: 1 px move (deadband is 6px translation, 3% distance = 6px)
        p1_jitter = (541.0, 360.0)
        p2_jitter = (741.0, 360.0)
        v = self.nav.update((p1_jitter, p2_jitter), v0, now=1.3)
        self.assertEqual(v, v0)


if __name__ == "__main__":
    unittest.main()
