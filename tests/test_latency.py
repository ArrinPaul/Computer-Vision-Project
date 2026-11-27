"""Latency and speed: One Euro smoothing, frame stats, and a per-frame time
budget for the canvas screen."""

import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from core.interaction import CursorSmoother, OneEuroFilter
from core.perf import FrameStats

DT = 1 / 30


def run(f, xs):
    return [f.filter(x, i * DT) for i, x in enumerate(xs)]


class OneEuroTests(unittest.TestCase):
    def test_first_sample_passes_through(self):
        self.assertEqual(OneEuroFilter().filter(123.0, 0.0), 123.0)

    def test_jitter_at_rest_is_strongly_reduced(self):
        xs = [500 + (3 if i % 2 else -3) for i in range(90)]
        ys = run(OneEuroFilter(1.2, 0.02), xs)
        self.assertLess(max(ys[30:]) - min(ys[30:]), 2.0)  # input swings 6 px

    def test_fast_motion_has_little_lag(self):
        ramp = [i * 1500 * DT for i in range(60)]  # 1500 px/s
        lag = ramp[-1] - run(OneEuroFilter(1.2, 0.02), ramp)[-1]
        fixed, e = ramp[-1], ramp[0]
        for x in ramp:
            e = 0.35 * x + 0.65 * e
        self.assertLess(lag, 20.0)
        self.assertLess(lag, (ramp[-1] - e) / 3, "should clearly beat a fixed 0.35 smoother")

    def test_repeated_or_earlier_timestamps_do_not_crash_or_jump(self):
        f = OneEuroFilter()
        f.filter(10.0, 1.0)
        self.assertEqual(f.filter(50.0, 1.0), 10.0)
        self.assertEqual(f.filter(50.0, 0.5), 10.0)

    def test_cursor_smoother_returns_ints_and_resets(self):
        s = CursorSmoother()
        self.assertEqual(s.update(100, 200, 0.0), (100, 200))
        x, y = s.update(110, 200, DT)
        self.assertIsInstance(x, int)
        s.reset()
        self.assertEqual(s.update(5, 5, 9.0), (5, 5))


class FrameStatsTests(unittest.TestCase):
    def test_stage_average_and_fps(self):
        s = FrameStats()
        for i in range(10):
            with s.stage("work"):
                time.sleep(0.002)
            s.frame_done(now=i * 0.05)
        self.assertGreater(s.avg_ms("work"), 1.5)
        self.assertAlmostEqual(s.fps, 20.0, places=3)
        self.assertEqual(s.avg_ms("missing"), 0.0)
        s.add("extra", 40.0)
        s.add("extra", 60.0)
        self.assertEqual(s.avg_ms("extra"), 50.0)

    def test_draw_overlay_changes_pixels(self):
        s = FrameStats()
        with s.stage("app"):
            pass
        s.frame_done(now=0.0)
        s.frame_done(now=0.04)
        img = np.zeros((100, 600, 3), np.uint8)
        s.draw(img)
        self.assertGreater(int(img.sum()), 0)


class FrameBudgetTests(unittest.TestCase):
    """Guards against the canvas screen becoming slow again (it once cost ~38 ms)."""

    def test_canvas_screen_frame_time(self):
        import math
        import tempfile

        from core.gesture_app import CANVAS, GestureApp
        from hand_fixtures import make_hand_at

        W, H = 1280, 720
        app = GestureApp(W, H, save_dir=tempfile.mkdtemp(), analyzer=object())
        app.open_mode(CANVAS)
        frame = ((np.indices((H, W, 3)).sum(axis=0) * 7) % 255).astype(np.uint8)
        t = [100.0]

        def step(i, pinch):
            t[0] += 0.033
            app.step(frame, [make_hand_at(0.3 + 0.004 * i, 0.5 + 0.1 * math.sin(i / 5), pinch=pinch)], t[0])

        for i in range(10):
            step(i, False)  # warm up
        t0 = time.perf_counter()
        for i in range(40):
            step(i, False)
        idle_ms = (time.perf_counter() - t0) / 40 * 1000
        t0 = time.perf_counter()
        for i in range(40):
            step(i, True)
        draw_ms = (time.perf_counter() - t0) / 40 * 1000
        # generous bounds (CI machines are slow) but far below the old ~38 ms
        self.assertLess(idle_ms, 15.0, f"idle canvas frame took {idle_ms:.1f} ms")
        self.assertLess(draw_ms, 20.0, f"drawing frame took {draw_ms:.1f} ms")


if __name__ == "__main__":
    unittest.main()
