import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_harness import AppTestCase, H, W
from hand_fixtures import make_hand_at
from core.idle import IdleGovernor


def run(gov, start, seconds, hands_at=lambda t: False, dt=1 / 30):
    """Simulate the main loop; returns how many frames were tracked."""
    tracked, t = 0, start
    while t < start + seconds:
        if gov.should_track(t):
            tracked += 1
            gov.update(hands_at(t), t)
        t += dt
    return tracked, t


class IdleGovernorTests(unittest.TestCase):
    def test_tracks_every_frame_while_a_hand_is_present(self):
        gov = IdleGovernor()
        tracked, _ = run(gov, 0.0, 20.0, hands_at=lambda t: True)
        self.assertEqual(tracked, 600)
        self.assertFalse(gov.idle(20.0))

    def test_tracks_every_frame_until_idle_after_seconds(self):
        gov = IdleGovernor(idle_after=8.0)
        tracked, t = run(gov, 0.0, 7.5)
        self.assertAlmostEqual(tracked, 7.5 * 30, delta=1, msg="no skipping before the idle delay")
        self.assertFalse(gov.idle(7.5))

    def test_goes_idle_and_tracks_only_a_few_times_a_second(self):
        gov = IdleGovernor(idle_after=8.0, idle_interval=0.25)
        _, t = run(gov, 0.0, 8.5)
        self.assertTrue(gov.idle(t))
        tracked, _ = run(gov, t, 10.0)
        self.assertLessEqual(tracked, 42)   # ~4 per second instead of 30
        self.assertGreaterEqual(tracked, 38)

    def test_wakes_up_as_soon_as_a_hand_is_seen(self):
        gov = IdleGovernor(idle_after=8.0, idle_interval=0.25)
        _, t = run(gov, 0.0, 12.0)
        self.assertTrue(gov.idle(t))
        while not gov.should_track(t):   # the next tracking attempt, within one interval
            t += 1 / 30
        gov.update(True, t)
        self.assertFalse(gov.idle(t))
        for _ in range(30):              # from here on, every frame is tracked
            t += 1 / 30
            self.assertTrue(gov.should_track(t))
            gov.update(True, t)

    def test_wake_delay_is_at_most_one_idle_interval(self):
        gov = IdleGovernor(idle_after=2.0, idle_interval=0.25)
        _, t = run(gov, 0.0, 5.0)
        appears = t + 0.1
        seen_at = None
        while seen_at is None and t < appears + 1.0:
            if gov.should_track(t):
                if t >= appears:
                    seen_at = t
                gov.update(t >= appears, t)
            t += 1 / 30
        self.assertLessEqual(seen_at - appears, 0.25 + 1 / 30 + 1e-9)

    def test_a_brief_hand_loss_does_not_go_idle(self):
        gov = IdleGovernor(idle_after=8.0)
        run(gov, 0.0, 5.0, hands_at=lambda t: True)
        tracked, t = run(gov, 5.0, 4.0)       # hand gone for 4 s
        self.assertFalse(gov.idle(t))
        self.assertGreaterEqual(tracked, 110)

    def test_idle_timer_starts_with_the_first_frame_not_at_time_zero(self):
        gov = IdleGovernor(idle_after=8.0)
        tracked, _ = run(gov, 1000.0, 3.0)    # large absolute clock, 3 s of no hand
        self.assertAlmostEqual(tracked, 90, delta=1)


class IdleIndicatorTests(AppTestCase):
    def test_indicator_only_shows_while_idle(self):
        self.app.idle = False
        awake = self.step(make_hand_at(0.5, 0.9))
        self.app.idle = True
        asleep = self.step(None)
        self.app.idle = False
        asleep_off = self.step(None)
        diff_on = int((asleep != asleep_off).any(axis=2).sum())
        self.assertGreater(diff_on, 200, "an idle marker should be drawn")
        self.assertEqual(awake.shape, (H, W, 3))


if __name__ == "__main__":
    unittest.main()
