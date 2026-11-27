import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from app_harness import FakeMediaActions
from core.gesture_engine import GestureEvent, GestureType
from core.gesture_trainer import GestureLibrary, extract_features
from hand_fixtures import make_hand_at, make_landmarks
from core.hand_tracker_enhanced import HandPose
from modes.media_mode import MediaMode
from test_gesture_trainer import PEACE, samples_of


FakeActions = FakeMediaActions


def swipe(kind, t):
    return GestureEvent(GestureType(kind), 0.9, t, [0], {})


class MediaModeBase(unittest.TestCase):
    def setUp(self):
        self.actions = FakeActions()
        self.lib = GestureLibrary(path=None)
        self.mode = MediaMode(self.actions, self.lib)
        self.palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.point = make_hand_at(0.5, 0.5)

    def feed(self, hand, seconds, start, pinching=False, over_button=False, pinch_y=0.5, dt=0.033, events=()):
        t, notes = start, []
        while t < start + seconds:
            n = self.mode.update(hand, list(events), pinching, over_button, pinch_y, t)
            if n:
                notes.append(n)
            t += dt
        return notes, t


class SwipeTests(MediaModeBase):
    def test_swipes_change_track(self):
        self.mode.update(self.point, [swipe("swipe_right", 1.0)], False, False, 0.5, 1.0)
        self.mode.update(self.point, [swipe("swipe_left", 3.0)], False, False, 0.5, 3.0)
        self.assertEqual(self.actions.ran, ["next_track", "prev_track"])

    def test_cooldown_blocks_a_double_swipe(self):
        self.mode.update(self.point, [swipe("swipe_right", 1.0)], False, False, 0.5, 1.0)
        self.mode.update(self.point, [swipe("swipe_right", 1.3)], False, False, 0.5, 1.3)
        self.assertEqual(self.actions.ran, ["next_track"])

    def test_vertical_swipes_and_swipes_while_pinching_are_ignored(self):
        self.mode.update(self.point, [swipe("swipe_up", 1.0)], False, False, 0.5, 1.0)
        self.mode.update(self.point, [swipe("swipe_right", 5.0)], True, False, 0.5, 5.0)
        self.assertEqual(self.actions.ran, [])


class PalmTests(MediaModeBase):
    def test_palm_hold_plays_once_and_rearms_after_letting_go(self):
        self.feed(self.palm, 1.5, 0.0)
        self.assertEqual(self.actions.ran, ["play_pause"], "holding must not repeat")
        _, t = self.feed(self.point, 0.2, 1.5)
        self.feed(self.palm, 1.2, t)
        self.assertEqual(self.actions.ran, ["play_pause", "play_pause"])

    def test_short_palm_does_nothing_and_progress_is_reported(self):
        _, t = self.feed(self.palm, 0.4, 0.0)
        self.assertEqual(self.actions.ran, [])
        self.assertGreater(self.mode.palm_progress(t), 0.3)
        self.feed(self.point, 0.1, t)
        self.assertEqual(self.mode.palm_progress(t + 0.2), 0.0)


class VolumeTests(MediaModeBase):
    def test_pinch_and_move_up_raises_the_volume_relative_to_the_start(self):
        t = 0.0
        _, t = self.feed(self.point, 0.2, t, pinching=True, pinch_y=0.5)      # anchor at 50%
        _, t = self.feed(self.point, 0.5, t, pinching=True, pinch_y=0.4)      # up by 0.1 -> +12
        self.assertEqual(self.actions.volume(), 62)
        self.assertEqual(self.mode.volume_display[0], 62)

    def test_moving_down_lowers_it_and_it_clamps(self):
        t = 0.0
        _, t = self.feed(self.point, 0.2, t, pinching=True, pinch_y=0.2)
        self.feed(self.point, 0.5, t, pinching=True, pinch_y=0.95)
        self.assertEqual(self.actions.volume(), 0)

    def test_a_new_pinch_re_anchors(self):
        t = 0.0
        _, t = self.feed(self.point, 0.2, t, pinching=True, pinch_y=0.5)
        _, t = self.feed(self.point, 0.4, t, pinching=True, pinch_y=0.4)
        _, t = self.feed(self.point, 0.2, t, pinching=False)
        before = self.actions.volume()
        self.feed(self.point, 0.4, t, pinching=True, pinch_y=0.9)   # new pinch starts low: no jump
        self.assertEqual(self.actions.volume(), before)

    def test_pinching_over_a_button_does_not_touch_the_volume(self):
        self.feed(self.point, 0.5, 0.0, pinching=True, over_button=True, pinch_y=0.5)
        self.feed(self.point, 0.5, 1.0, pinching=True, over_button=True, pinch_y=0.1)
        self.assertEqual(self.actions.sets, [])

    def test_changes_are_rate_limited(self):
        t = 0.0
        _, t = self.feed(self.point, 0.1, t, pinching=True, pinch_y=0.5)
        self.feed(self.point, 1.0, t, pinching=True, pinch_y=0.2, dt=0.001)
        self.assertLess(len(self.actions.sets), 15)

    def test_unreadable_volume_is_safe(self):
        self.actions._volume = None
        self.feed(self.point, 0.5, 0.0, pinching=True, pinch_y=0.5)
        self.feed(self.point, 0.5, 1.0, pinching=True, pinch_y=0.1)
        self.assertEqual(self.actions.sets, [])


class CustomGestureTests(MediaModeBase):
    def peace_hand(self, seed=0):
        lm = make_landmarks(fingers=PEACE)
        hand = make_hand_at(0.5, 0.5, pose=HandPose.UNKNOWN)
        hand.landmarks = lm
        return hand

    def setUp(self):
        super().setUp()
        self.g = self.lib.add(samples_of(PEACE), "peace")
        self.lib.set_action("peace", "mute")

    def test_runs_its_action_once_per_hold(self):
        notes, t = self.feed(self.peace_hand(), 2.0, 0.0)
        self.assertEqual(self.actions.ran, ["mute"])
        self.assertEqual(len(notes), 1)
        self.assertIn("peace", notes[0])

    def test_runs_again_after_the_pose_was_dropped(self):
        _, t = self.feed(self.peace_hand(), 1.0, 0.0)
        _, t = self.feed(self.point, 0.6, t)
        self.feed(self.peace_hand(), 1.0, t)
        self.assertEqual(self.actions.ran, ["mute", "mute"])

    def test_brief_flicker_does_not_trigger(self):
        self.feed(self.peace_hand(), 0.3, 0.0)
        self.assertEqual(self.actions.ran, [])

    def test_action_none_recognises_but_does_nothing(self):
        self.lib.set_action("peace", "none")
        self.feed(self.peace_hand(), 1.5, 0.0)
        self.assertEqual(self.actions.ran, [])
        self.assertEqual(self.mode.seen_now[0], "peace")

    def test_other_poses_and_pinching_do_not_trigger(self):
        self.feed(self.point, 1.5, 0.0)
        self.feed(self.peace_hand(), 1.5, 2.0, pinching=True)
        self.assertEqual(self.actions.ran, [])
        self.assertIsNone(self.mode.seen_now)

    def test_no_hand_is_fine(self):
        self.feed(None, 1.0, 0.0)
        self.assertIsNone(self.mode.seen_now)


class DrawTests(MediaModeBase):
    def test_draw_overlays_do_not_crash(self):
        self.mode.volume_display = (40, 99.0)
        self.mode._palm_since, self.mode._palm_armed = 0.0, True
        self.mode.seen_now = ("peace", 0.8)
        img = np.zeros((720, 1280, 3), np.uint8)
        self.mode.draw(img, 0.4)
        self.assertGreater(int(img.sum()), 0)


if __name__ == "__main__":
    unittest.main()
