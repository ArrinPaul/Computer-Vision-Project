import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.gesture_trainer import GestureLibrary, Recorder, extract_features, pose_distance
from hand_fixtures import make_hand_at, make_landmarks
from core.interaction import hand_scale
from modes.media_actions import ACTIONS, MediaActions, next_action

PEACE = (0, 1, 1, 0, 0)
FIST = (0, 0, 0, 0, 0)
OPEN = (1, 1, 1, 1, 1)
POINT = (0, 1, 0, 0, 0)


def shaky(lm, amp, seed):
    """Deterministic hand wobble of `amp` x hand size."""
    s = hand_scale(lm)
    return [[p[0] + amp * s * math.sin(seed * 7 + i * 3.1),
             p[1] + amp * s * math.cos(seed * 5 + i * 2.3), p[2]] for i, p in enumerate(lm)]


def samples_of(fingers, n=20, amp=0.04, handedness="Right"):
    base = make_landmarks(fingers=fingers)
    return [extract_features(shaky(base, amp, s), handedness) for s in range(n)]


class FeatureTests(unittest.TestCase):
    def test_ignores_position_and_size(self):
        base = make_landmarks(fingers=PEACE)
        moved = [[0.1 + p[0] * 0.5, 0.2 + p[1] * 0.5, p[2]] for p in base]
        self.assertAlmostEqual(pose_distance(extract_features(base), extract_features(moved)), 0.0, places=6)

    def test_left_hand_is_mirrored_into_the_same_space(self):
        base = make_landmarks(fingers=PEACE)
        mirrored = [[1 - p[0], p[1], p[2]] for p in base]
        d = pose_distance(extract_features(base, "Right"), extract_features(mirrored, "Left"))
        self.assertAlmostEqual(d, 0.0, places=6)

    def test_incomplete_hand_gives_none(self):
        self.assertIsNone(extract_features(None))
        self.assertIsNone(extract_features([[0, 0, 0]] * 5))

    def test_different_poses_are_far_apart_and_shake_is_small(self):
        a, b = extract_features(make_landmarks(fingers=OPEN)), extract_features(make_landmarks(fingers=FIST))
        self.assertGreater(pose_distance(a, b), 0.3)
        wobble = pose_distance(extract_features(make_landmarks(fingers=PEACE)),
                               extract_features(shaky(make_landmarks(fingers=PEACE), 0.04, 3)))
        self.assertLess(wobble, 0.1)


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "g.json")
        self.lib = GestureLibrary(self.path)
        self.lib.add(samples_of(PEACE), "peace")
        self.lib.add(samples_of(FIST), "fist")

    def test_recognises_a_recorded_pose_with_new_wobble_and_position(self):
        probe = extract_features(shaky(make_landmarks(fingers=PEACE, cx=0.3, cy=0.4), 0.05, 99))
        name, conf = self.lib.classify(probe)
        self.assertEqual(name, "peace")
        self.assertGreater(conf, 0.3)

    def test_picks_between_two_gestures(self):
        probe = extract_features(shaky(make_landmarks(fingers=FIST), 0.04, 50))
        self.assertEqual(self.lib.classify(probe)[0], "fist")

    def test_rejects_a_pose_that_was_never_recorded(self):
        for fingers in (OPEN, POINT):
            probe = extract_features(make_landmarks(fingers=fingers))
            self.assertIsNone(self.lib.classify(probe), f"{fingers} wrongly matched")

    def test_works_with_the_other_hand(self):
        base = make_landmarks(fingers=PEACE)
        left = [[1 - p[0], p[1], p[2]] for p in shaky(base, 0.03, 7)]
        self.assertEqual(self.lib.classify(extract_features(left, "Left"))[0], "peace")

    def test_empty_library_and_missing_features(self):
        empty = GestureLibrary(path=None)
        self.assertIsNone(empty.classify(extract_features(make_landmarks(fingers=PEACE))))
        self.assertIsNone(self.lib.classify(None))

    def test_round_trip_and_actions_persist(self):
        self.lib.set_action("peace", "play_pause")
        again = GestureLibrary.load(self.path)
        self.assertEqual(again.names(), ["peace", "fist"])
        self.assertEqual(again.get("peace").action, "play_pause")
        probe = extract_features(shaky(make_landmarks(fingers=PEACE), 0.05, 12))
        self.assertEqual(again.classify(probe)[0], "peace")

    def test_set_action_only_accepts_the_allow_list(self):
        self.assertFalse(self.lib.set_action("peace", "lock_pc"))
        self.assertFalse(self.lib.set_action("peace", "close_app"))
        self.assertFalse(self.lib.set_action("nope", "mute"))
        self.assertEqual(self.lib.get("peace").action, "none")

    def test_delete(self):
        self.assertTrue(self.lib.delete("peace"))
        self.assertFalse(self.lib.delete("peace"))
        self.assertIsNone(self.lib.classify(extract_features(make_landmarks(fingers=PEACE))))
        self.assertEqual(GestureLibrary.load(self.path).names(), ["fist"])

    def test_names_do_not_collide_after_delete(self):
        lib = GestureLibrary(path=None)
        lib.add(samples_of(PEACE))
        lib.add(samples_of(FIST))
        lib.delete("Gesture 1")
        third = lib.add(samples_of(OPEN))
        self.assertEqual(sorted(lib.names()), ["Gesture 2", third.name])
        self.assertNotEqual(third.name, "Gesture 2")

    def test_corrupt_or_hostile_files_are_ignored(self):
        with open(self.path, "w") as f:
            f.write("{nope")
        self.assertEqual(GestureLibrary.load(self.path).names(), [])
        with open(self.path, "w") as f:
            json.dump({"a": {"action": "lock_pc", "samples": [[0.0] * 42] * 5},
                       "bad_len": {"samples": [[0.0] * 3]},
                       "nan": {"samples": [[float("nan")] * 42]},
                       "notdict": 5}, f)
        lib = GestureLibrary.load(self.path)
        self.assertEqual(lib.names(), ["a"])
        self.assertEqual(lib.get("a").action, "none", "an unknown action must fall back to none")

    def test_warns_about_look_alike_poses(self):
        name, dist = self.lib.closest_other(samples_of(PEACE, amp=0.03))
        self.assertEqual(name, "peace")
        self.assertLess(dist, 0.1)
        name, dist = self.lib.closest_other(samples_of(OPEN))
        self.assertGreater(dist, 0.25)


class RecorderTests(unittest.TestCase):
    def run_rec(self, rec, hand_fn, start=0.0, seconds=6.0, dt=0.033):
        t = start
        while t < start + seconds and rec.state in (rec.COUNTDOWN, rec.RECORDING):
            rec.update(hand_fn(t), t)
            t += dt
        return t

    def test_countdown_then_samples_then_done(self):
        rec = Recorder()
        hand = make_hand_at(0.5, 0.5)
        rec.start(0.0)
        self.assertEqual(rec.state, rec.COUNTDOWN)
        rec.update(hand, 1.0)
        self.assertEqual(rec.samples, [], "no samples are taken during the countdown")
        self.run_rec(rec, lambda t: hand)
        self.assertEqual(rec.state, rec.DONE)
        self.assertGreaterEqual(len(rec.samples), 12)
        self.assertLessEqual(len(rec.samples), 25)

    def test_losing_the_hand_fails_with_a_message(self):
        rec = Recorder()
        rec.start(0.0)
        self.run_rec(rec, lambda t: make_hand_at(0.5, 0.5) if (3.0 <= t < 3.4) else None)
        self.assertEqual(rec.state, rec.FAILED)
        self.assertIn("left the camera", rec.message)

    def test_cancel(self):
        rec = Recorder()
        rec.start(0.0)
        rec.cancel()
        self.assertFalse(rec.active)
        rec.update(make_hand_at(0.5, 0.5), 10.0)
        self.assertEqual(rec.samples, [])


class FakeController:
    def __init__(self):
        self.keys, self.muted = [], False
        self.volume_controller = FakeVolume()

    def hotkey(self, *keys):
        self.keys.append(keys)

    def mute(self):
        self.muted = not self.muted
        return "Muted" if self.muted else "Unmuted"


class FakeVolume:
    def __init__(self):
        self.level = 0.5

    def GetMasterVolumeLevelScalar(self):
        return self.level

    def SetMasterVolumeLevelScalar(self, v, ctx):
        self.level = v


class MediaActionsTests(unittest.TestCase):
    def setUp(self):
        self.ctl = FakeController()
        self.actions = MediaActions(controller=self.ctl)

    def test_media_keys(self):
        self.actions.run("play_pause")
        self.actions.run("next_track")
        self.actions.run("prev_track")
        self.assertEqual(self.ctl.keys, [("playpause",), ("nexttrack",), ("prevtrack",)])

    def test_only_allow_listed_actions_run(self):
        for bad in ("lock_pc", "shutdown", "close_application", "type_text", "", "none", "__class__"):
            self.assertEqual(self.actions.run(bad), "")
        self.assertEqual(self.ctl.keys, [])

    def test_volume_steps_clamp_and_read(self):
        self.assertEqual(self.actions.volume(), 50)
        self.actions.run("volume_up")
        self.assertEqual(self.actions.volume(), 55)
        self.assertEqual(self.actions.set_volume(250), 100)
        self.assertEqual(self.actions.set_volume(-5), 0)
        self.assertEqual(self.actions.nudge_volume(-5), "Volume 0%")

    def test_unavailable_machine_is_reported_not_raised(self):
        actions = MediaActions(controller=None)
        actions._tried = True  # simulate "SystemController could not be created"
        self.assertFalse(actions.available)
        self.assertIn("not available", actions.run("play_pause"))
        self.assertIsNone(actions.volume())
        self.assertIsNone(actions.set_volume(30))

    def test_next_action_cycles_through_the_whole_list(self):
        seen, a = [], "none"
        for _ in range(len(ACTIONS)):
            a = next_action(a)
            seen.append(a)
        self.assertEqual(seen[-1], "none")
        self.assertEqual(set(seen), set(ACTIONS))
        self.assertEqual(next_action("garbage"), "none")


if __name__ == "__main__":
    unittest.main()
