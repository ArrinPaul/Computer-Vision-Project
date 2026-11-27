import json
import os
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.calibration import ActiveArea, Calibrator
from core.settings import DEFAULT_AREA, Settings
from core.sounds import CUES, SoundPlayer, write_cue
from core.tutorial import DONE, MOVE, PINCH, SHOW, Tutorial


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "settings.json")

    def test_defaults_when_file_missing(self):
        s = Settings.load(self.path)
        self.assertFalse(s.tutorial_done)
        self.assertEqual(s.active_area, DEFAULT_AREA)
        self.assertEqual(s.dominant_hand, "any")
        self.assertTrue(s.sound)

    def test_round_trip(self):
        s = Settings.load(self.path)
        s.set("tutorial_done", True)
        s.set("dominant_hand", "left")
        s.set("active_area", [0.1, 0.2, 0.8, 0.9])
        s2 = Settings.load(self.path)
        self.assertTrue(s2.tutorial_done)
        self.assertEqual(s2.dominant_hand, "left")
        self.assertEqual(s2.active_area, (0.1, 0.2, 0.8, 0.9))

    def test_corrupt_file_falls_back_to_defaults(self):
        with open(self.path, "w") as f:
            f.write("{not json")
        self.assertEqual(Settings.load(self.path).dominant_hand, "any")

    def test_bad_values_are_rejected_field_by_field(self):
        with open(self.path, "w") as f:
            json.dump({"sound": "yes", "dominant_hand": "both", "active_area": [0.5, 0.5, 0.5, 0.5],
                       "tutorial_done": True}, f)
        s = Settings.load(self.path)
        self.assertTrue(s.sound)                       # kept default
        self.assertEqual(s.dominant_hand, "any")       # kept default
        self.assertEqual(s.active_area, DEFAULT_AREA)  # too small: kept default
        self.assertTrue(s.tutorial_done)               # the valid one is used

    def test_set_rejects_invalid_and_does_not_change(self):
        s = Settings(self.path)
        self.assertFalse(s.set("dominant_hand", "nope"))
        self.assertFalse(s.set("active_area", [0, 0, 0.05, 0.05]))
        self.assertEqual(s.dominant_hand, "any")

    def test_in_memory_settings_never_write(self):
        s = Settings(path=None)
        s.set("sound", False)
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_ai_drawings_consent_can_be_reset_to_none(self):
        """None is a valid value for ai_drawings_consent ('ask next time'), not
        a rejected one: set() must be able to write it back after it was True
        or False, the same as any other valid value."""
        s = Settings(self.path)
        self.assertTrue(s.set("ai_drawings_consent", True))
        self.assertIs(s.ai_drawings_consent, True)
        self.assertTrue(s.set("ai_drawings_consent", None))
        self.assertIsNone(s.ai_drawings_consent)
        s2 = Settings.load(self.path)
        self.assertIsNone(s2.ai_drawings_consent)


class ActiveAreaTests(unittest.TestCase):
    def test_maps_and_clamps(self):
        a = ActiveArea((0.2, 0.1, 0.8, 0.9))
        self.assertEqual(a.apply(0.2, 0.1), (0.0, 0.0))
        self.assertEqual(a.apply(0.8, 0.9), (1.0, 1.0))
        u, v = a.apply(0.5, 0.5)
        self.assertAlmostEqual(u, 0.5)
        self.assertAlmostEqual(v, 0.5)
        self.assertEqual(a.apply(0.0, 1.0), (0.0, 1.0))  # outside the area is clamped


class CalibratorTests(unittest.TestCase):
    def hold_at(self, cal, point, start, seconds=1.5, dt=0.05):
        t = start
        recorded = False
        while t < start + seconds:
            recorded = cal.update(point, t) or recorded
            t += dt
        return recorded, t

    def test_four_corners_give_the_area(self):
        cal = Calibrator()
        t = 0.0
        for p in [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]:
            recorded, t = self.hold_at(cal, p, t)
            self.assertTrue(recorded)
        self.assertTrue(cal.done)
        area = cal.result()
        self.assertEqual(area.as_tuple(), (0.2, 0.2, 0.8, 0.8))

    def test_moving_resets_the_hold(self):
        cal = Calibrator()
        t = 0.0
        for i in range(30):  # keeps moving more than `still` each step
            cal.update((0.2 + 0.05 * (i % 2), 0.2), t)
            t += 0.05
        self.assertEqual(cal.index, 0)

    def test_next_corner_needs_you_to_move_away_first(self):
        cal = Calibrator()
        _, t = self.hold_at(cal, (0.2, 0.2), 0.0)
        self.assertEqual(cal.index, 1)
        _, t = self.hold_at(cal, (0.2, 0.2), t)  # same spot: must not record again
        self.assertEqual(cal.index, 1)
        _, t = self.hold_at(cal, (0.8, 0.2), t)
        self.assertEqual(cal.index, 2)

    def test_losing_the_hand_resets_the_hold(self):
        cal = Calibrator()
        self.hold_at(cal, (0.2, 0.2), 0.0, seconds=1.0)
        cal.update(None, 1.0)
        self.hold_at(cal, (0.2, 0.2), 1.05, seconds=0.5)
        self.assertEqual(cal.index, 0)

    def test_corners_too_close_are_rejected_with_a_message(self):
        cal = Calibrator()
        t = 0.0
        for p in [(0.40, 0.40), (0.50, 0.40), (0.50, 0.50), (0.40, 0.50)]:
            _, t = self.hold_at(cal, p, t)
        self.assertTrue(cal.done)
        self.assertIsNone(cal.result())
        self.assertIn("too close", cal.message)
        cal.restart()
        self.assertEqual(cal.index, 0)


class TutorialTests(unittest.TestCase):
    BOX = (100, 100, 200, 200)

    def run_steps(self, tut, seconds, start, hand=True, cursor=(150, 150), pinch=False, dt=0.05):
        t = start
        while t < start + seconds:
            tut.update(hand, cursor, pinch, t, self.BOX)
            t += dt
        return t

    def test_full_walkthrough(self):
        tut = Tutorial()
        self.assertEqual(tut.step, SHOW)
        t = self.run_steps(tut, 0.8, 0.0)
        self.assertEqual(tut.step, MOVE)
        t = self.run_steps(tut, 1.2, t)
        self.assertEqual(tut.step, PINCH)
        t = self.run_steps(tut, 0.1, t, pinch=False)
        self.assertEqual(tut.step, PINCH)
        t = self.run_steps(tut, 0.1, t, pinch=True)
        self.assertEqual(tut.step, DONE)
        self.assertTrue(tut.finished)
        self.assertFalse(tut.blocks_menu)
        t = self.run_steps(tut, 3.5, t)
        self.assertFalse(tut.active)

    def test_menu_is_blocked_until_the_last_message(self):
        tut = Tutorial()
        self.assertTrue(tut.blocks_menu)
        tut.skip()
        self.assertFalse(tut.blocks_menu)
        self.assertTrue(tut.finished)

    def test_leaving_the_box_resets_the_hold(self):
        tut = Tutorial()
        t = self.run_steps(tut, 0.8, 0.0)
        t = self.run_steps(tut, 0.6, t)
        t = self.run_steps(tut, 0.2, t, cursor=(900, 900))
        t = self.run_steps(tut, 0.6, t)
        self.assertEqual(tut.step, MOVE)

    def test_a_pinch_held_from_before_does_not_skip_the_step(self):
        tut = Tutorial()
        t = self.run_steps(tut, 0.8, 0.0, pinch=True)   # pinching during SHOW
        t = self.run_steps(tut, 1.2, t, pinch=True)     # still pinching during MOVE
        self.assertEqual(tut.step, PINCH)               # must not auto-complete
        t = self.run_steps(tut, 0.1, t, pinch=True)
        self.assertEqual(tut.step, PINCH)


class FakeWinsound:
    SND_FILENAME, SND_ASYNC, SND_NODEFAULT = 1, 2, 4

    def __init__(self):
        self.calls = []

    def PlaySound(self, sound, flags):
        self.calls.append((sound, flags))


class SoundTests(unittest.TestCase):
    def test_every_cue_is_a_valid_wav_of_the_right_length(self):
        with tempfile.TemporaryDirectory() as d:
            for name, notes in CUES.items():
                path = os.path.join(d, name + ".wav")
                seconds = write_cue(path, notes)
                with wave.open(path) as w:
                    self.assertEqual(w.getnchannels(), 1)
                    self.assertAlmostEqual(w.getnframes() / w.getframerate(), seconds, places=3)
                self.assertAlmostEqual(seconds, sum(ms for _, ms in notes) / 1000, places=2)

    def test_plays_through_the_backend_without_blocking_flags(self):
        fake = FakeWinsound()
        p = SoundPlayer(enabled=True, backend=fake)
        self.addCleanup(p.close)
        self.assertTrue(p.play("select"))
        path, flags = fake.calls[0]
        self.assertTrue(os.path.exists(path))
        self.assertTrue(flags & fake.SND_ASYNC)

    def test_disabled_unknown_and_failing_backends_are_silent(self):
        fake = FakeWinsound()
        p = SoundPlayer(enabled=False, backend=fake)
        self.addCleanup(p.close)
        self.assertFalse(p.play("select"))
        p.enabled = True
        self.assertFalse(p.play("no_such_cue"))

        class Boom(FakeWinsound):
            def PlaySound(self, sound, flags):
                raise RuntimeError("no audio device")

        q = SoundPlayer(enabled=True, backend=Boom())
        self.addCleanup(q.close)
        self.assertFalse(q.play("select"))

    def test_close_removes_the_temp_files(self):
        p = SoundPlayer(enabled=True, backend=FakeWinsound())
        folder = os.path.dirname(next(iter(p.files.values())))
        p.close()
        self.assertFalse(os.path.exists(folder))


if __name__ == "__main__":
    unittest.main()
