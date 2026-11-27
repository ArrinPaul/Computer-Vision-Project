import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from modes.camera_mode import CameraMode
from hand_fixtures import make_hand_at
from core.hand_tracker_enhanced import HandPose


class CameraModeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cam = CameraMode(self.tmp.name)
        self.frame = np.full((120, 160, 3), 77, dtype=np.uint8)
        self.peace = make_hand_at(0.5, 0.5, pose=HandPose.PEACE)
        self.thumbs = make_hand_at(0.5, 0.5, pose=HandPose.THUMBS_UP)
        self.point = make_hand_at(0.5, 0.5)

    def run_for(self, hand, start, seconds, dt=0.05):
        notes = []
        t = start
        while t < start + seconds:
            n = self.cam.update(self.frame, hand, t)
            if n:
                notes.append(n)
            t += dt
        return notes, t

    def test_short_peace_sign_does_nothing(self):
        self.run_for(self.peace, 0.0, 0.5)
        self.assertFalse(self.cam.counting_down)

    def test_held_peace_sign_counts_down_then_saves(self):
        _, t = self.run_for(self.peace, 0.0, 1.0)
        self.assertTrue(self.cam.counting_down)
        self.assertEqual(len(self.cam.photos), 0)
        notes, _ = self.run_for(None, t, 3.2)
        self.assertEqual(len(self.cam.photos), 1)
        self.assertTrue(any(n.startswith("Saved") for n in notes))
        self.assertTrue(os.path.exists(self.cam.photos[0]))
        self.assertIn("session_info.txt", os.listdir(self.cam.session_dir))

    def test_holding_peace_through_a_photo_does_not_spam_photos(self):
        self.run_for(self.peace, 0.0, 6.0)
        # 0.8s hold + 3s countdown = first photo at ~3.8s; the next needs a new
        # 0.8s hold plus a 3s countdown, so it cannot finish before 6.0s
        self.assertEqual(len(self.cam.photos), 1)

    def test_thumbs_up_toggles_once_per_hold(self):
        notes, t = self.run_for(self.thumbs, 0.0, 2.0)
        self.assertTrue(self.cam.continuous)
        self.assertEqual(sum("ON" in n for n in notes), 1)
        _, t = self.run_for(self.point, t, 0.3)  # let go
        notes, _ = self.run_for(self.thumbs, t, 1.0)
        self.assertFalse(self.cam.continuous)
        self.assertEqual(sum("OFF" in n for n in notes), 1)

    def test_continuous_mode_needs_a_hand_in_view(self):
        self.cam.continuous = True
        self.run_for(None, 0.0, 8.0)
        self.assertEqual(len(self.cam.photos), 0)
        self.run_for(self.point, 8.0, 6.0)
        self.assertGreaterEqual(len(self.cam.photos), 1)

    def test_no_session_folder_until_first_photo(self):
        self.run_for(self.point, 0.0, 2.0)
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_save_failure_is_reported_not_raised(self):
        blocker = os.path.join(self.tmp.name, "file")
        open(blocker, "w").close()
        cam = CameraMode(blocker)  # the album "directory" is actually a file
        cam.start_countdown(0.0, 0.1)
        msg = cam.update(self.frame, None, 1.0)
        self.assertIn("Could not save", msg)
        self.assertEqual(cam.photos, [])

    def test_on_enter_resets_the_session(self):
        cam = self.cam
        cam.start_countdown(0.0, 0.1)
        cam.update(self.frame, None, 1.0)
        self.assertEqual(len(cam.photos), 1)
        cam.on_enter()
        self.assertEqual(cam.photos, [])
        self.assertIsNone(cam.session_dir)


if __name__ == "__main__":
    unittest.main()
