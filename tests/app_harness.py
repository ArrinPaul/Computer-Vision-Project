"""Shared scaffolding for end-to-end app tests: scripted synthetic hands drive
GestureApp with no webcam, no audio device and no files outside a temp folder."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from core.gesture_app import CANVAS, MENU, GestureApp
from core.gesture_trainer import GestureLibrary
from modes.media_actions import ACTIONS
from hand_fixtures import make_hand_at
from core.settings import Settings

W, H = 1280, 720


class FakeLegacyMode:
    def __init__(self, exit_after=None):
        self.calls, self.cleaned, self.exit_after = 0, False, exit_after

    def run(self, img, lm_list, size=None):
        self.calls += 1
        return img, self.exit_after is not None and self.calls >= self.exit_after

    def cleanup(self):
        self.cleaned = True


class FakeAnalyzer:
    available = True

    def __init__(self):
        self.calls = 0

    def quick_identify(self, image):
        self.calls += 1
        return "a house"


class FakeSound:
    def __init__(self):
        self.enabled = True
        self.played = []

    def play(self, name):
        if self.enabled:
            self.played.append(name)
        return self.enabled

    def close(self):
        pass


class FakeMediaActions:
    """Stands in for MediaActions: records what ran, never presses a real key."""
    available = True

    def __init__(self, volume=50):
        self.ran, self._volume, self.sets = [], volume, []

    def run(self, action):
        if action in ACTIONS and action != "none":
            self.ran.append(action)
            return ACTIONS[action]
        return ""

    def volume(self):
        return self._volume

    def set_volume(self, percent):
        percent = max(0, min(100, int(round(percent))))
        self._volume = percent
        self.sets.append(percent)
        return percent


class AppTestCase(unittest.TestCase):
    tutorial_done = True
    active_area = [0.0, 0.0, 1.0, 1.0]  # identity mapping: pixel = normalized * size

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings_path = os.path.join(self.tmp.name, "settings.json")
        self.settings = Settings(self.settings_path, tutorial_done=self.tutorial_done,
                                 active_area=self.active_area)
        self.voice = FakeLegacyMode(exit_after=3)
        self.analyzer = FakeAnalyzer()
        self.sound = FakeSound()
        self.media_actions = FakeMediaActions()
        self.library = GestureLibrary(path=None)
        self.app = GestureApp(
            W, H, save_dir=os.path.join(self.tmp.name, "album"),
            voice_factory=lambda: self.voice,
            analyzer=self.analyzer,
            settings=self.settings,
            sound=self.sound,
            actions=self.media_actions,
            library=self.library,
        )
        self.addCleanup(self.app.cleanup)
        self.frame = np.zeros((H, W, 3), dtype=np.uint8)
        self.t = 100.0

    def step(self, hand=None, dt=0.033):
        hands = hand if isinstance(hand, list) else ([hand] if hand else [])
        self.t += dt
        return self.app.step(self.frame.copy(), hands, self.t)

    def idle(self, seconds=1.0):
        for _ in range(int(seconds / 0.033)):
            self.step()

    def center(self, button_id):
        app = self.app
        buttons = (app.menu_buttons + app.footer_buttons + app.camera_buttons + app.canvas_buttons
                   + app.media_buttons + app.gesture_buttons + app._gesture_rows()
                   + app.cancel_buttons + app.settings_buttons + [app.help_close])
        x, y, w, h = next(b.rect for b in buttons if b.id == button_id)
        return (x + w / 2) / W, (y + h / 2) / H

    def hold(self, button_id, seconds=2.0, pinch=False):
        cx, cy = self.center(button_id)
        for _ in range(int(seconds / 0.033)):
            self.step(make_hand_at(cx, cy, pinch=pinch))

    def enter_canvas(self):
        self.hold(CANVAS)
        self.assertEqual(self.app.mode, CANVAS)
        self.idle(1.0)

    def stroke(self, pts, pinch=True):
        for x, y in pts:
            self.step(make_hand_at(x, y, pinch=pinch))

    def line(self, x0, n=10, y=0.5):
        return [(x0 + 0.02 * i, y) for i in range(n)]

    def ink(self):
        return int(self.app.canvas.canvas.merge_layers().any(axis=2).sum())
