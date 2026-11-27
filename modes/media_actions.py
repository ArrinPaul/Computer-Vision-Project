"""The PC actions that Media mode and personal gestures may trigger.

This is a deliberate allow-list. Gestures are noisy, so nothing destructive
(closing programs, typing, locking, shutting down) is reachable from here.
The real system calls are created lazily and only on Windows with pycaw and
pyautogui installed; if they are missing every action reports "unavailable".
"""

import os
from collections import OrderedDict
from datetime import datetime
from typing import Optional

# action id -> label shown to the user
ACTIONS = OrderedDict([
    ("none", "Do nothing"),
    ("play_pause", "Play / pause"),
    ("next_track", "Next track"),
    ("prev_track", "Previous track"),
    ("volume_up", "Volume up"),
    ("volume_down", "Volume down"),
    ("mute", "Mute"),
    ("screenshot", "Screenshot"),
])

VOLUME_STEP = 5  # percent per volume_up / volume_down


def next_action(current: str) -> str:
    """The action after `current` in the list (wraps around)."""
    ids = list(ACTIONS)
    if current not in ids:
        return ids[0]
    return ids[(ids.index(current) + 1) % len(ids)]


class MediaActions:
    def __init__(self, album_dir: Optional[str] = None, controller=None):
        self.album_dir = album_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "album")
        self._controller = controller
        self._tried = controller is not None
        self._error = ""

    # ---------------------------------------------------------------- plumbing

    def _ctl(self):
        if not self._tried:
            self._tried = True
            try:
                from core.system_controller import SystemController

                self._controller = SystemController()
            except Exception as e:  # not Windows, or pycaw/pyautogui missing
                self._error = str(e)
                self._controller = None
        return self._controller

    @property
    def available(self) -> bool:
        return self._ctl() is not None

    def run(self, action: str) -> str:
        """Run an allow-listed action; returns a short message for the screen."""
        if action not in ACTIONS or action == "none":
            return ""
        if not self.available:
            return "Media control is not available on this machine"
        try:
            return getattr(self, action)()
        except Exception as e:
            return f"Could not {ACTIONS[action].lower()}: {e}"

    # ---------------------------------------------------------------- actions

    def play_pause(self) -> str:
        self._ctl().hotkey("playpause")
        return "Play / pause"

    def next_track(self) -> str:
        self._ctl().hotkey("nexttrack")
        return "Next track"

    def prev_track(self) -> str:
        self._ctl().hotkey("prevtrack")
        return "Previous track"

    def mute(self) -> str:
        return self._ctl().mute()

    def volume_up(self) -> str:
        return self.nudge_volume(+VOLUME_STEP)

    def volume_down(self) -> str:
        return self.nudge_volume(-VOLUME_STEP)

    def screenshot(self) -> str:
        import pyautogui

        os.makedirs(self.album_dir, exist_ok=True)
        path = os.path.join(self.album_dir, f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png")
        pyautogui.screenshot().save(path)
        return f"Saved {os.path.basename(path)}"

    # ---------------------------------------------------------------- volume

    def volume(self) -> Optional[int]:
        """Current master volume 0-100, or None if it cannot be read."""
        ctl = self._ctl()
        vc = getattr(ctl, "volume_controller", None) if ctl else None
        if vc is None:
            return None
        try:
            return int(round(vc.GetMasterVolumeLevelScalar() * 100))
        except Exception:
            return None

    def set_volume(self, percent: float) -> Optional[int]:
        """Set master volume (clamped to 0-100); returns the value set."""
        ctl = self._ctl()
        vc = getattr(ctl, "volume_controller", None) if ctl else None
        if vc is None:
            return None
        percent = max(0, min(100, int(round(percent))))
        try:
            vc.SetMasterVolumeLevelScalar(percent / 100.0, None)
        except Exception:
            return None
        return percent

    def nudge_volume(self, delta: int) -> str:
        current = self.volume()
        if current is None:
            return "Volume control not available"
        return f"Volume {self.set_volume(current + delta)}%"
