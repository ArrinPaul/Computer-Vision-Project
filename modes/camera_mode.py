"""Camera (photo) mode on the generation-2 core.

- Hold a peace sign for `peace_hold` seconds -> countdown -> photo.
- Thumbs up toggles continuous capture (a photo every `interval` seconds while
  a hand is visible).
- Photos are saved from the clean camera frame (no overlays) into
  album/session_<timestamp>/, created on the first photo.

All timing uses real elapsed seconds (the old version counted frames, so its
"3 second" countdown was really about one second).
"""

import math
import os
from datetime import datetime
from typing import List, Optional

import cv2
import numpy as np

from core.hand_tracker_enhanced import HandPose, HandState

PREVIEW_SIZE = (320, 180)
PREVIEW_SECONDS = 4.0


class CameraMode:
    def __init__(
        self,
        album_dir: str,
        countdown: float = 3.0,
        auto_countdown: float = 1.5,
        peace_hold: float = 0.8,
        thumbs_hold: float = 0.3,
        interval: float = 3.0,
        min_gap: float = 1.0,
    ):
        self.album_dir = album_dir
        self.countdown = countdown
        self.auto_countdown = auto_countdown
        self.peace_hold = peace_hold
        self.thumbs_hold = thumbs_hold
        self.interval = interval
        self.min_gap = min_gap
        self.on_enter()

    # ------------------------------------------------------------ state

    def on_enter(self) -> None:
        """Reset transient state; a new photo session starts on the next photo."""
        self.session_dir: Optional[str] = None
        self.photos: List[str] = []
        self.continuous = False
        self.countdown_end: Optional[float] = None
        self.last_capture = -1e9
        self._peace_since: Optional[float] = None
        self._thumbs_since: Optional[float] = None
        self._thumbs_armed = True
        self._preview: Optional[np.ndarray] = None
        self._preview_until = 0.0
        self._flash_until = 0.0
        self.message = ""

    @property
    def counting_down(self) -> bool:
        return self.countdown_end is not None

    def start_countdown(self, now: float, seconds: Optional[float] = None) -> bool:
        if self.counting_down or now - self.last_capture < self.min_gap:
            return False
        self.countdown_end = now + (self.countdown if seconds is None else seconds)
        return True

    # ------------------------------------------------------------ logic

    def update(self, clean_frame: np.ndarray, hand: Optional[HandState], now: float) -> Optional[str]:
        """Advance gestures, the countdown and auto-capture. Returns a message
        when something worth telling the user happened (e.g. a saved photo)."""
        note = None
        pose = hand.pose if hand else None

        # peace sign held -> countdown
        if pose == HandPose.PEACE and not self.counting_down:
            if self._peace_since is None:
                self._peace_since = now
            elif now - self._peace_since >= self.peace_hold:
                self.start_countdown(now)
                self._peace_since = None
        elif pose != HandPose.PEACE:
            self._peace_since = None

        # thumbs up held (once per hold) -> toggle continuous mode
        if pose == HandPose.THUMBS_UP:
            if self._thumbs_since is None:
                self._thumbs_since = now
            elif self._thumbs_armed and now - self._thumbs_since >= self.thumbs_hold:
                self.continuous = not self.continuous
                self._thumbs_armed = False
                note = "Continuous capture ON" if self.continuous else "Continuous capture OFF"
        else:
            self._thumbs_since = None
            self._thumbs_armed = True

        # continuous mode: only while a hand is in view
        if (
            self.continuous
            and hand is not None
            and not self.counting_down
            and now - self.last_capture >= self.interval
        ):
            self.start_countdown(now, self.auto_countdown)

        # countdown finished -> save the current clean frame
        if self.countdown_end is not None and now >= self.countdown_end:
            self.countdown_end = None
            note = self._save_photo(clean_frame, now)
        return note

    def _ensure_session(self) -> str:
        if self.session_dir is None:
            name = datetime.now().strftime("session_%Y%m%d_%H%M%S")
            self.session_dir = os.path.join(self.album_dir, name)
            os.makedirs(self.session_dir, exist_ok=True)
        return self.session_dir

    def _save_photo(self, frame: np.ndarray, now: float) -> str:
        try:
            folder = self._ensure_session()
            path = os.path.join(
                folder,
                f"capture_{datetime.now():%Y%m%d_%H%M%S}_{len(self.photos) + 1:03d}.jpg",
            )
            if not cv2.imwrite(path, frame):
                return "Could not save the photo"
        except OSError as e:
            return f"Could not save the photo ({e})"

        self.photos.append(path)
        self.last_capture = now
        self._flash_until = now + 0.15
        self._preview = cv2.resize(frame, PREVIEW_SIZE)
        self._preview_until = now + PREVIEW_SECONDS
        self._write_session_info()
        return f"Saved {os.path.basename(path)}"

    def _write_session_info(self) -> None:
        try:
            with open(os.path.join(self.session_dir, "session_info.txt"), "w") as f:
                f.write(f"Session: {os.path.basename(self.session_dir)}\n")
                f.write(f"Photos taken: {len(self.photos)}\n\nPhotos:\n")
                for p in self.photos:
                    f.write(f"- {os.path.basename(p)}\n")
        except OSError:
            pass  # the photos themselves are saved; the info file is a nicety

    # ------------------------------------------------------------ drawing

    def draw(self, frame: np.ndarray, now: float) -> None:
        h, w = frame.shape[:2]

        if self.counting_down:
            remaining = max(0.0, self.countdown_end - now)
            n = str(max(1, math.ceil(remaining)))
            size = cv2.getTextSize(n, cv2.FONT_HERSHEY_DUPLEX, 6, 8)[0]
            pos = ((w - size[0]) // 2, (h + size[1]) // 2)
            cv2.putText(frame, n, (pos[0] + 4, pos[1] + 4), cv2.FONT_HERSHEY_DUPLEX, 6, (0, 0, 0), 12, cv2.LINE_AA)
            cv2.putText(frame, n, pos, cv2.FONT_HERSHEY_DUPLEX, 6, (255, 255, 255), 8, cv2.LINE_AA)
        elif self._peace_since is not None:
            frac = min(1.0, (now - self._peace_since) / self.peace_hold)
            cv2.rectangle(frame, (w // 2 - 150, h - 130), (w // 2 - 150 + int(300 * frac), h - 112), (0, 0, 255), -1)
            cv2.rectangle(frame, (w // 2 - 150, h - 130), (w // 2 + 150, h - 112), (200, 200, 200), 2)
            cv2.putText(frame, "Hold the peace sign...", (w // 2 - 120, h - 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        if now < self._flash_until:
            frame[:] = np.minimum(255, frame.astype(np.int16) + 110).astype(np.uint8)

        if self._preview is not None and now < self._preview_until:
            ph, pw = self._preview.shape[:2]
            x0, y0 = w - pw - 14, h - ph - 14
            frame[y0:y0 + ph, x0:x0 + pw] = self._preview
            cv2.rectangle(frame, (x0, y0), (x0 + pw, y0 + ph), (255, 255, 255), 2)

        status = f"Photos: {len(self.photos)}   Continuous: {'ON' if self.continuous else 'OFF'}"
        cv2.putText(frame, status, (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(frame, "Peace sign = photo   Thumbs up = continuous on/off",
                    (14, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
