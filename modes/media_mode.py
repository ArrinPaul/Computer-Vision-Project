"""Media mode: control music and volume with your hand.

- Swipe right / left            -> next / previous track
- Hold an open palm             -> play / pause (once per hold)
- Pinch and move up / down      -> volume (relative to where the pinch started)
- A personal gesture you taught -> whatever action you gave it (once per hold)

Every action goes through media_actions.MediaActions, a small allow-list.
"""

from typing import Optional, Tuple

import cv2

from core.gesture_trainer import GestureLibrary, extract_features
from core.hand_tracker_enhanced import HandPose
from modes.media_actions import ACTIONS, MediaActions


class MediaMode:
    def __init__(
        self,
        actions: MediaActions,
        library: GestureLibrary,
        swipe_cooldown: float = 0.8,
        palm_hold: float = 0.8,
        custom_hold: float = 0.5,
        rearm_after: float = 0.3,
        volume_gain: float = 120.0,
    ):
        self.actions = actions
        self.library = library
        self.swipe_cooldown = swipe_cooldown
        self.palm_hold = palm_hold
        self.custom_hold = custom_hold
        self.rearm_after = rearm_after
        self.volume_gain = volume_gain  # percent of volume per full screen height of movement
        self.on_enter()

    def on_enter(self) -> None:
        self._last_swipe = -1e9
        self._palm_since: Optional[float] = None
        self._palm_armed = True
        self._vol_anchor: Optional[Tuple[float, int]] = None   # (pinch y, volume at pinch start)
        self._vol_last: Tuple[int, float] = (0, -1e9)
        self.volume_display: Optional[Tuple[int, float]] = None  # (volume %, show until)
        self._cand: Optional[str] = None
        self._cand_since = 0.0
        self._custom_armed = True
        self._unseen_since: Optional[float] = None
        self.seen_now: Optional[Tuple[str, float]] = None       # (gesture name, confidence)

    # ------------------------------------------------------------ logic

    def _do(self, action: str) -> Optional[str]:
        return self.actions.run(action) or None

    def palm_progress(self, now: float) -> float:
        if self._palm_since is None or not self._palm_armed:
            return 0.0
        return min(1.0, (now - self._palm_since) / self.palm_hold)

    def update(self, hand, events, pinching: bool, over_button: bool,
               pinch_y: Optional[float], now: float) -> Optional[str]:
        """Advance one frame; returns a message when an action ran."""
        note = None
        pose = hand.pose if hand is not None else None

        # swipes (not while pinching: that hand movement is the volume control)
        if not pinching:
            for e in events:
                kind = e.gesture_type.value
                if kind in ("swipe_right", "swipe_left") and now - self._last_swipe >= self.swipe_cooldown:
                    self._last_swipe = now
                    note = self._do("next_track" if kind == "swipe_right" else "prev_track") or note

        # open palm held -> play / pause, once per hold
        if pose == HandPose.OPEN_PALM and not pinching:
            if self._palm_since is None:
                self._palm_since = now
            elif self._palm_armed and now - self._palm_since >= self.palm_hold:
                note = self._do("play_pause") or note
                self._palm_armed = False
        else:
            self._palm_since = None
            self._palm_armed = True

        # pinch + vertical movement -> volume
        if hand is not None and pinching and not over_button and pinch_y is not None:
            if self._vol_anchor is None:
                start = self.actions.volume()
                if start is not None:
                    self._vol_anchor = (pinch_y, start)
                    self._vol_last = (start, now)
            else:
                y0, v0 = self._vol_anchor
                target = max(0.0, min(100.0, v0 + (y0 - pinch_y) * self.volume_gain))
                last_v, last_t = self._vol_last
                if abs(target - last_v) >= 2 and now - last_t >= 0.08:
                    done = self.actions.set_volume(target)
                    if done is not None:
                        self._vol_last = (done, now)
                        self.volume_display = (done, now + 1.5)
        else:
            self._vol_anchor = None

        note = self._custom_gestures(hand, pinching, now) or note
        return note

    def _custom_gestures(self, hand, pinching: bool, now: float) -> Optional[str]:
        self.seen_now = None
        if hand is not None and not pinching and self.library.gestures:
            self.seen_now = self.library.classify(extract_features(hand.landmarks, hand.handedness))

        if self.seen_now is None:
            self._cand = None
            if self._unseen_since is None:
                self._unseen_since = now
            elif now - self._unseen_since >= self.rearm_after:
                self._custom_armed = True
            return None

        self._unseen_since = None
        name = self.seen_now[0]
        if name != self._cand:
            self._cand, self._cand_since = name, now
            return None
        if self._custom_armed and now - self._cand_since >= self.custom_hold:
            self._custom_armed = False
            gesture = self.library.get(name)
            if gesture is not None and gesture.action != "none":
                result = self._do(gesture.action)
                return f"{name}: {result or ACTIONS[gesture.action]}"
        return None

    # ------------------------------------------------------------ drawing

    def draw(self, frame, now: float) -> None:
        h, w = frame.shape[:2]
        if self.volume_display and now < self.volume_display[1]:
            vol = self.volume_display[0]
            x, top, bottom = w - 80, 150, 560
            cv2.rectangle(frame, (x, top), (x + 34, bottom), (50, 50, 50), -1)
            fill_top = bottom - int((bottom - top) * vol / 100)
            cv2.rectangle(frame, (x, fill_top), (x + 34, bottom), (0, 220, 120), -1)
            cv2.rectangle(frame, (x, top), (x + 34, bottom), (200, 200, 200), 2)
            cv2.putText(frame, f"{vol}%", (x - 4, top - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)

        progress = self.palm_progress(now)
        if progress > 0:
            bw, bx, by = 260, (w - 260) // 2, h - 140
            cv2.rectangle(frame, (bx, by), (bx + bw, by + 16), (50, 50, 50), -1)
            cv2.rectangle(frame, (bx, by), (bx + int(bw * progress), by + 16), (0, 220, 255), -1)
            cv2.rectangle(frame, (bx, by), (bx + bw, by + 16), (200, 200, 200), 1)
            cv2.putText(frame, "Hold your palm: play / pause", (bx - 10, by - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        if self.seen_now:
            text = f"Seen: {self.seen_now[0]} ({self.seen_now[1]:.0%})"
            cv2.putText(frame, text, (w // 2 - 120, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2, cv2.LINE_AA)
