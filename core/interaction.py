"""Camera-independent interaction logic: cursor smoothing, pinch detection and
button selection (hover-to-hold or pinch-to-click). Everything here works on
plain numbers, so it is unit-testable without a webcam."""

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP = 0, 4, 8, 9, 12


def hand_scale(landmarks: Sequence[Sequence[float]]) -> float:
    """Wrist-to-middle-knuckle distance (normalized). Used to make distances
    independent of how far the hand is from the camera."""
    return max(
        1e-3,
        math.hypot(
            landmarks[MIDDLE_MCP][0] - landmarks[WRIST][0],
            landmarks[MIDDLE_MCP][1] - landmarks[WRIST][1],
        ),
    )


class OneEuroFilter:
    """One Euro filter (Casiez et al.): heavy smoothing while the signal is
    nearly still (kills jitter), light smoothing while it moves fast (kills lag).

    min_cutoff: smoothing at rest, in Hz (lower = steadier)
    beta:       how quickly smoothing relaxes as speed grows (higher = less lag)
    """

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.02, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: Optional[float] = None
        self._dx = 0.0
        self._t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, t: float) -> float:
        if self._x is None or self._t is None:
            self._x, self._t = x, t
            return x
        dt = t - self._t
        if dt <= 0:  # same or earlier timestamp: keep the last output
            return self._x
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x

    def reset(self) -> None:
        self._x, self._t, self._dx = None, None, 0.0


class CursorSmoother:
    """Smooths a pixel position with a One Euro filter per axis."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.02):
        self._fx = OneEuroFilter(min_cutoff, beta)
        self._fy = OneEuroFilter(min_cutoff, beta)

    def update(self, x: float, y: float, now: Optional[float] = None) -> Tuple[int, int]:
        now = time.time() if now is None else now
        return int(round(self._fx.filter(x, now))), int(round(self._fy.filter(y, now)))

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()


class PinchDetector:
    """Thumb-index pinch with hysteresis and hand-size scaling.

    The pinch starts when the fingertip gap falls below `engage` x hand size
    and ends only once it rises above `release` x hand size, so a gap hovering
    near the threshold does not flicker the pinch on and off.
    """

    def __init__(
        self,
        engage: float = 0.25,
        release: float = 0.40,
        finger_tip: int = INDEX_TIP,
    ):
        self.engage = engage
        self.release = release
        self.finger_tip = finger_tip
        self.active = False
        self.last_ratio = 0.0

    def update(self, landmarks: Optional[Sequence[Sequence[float]]]) -> bool:
        if not landmarks or len(landmarks) < 21:
            self.active = False
            self.last_ratio = 0.0
            return False
        gap = math.hypot(
            landmarks[THUMB_TIP][0] - landmarks[self.finger_tip][0],
            landmarks[THUMB_TIP][1] - landmarks[self.finger_tip][1],
        ) / hand_scale(landmarks)
        self.last_ratio = gap
        if self.active:
            self.active = gap < self.release
        else:
            self.active = gap < self.engage
        return self.active

    def reset(self) -> None:
        self.active = False


@dataclass
class Button:
    id: str
    label: str
    rect: Tuple[int, int, int, int]  # x, y, w, h

    def contains(self, point: Tuple[int, int]) -> bool:
        x, y, w, h = self.rect
        return x <= point[0] <= x + w and y <= point[1] <= y + h


@dataclass
class SelectorResult:
    hovered: Optional[str] = None
    progress: float = 0.0  # 0..1 hold progress on the hovered button
    activated: Optional[str] = None


class DwellSelector:
    """Selects a button by holding the cursor on it for `dwell` seconds, or by
    pinching (a new pinch, not one that was already held) while over it."""

    def __init__(self, dwell: float = 1.5, lockout: float = 0.7):
        self.dwell = dwell
        self.lockout = lockout
        self._hover_id: Optional[str] = None
        self._hover_since = 0.0
        self._prev_pinch = False
        self._lockout_until = 0.0

    def reset(self) -> None:
        self._hover_id = None
        self._prev_pinch = False

    def update(
        self,
        buttons: List[Button],
        cursor: Optional[Tuple[int, int]],
        pinching: bool,
        now: float,
    ) -> SelectorResult:
        clicked = pinching and not self._prev_pinch
        self._prev_pinch = pinching

        hovered = None
        if cursor is not None:
            hovered = next((b.id for b in buttons if b.contains(cursor)), None)

        if hovered != self._hover_id:
            self._hover_id = hovered
            self._hover_since = now
        if hovered is None:
            return SelectorResult()

        progress = min(1.0, (now - self._hover_since) / self.dwell)
        if now < self._lockout_until:
            return SelectorResult(hovered=hovered, progress=0.0)

        if clicked or progress >= 1.0:
            self._lockout_until = now + self.lockout
            self._hover_since = now
            return SelectorResult(hovered=hovered, progress=0.0, activated=hovered)
        return SelectorResult(hovered=hovered, progress=progress)


class PinchTracker:
    """Maintains PinchDetector instances per hand_id across frames, pruning disappeared hands."""

    def __init__(
        self,
        engage: float = 0.25,
        release: float = 0.40,
        finger_tip: int = INDEX_TIP,
    ) -> None:
        self.engage = engage
        self.release = release
        self.finger_tip = finger_tip
        self.detectors: Dict[int, PinchDetector] = {}

    def update(self, hands: list) -> Dict[int, bool]:
        """Update pinch detectors for active hands and return mapping of hand_id -> is_pinching."""
        active_ids = {h.hand_id for h in hands}
        for hid in list(self.detectors.keys()):
            if hid not in active_ids:
                del self.detectors[hid]

        results: Dict[int, bool] = {}
        for h in hands:
            if h.hand_id not in self.detectors:
                self.detectors[h.hand_id] = PinchDetector(
                    engage=self.engage,
                    release=self.release,
                    finger_tip=self.finger_tip,
                )
            results[h.hand_id] = self.detectors[h.hand_id].update(h.landmarks)
        return results

    def is_pinching(self, hand_id: int) -> bool:
        detector = self.detectors.get(hand_id)
        return detector.active if detector else False

