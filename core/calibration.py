"""Active-area mapping and the 4-corner calibration wizard.

Reaching the very edge of the camera image with a fingertip is awkward and
tracking is poor there. The *active area* is the part of the camera view you
actually move your hand in; it is stretched to fill the whole screen, so the
corners of the screen are reachable with a comfortable arm movement.
"""

import math
from typing import List, Optional, Sequence, Tuple

from core.settings import DEFAULT_AREA, MIN_AREA_SIZE


class ActiveArea:
    def __init__(self, area: Sequence[float] = DEFAULT_AREA):
        self.x0, self.y0, self.x1, self.y1 = area

    def apply(self, x: float, y: float) -> Tuple[float, float]:
        """Map a normalized camera position to a normalized screen position."""
        u = (x - self.x0) / (self.x1 - self.x0)
        v = (y - self.y0) / (self.y1 - self.y0)
        return min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


CORNERS = [
    ("top-left", (0.0, 0.0)),
    ("top-right", (1.0, 0.0)),
    ("bottom-right", (1.0, 1.0)),
    ("bottom-left", (0.0, 1.0)),
]


class Calibrator:
    """Asks for the four corners one by one. Hold the fingertip still at the
    furthest point you can comfortably reach toward each corner."""

    def __init__(self, hold: float = 1.2, still: float = 0.03, leave: float = 0.06):
        self.hold = hold      # seconds to hold still
        self.still = still    # max drift (normalized) while holding
        self.leave = leave    # distance to move away before the next corner counts
        self.points: List[Tuple[float, float]] = []
        self.message = ""
        self._anchor: Optional[Tuple[float, float]] = None
        self._since = 0.0
        self._must_leave_from: Optional[Tuple[float, float]] = None

    @property
    def index(self) -> int:
        return len(self.points)

    @property
    def done(self) -> bool:
        return len(self.points) >= len(CORNERS)

    @property
    def current(self) -> Optional[Tuple[str, Tuple[float, float]]]:
        return None if self.done else CORNERS[self.index]

    def progress(self, now: float) -> float:
        if self._anchor is None or self.done:
            return 0.0
        return min(1.0, (now - self._since) / self.hold)

    def update(self, point: Optional[Tuple[float, float]], now: float) -> bool:
        """Feed the raw (unmapped) fingertip position, or None if no hand.
        Returns True when a corner was just recorded."""
        if self.done:
            return False
        if point is None:
            self._anchor = None
            return False

        if self._must_leave_from is not None:
            if math.dist(point, self._must_leave_from) < self.leave:
                return False
            self._must_leave_from = None

        if self._anchor is None or math.dist(point, self._anchor) > self.still:
            self._anchor, self._since = point, now
            return False

        if now - self._since >= self.hold:
            self.points.append(self._anchor)
            self._must_leave_from = self._anchor
            self._anchor = None
            return True
        return False

    def result(self) -> Optional[ActiveArea]:
        """The calibrated area, or None if the corners are not usable (then
        `message` says why and `restart()` lets the user try again)."""
        if not self.done:
            return None
        tl, tr, br, bl = self.points
        x0, x1 = (tl[0] + bl[0]) / 2, (tr[0] + br[0]) / 2
        y0, y1 = (tl[1] + tr[1]) / 2, (bl[1] + br[1]) / 2
        if x1 - x0 < MIN_AREA_SIZE or y1 - y0 < MIN_AREA_SIZE:
            self.message = "Those corners are too close together. Reach further and try again."
            return None
        return ActiveArea((max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)))

    def restart(self) -> None:
        self.points.clear()
        self._anchor = None
        self._must_leave_from = None
