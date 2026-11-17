"""Math and continuous two-hand gesture navigation for canvas zooming and panning."""

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class View:
    """Affine 2D transformation representing viewport zoom and pan on a canvas."""

    scale: float = 1.0
    ox: float = 0.0  # Screen x of canvas (0, 0)
    oy: float = 0.0  # Screen y of canvas (0, 0)

    def to_canvas(self, sx: float, sy: float) -> Tuple[float, float]:
        """Convert screen pixel coordinates to canvas space."""
        return (sx - self.ox) / self.scale, (sy - self.oy) / self.scale

    def to_screen(self, cx: float, cy: float) -> Tuple[float, float]:
        """Convert canvas pixel coordinates to screen space."""
        return cx * self.scale + self.ox, cy * self.scale + self.oy

    def zoomed_about(self, sx: float, sy: float, new_scale: float) -> "View":
        """Zoom about screen pivot (sx, sy), keeping the canvas point under the pivot fixed."""
        cx, cy = self.to_canvas(sx, sy)
        new_ox = sx - cx * new_scale
        new_oy = sy - cy * new_scale
        return View(scale=new_scale, ox=new_ox, oy=new_oy)

    def panned(self, dx: float, dy: float) -> "View":
        """Pan the viewport by (dx, dy) screen pixels."""
        return View(scale=self.scale, ox=self.ox + dx, oy=self.oy + dy)

    def clamped(
        self,
        width: int = 1280,
        height: int = 720,
        min_scale: float = 0.5,
        max_scale: float = 4.0,
        keep: float = 0.25,
    ) -> "View":
        """Clamp scale and pan so at least `keep` fraction of the canvas remains visible on screen."""
        s = max(min_scale, min(max_scale, self.scale))

        # Under scale s, canvas width on screen is W = width * s
        # Left edge ox must satisfy:
        # 1. Canvas right edge ox + W >= keep * width  =>  ox >= keep * width - W
        # 2. Canvas left edge ox <= width - keep * width
        min_ox = keep * width - width * s
        max_ox = width - keep * width
        clamped_ox = max(min_ox, min(max_ox, self.ox))

        min_oy = keep * height - height * s
        max_oy = height - keep * height
        clamped_oy = max(min_oy, min(max_oy, self.oy))

        return View(scale=s, ox=clamped_ox, oy=clamped_oy)

    def matrix(self) -> np.ndarray:
        """2x3 affine transformation matrix for cv2.warpAffine (canvas -> screen)."""
        return np.array(
            [[self.scale, 0.0, self.ox], [0.0, self.scale, self.oy]],
            dtype=np.float32,
        )

    @property
    def identity(self) -> bool:
        """True when view is exactly or practically unzoomed and unpanned."""
        return abs(self.scale - 1.0) < 1e-4 and abs(self.ox) < 1e-3 and abs(self.oy) < 1e-3


class TwoHandNavigator:
    """State machine tracking two-hand simultaneous pinch for smooth zoom and pan."""

    def __init__(
        self,
        hold: float = 0.2,
        deadband_px: float = 6.0,
        deadband_ratio: float = 0.03,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.hold = hold
        self.deadband_px = deadband_px
        self.deadband_ratio = deadband_ratio
        self.width = width
        self.height = height

        self.active: bool = False
        self._start_time: Optional[float] = None
        self._engaged: bool = False
        self._base_d: float = 0.0
        self._base_m: Tuple[float, float] = (0.0, 0.0)
        self._base_view: View = View()
        self._passed_deadband: bool = False

    def reset(self) -> None:
        self.active = False
        self._start_time = None
        self._engaged = False
        self._passed_deadband = False

    def update(
        self,
        points: Optional[Tuple[Tuple[float, float], Tuple[float, float]]],
        view: View,
        now: float,
    ) -> View:
        """Update navigation state.
        
        Args:
            points: (p1, p2) in screen pixels if BOTH hands are pinching, else None.
            view: current View.
            now: frame timestamp in seconds.
            
        Returns:
            Updated View (or current view unchanged).
        """
        if points is None:
            self.reset()
            return view

        p1, p2 = points
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        d = math.hypot(dx, dy)
        m = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)

        # 1. Start timer if not running
        if self._start_time is None:
            self._start_time = now
            self._base_d = max(1.0, d)
            self._base_m = m
            self._base_view = view
            self._engaged = False
            self._passed_deadband = False
            return view

        # 2. Check hold threshold
        if not self._engaged:
            if (now - self._start_time) >= (self.hold - 1e-5):
                self._engaged = True
                self.active = True
                self._base_d = max(1.0, d)
                self._base_m = m
                self._base_view = view
                self._passed_deadband = False
            else:
                return view

        # 3. Check deadband before first movement
        if not self._passed_deadband:
            dist_change = abs(d - self._base_d)
            pan_dist = math.hypot(m[0] - self._base_m[0], m[1] - self._base_m[1])
            if dist_change < self.deadband_ratio * self._base_d and pan_dist < self.deadband_px:
                return view
            self._passed_deadband = True

        # 4. Compute target scale and anchor point
        scale_ratio = d / self._base_d
        target_scale = self._base_view.scale * scale_ratio

        # Canvas point that was under base_m at engagement start:
        cx0, cy0 = self._base_view.to_canvas(self._base_m[0], self._base_m[1])

        # Under target_scale, place (cx0, cy0) at current midpoint m:
        new_ox = m[0] - cx0 * target_scale
        new_oy = m[1] - cy0 * target_scale

        candidate = View(scale=target_scale, ox=new_ox, oy=new_oy)
        return candidate.clamped(self.width, self.height)
