"""Base classes and types for GestureApp screens."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

from gesture_engine import GestureEvent
from hand_tracker_enhanced import HandState
from interaction import Button

if TYPE_CHECKING:
    from gesture_app import GestureApp

# Mode constants
MENU = "menu"
CANVAS = "canvas"
CAMERA = "camera"
VOICE = "voice"
CALIBRATE = "calibrate"
MEDIA = "media"
GESTURES = "gestures"
AIR_MOUSE = "air_mouse"
PRESENTER = "presenter"
GAME = "game"


@dataclass
class FrameContext:
    """Per-tick contextual data supplied by GestureApp to the active screen."""
    frame: np.ndarray                         # Raw camera frame (mirrored)
    hands: List[HandState]                    # All tracked hands (0..2)
    hand: Optional[HandState]                 # The primary hand driving cursor
    cursor: Optional[Tuple[int, int]]         # Smoothed pixel coordinates (via ActiveArea)
    pinching: bool                            # Primary hand pinch state
    events: List[GestureEvent]                # GestureEngine events for this frame
    now: float                                # Current frame timestamp in seconds


class Screen:
    """Abstract base class for all GestureApp screens."""
    mode: str = "base"

    def __init__(self, app: "GestureApp") -> None:
        self.app = app

    def buttons(self) -> List[Button]:
        """Return the active buttons for hit testing and selectors."""
        return []

    def on_enter(self) -> None:
        """Called when this screen becomes active."""
        pass

    def on_leave(self) -> None:
        """Called when leaving this screen."""
        pass

    def step(self, ctx: FrameContext) -> np.ndarray:
        """Advance the screen logic for one tick and return the rendered frame."""
        raise NotImplementedError
