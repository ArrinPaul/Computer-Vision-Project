"""Desktop air mouse screen: controls the real OS cursor from a compact HUD window."""

from typing import TYPE_CHECKING, List

import cv2
import numpy as np

from air_mouse import AirMouse
from foreground import PANIC_VK, key_is_down
from hand_overlay import draw_hand_skeleton
from input_backend import SafeInput, WindowsInput
from screens.base import AIR_MOUSE, FrameContext, Screen
from ui_widgets import ACCENT, MUTED, PANEL, TEXT

if TYPE_CHECKING:
    from gesture_app import GestureApp


class AirMouseScreen(Screen):
    mode = AIR_MOUSE

    def __init__(self, app: "GestureApp", mouse: Optional[AirMouse] = None) -> None:
        super().__init__(app)
        self._prev_state: str = "disengaged"

        if mouse is not None:
            self.air_mouse = mouse
        else:
            backend = getattr(app, "input_backend", None)
            if backend is None:
                try:
                    backend = SafeInput(WindowsInput())
                except Exception:
                    backend = None
            self.air_mouse = (
                AirMouse(
                    backend=backend,
                    area=app.area,
                    screen=(1920, 1080),
                )
                if backend is not None
                else None
            )

    def buttons(self) -> list:
        return []

    def on_enter(self) -> None:
        if self.air_mouse is None:
            self.app._toast_msg("Air mouse is not available on this platform", self.app._last_now, 3.0)
            self.app._back_to_menu()
            return

        self.air_mouse.stop()
        self._prev_state = "disengaged"
        if hasattr(self.app, "hud") and self.app.hud is not None:
            self.app.hud.enter(size=(320, 180), corner="bottom-right", margin=16)

    def on_leave(self) -> None:
        if self.air_mouse is not None:
            self.air_mouse.stop()
        if hasattr(self.app, "hud") and self.app.hud is not None:
            self.app.hud.leave()

    def step(self, ctx: FrameContext) -> np.ndarray:
        # Check global panic key F12
        if key_is_down(PANIC_VK):
            self.app._cue("back")
            self.app._back_to_menu()
            return ctx.frame

        if self.air_mouse is None:
            self.app._back_to_menu()
            return ctx.frame

        self.air_mouse.update(ctx.hands, ctx.now)

        # Sound cue on engage/disengage state transition
        if self.air_mouse.state != self._prev_state:
            self._prev_state = self.air_mouse.state
            if self.air_mouse.state == "engaged":
                self.app._cue("ok")
            else:
                self.app._cue("click")

        if self.air_mouse.wants_exit():
            self.app._cue("back")
            self.app._back_to_menu()
            return ctx.frame

        # Render compact HUD view
        frame = self._render_hud(ctx.frame, ctx.hands, ctx.now)
        self.app._ui = None  # Full-screen app cursor is suppressed in HUD mode
        return frame

    def _render_hud(self, frame: np.ndarray, hands: list, now: float) -> np.ndarray:
        w, h = self.app.width, self.app.height
        base = cv2.convertScaleAbs(frame, alpha=0.35)

        # Draw hand skeletons
        if self.app.show_skeleton:
            for hnd in hands:
                draw_hand_skeleton(base, hnd.landmarks)

        # Header / Status badge
        engaged = self.air_mouse.state == "engaged"
        status_text = self.air_mouse.status.upper() if engaged else self.air_mouse.status
        color = (0, 255, 0) if engaged else (0, 200, 255)

        # Status banner
        cv2.rectangle(base, (16, 16), (w - 16, 80), PANEL, -1)
        cv2.rectangle(base, (16, 16), (w - 16, 80), color, 2)
        cv2.circle(base, (48, 48), 14, color, -1)
        cv2.putText(
            base,
            status_text,
            (76, 56),
            cv2.FONT_HERSHEY_DUPLEX,
            1.0 if engaged else 0.85,
            TEXT,
            2,
            cv2.LINE_AA,
        )

        # Footer legend
        legend = "Palm: start | Fist: stop | F12: exit"
        cv2.rectangle(base, (16, h - 56), (w - 16, h - 16), (25, 25, 25), -1)
        cv2.putText(
            base,
            legend,
            (28, h - 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            MUTED,
            1,
            cv2.LINE_AA,
        )

        return base
