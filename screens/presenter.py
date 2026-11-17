"""Presenter screen: hands-free slide presentation control from a compact HUD window."""

from typing import TYPE_CHECKING, Optional

import cv2
import numpy as np

from foreground import PANIC_VK, foreground_window_title, key_is_down
from hand_overlay import draw_hand_skeleton
from input_backend import SafeInput, WindowsInput
from presenter import Presenter
from screens.base import PRESENTER, FrameContext, Screen
from ui_widgets import ACCENT, MUTED, PANEL, TEXT

if TYPE_CHECKING:
    from gesture_app import GestureApp


class PresenterScreen(Screen):
    mode = PRESENTER

    def __init__(self, app: "GestureApp", presenter: Optional[Presenter] = None) -> None:
        super().__init__(app)
        self._prev_armed: bool = False

        if presenter is not None:
            self.presenter = presenter
        else:
            backend = getattr(app, "input_backend", None)
            if backend is None:
                try:
                    backend = SafeInput(WindowsInput())
                except Exception:
                    backend = None
            allow_start = getattr(getattr(app, "settings", None), "presenter_allow_start_keys", False)
            self.presenter = (
                Presenter(
                    backend=backend,
                    target_title=foreground_window_title,
                    allow_start_keys=allow_start,
                )
                if backend is not None
                else None
            )

    def buttons(self) -> list:
        return []

    def on_enter(self) -> None:
        if self.presenter is None:
            self.app._toast_msg("Presenter mode is not available on this platform", self.app._last_now, 3.0)
            self.app._back_to_menu()
            return

        self.presenter.stop()
        self._prev_armed = False
        if hasattr(self.app, "hud") and self.app.hud is not None:
            self.app.hud.enter(size=(320, 180), corner="bottom-right", margin=16)

    def on_leave(self) -> None:
        if self.presenter is not None:
            self.presenter.stop()
        if hasattr(self.app, "hud") and self.app.hud is not None:
            self.app.hud.leave()

    def step(self, ctx: FrameContext) -> np.ndarray:
        # Check global panic key F12
        if key_is_down(PANIC_VK):
            self.app._cue("back")
            self.app._back_to_menu()
            return ctx.frame

        if self.presenter is None:
            self.app._back_to_menu()
            return ctx.frame

        self.presenter.update(ctx.hands, ctx.events, ctx.now)

        # Cue sound on arm/disarm transition
        if self.presenter.armed != self._prev_armed:
            self._prev_armed = self.presenter.armed
            if self.presenter.armed:
                self.app._cue("ok")
            else:
                self.app._cue("click")

        if self.presenter.wants_exit():
            self.app._cue("back")
            self.app._back_to_menu()
            return ctx.frame

        # Render compact HUD view
        frame = self._render_hud(ctx.frame, ctx.hands, ctx.now)
        self.app._ui = None  # Full-screen app cursor suppressed in HUD mode
        return frame

    def _render_hud(self, frame: np.ndarray, hands: list, now: float) -> np.ndarray:
        w, h = self.app.width, self.app.height
        base = cv2.convertScaleAbs(frame, alpha=0.35)

        # Draw hand skeletons
        if self.app.show_skeleton:
            for hnd in hands:
                draw_hand_skeleton(base, hnd.landmarks)

        armed = self.presenter.armed
        color = (0, 255, 0) if armed else (100, 100, 100)

        # Status badge container
        cv2.rectangle(base, (16, 16), (w - 16, 100), PANEL, -1)
        cv2.rectangle(base, (16, 16), (w - 16, 100), color, 2)
        cv2.circle(base, (36, 42), 10, color, -1)

        badge_txt = "ARMED" if armed else "DISARMED"
        cv2.putText(base, badge_txt, (56, 48), cv2.FONT_HERSHEY_DUPLEX, 0.75, TEXT, 2, cv2.LINE_AA)

        # Target window or status
        status_txt = self.presenter.status
        # Truncate if long
        if len(status_txt) > 30:
            status_txt = status_txt[:27] + "..."
        cv2.putText(base, status_txt, (36, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ACCENT if armed else MUTED, 1, cv2.LINE_AA)

        # Footer legend
        legend = "Swipe: Slide | Fist: B | Palm: W | F12: Exit"
        cv2.rectangle(base, (16, h - 50), (w - 16, h - 16), (25, 25, 25), -1)
        cv2.putText(
            base,
            legend,
            (24, h - 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            MUTED,
            1,
            cv2.LINE_AA,
        )

        return base
