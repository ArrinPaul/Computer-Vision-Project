"""Calibration screen: 4-corner active area calibration wizard."""

import math
from typing import TYPE_CHECKING, List, Optional, Tuple

import cv2
import numpy as np

from core.calibration import CORNERS, Calibrator
from core.interaction import INDEX_TIP, Button
from screens.base import CALIBRATE, MENU, FrameContext, Screen
from core.ui_widgets import ACCENT, MUTED, SUCCESS, TEXT, draw_button, draw_panel, draw_text, draw_toast

if TYPE_CHECKING:
    from core.gesture_app import GestureApp


class CalibrateScreen(Screen):
    mode = CALIBRATE

    def __init__(self, app: "GestureApp") -> None:
        super().__init__(app)
        self.cancel_buttons = [
            Button("cancel", "Cancel", (app.width // 2 - 70, app.height - 90, 140, 52))
        ]

    def buttons(self) -> List[Button]:
        return self.cancel_buttons

    def on_enter(self) -> None:
        self.app.calibrator = Calibrator()

    def step(self, ctx: FrameContext) -> np.ndarray:
        base = cv2.convertScaleAbs(ctx.frame, alpha=0.5)
        cal = self.app.calibrator
        raw = tuple(ctx.hand.landmarks[INDEX_TIP][:2]) if ctx.hand else None
        if cal.update(raw, ctx.now):
            self.app._cue("select")

        result = self.app.selector.update(self.cancel_buttons, ctx.cursor, ctx.pinching, ctx.now)
        if result.activated == "cancel":
            self.app._toast_msg("Calibration cancelled", ctx.now)
            self.app._back_to_menu()
        elif cal.done:
            area = cal.result()
            if area is not None:
                self.app.area = area
                self.app.settings.set("active_area", list(area.as_tuple()))
                self.app._toast_msg("Calibration saved", ctx.now, 2.5)
                self.app._cue("ok")
                self.app.open_mode(MENU)
            else:
                self.app._toast_msg(cal.message, ctx.now, 4.0)
                self.app._cue("back")
                cal.restart()

        if self.app.mode == CALIBRATE:
            self._draw_calibration(base, raw, ctx.now)
            for b in self.cancel_buttons:
                draw_button(base, b, result)
            self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, False)
        draw_toast(base, self.app._toast, ctx.now, self.app.width)
        return base

    def _draw_calibration(self, frame: np.ndarray, raw: Optional[Tuple[float, float]], now: float) -> None:
        cal = self.app.calibrator
        pad = 44
        w, h = self.app.width, self.app.height
        for i, (name, (fx, fy)) in enumerate(CORNERS):
            pos = (pad + int(fx * (w - 2 * pad)), pad + int(fy * (h - 2 * pad)))
            if i < cal.index:
                cv2.circle(frame, pos, 22, SUCCESS, -1, cv2.LINE_AA)
            elif i == cal.index:
                pulse = 26 + int(4 * math.sin(now * 6))
                cv2.circle(frame, pos, pulse, ACCENT, 3, cv2.LINE_AA)
                if cal.progress(now) > 0:
                    cv2.ellipse(
                        frame,
                        pos,
                        (34, 34),
                        -90,
                        0,
                        int(360 * cal.progress(now)),
                        ACCENT,
                        5,
                        cv2.LINE_AA,
                    )
            else:
                cv2.circle(frame, pos, 22, (110, 110, 110), 2, cv2.LINE_AA)
        if cal.current:
            name = cal.current[0]
            lines = [
                (f"Calibration {cal.index + 1}/4: reach toward the {name} corner", 0.8, TEXT, 2),
                ("Hold your fingertip still at the furthest point you can comfortably reach", 0.6, MUTED, 1),
            ]
            panel_w, panel_h = 760, 92
            draw_panel(frame, ((w - panel_w) // 2, h // 2 - 56, panel_w, panel_h), radius=16, alpha=0.82)
            for k, (text, scale, color, thick) in enumerate(lines):
                draw_text(frame, text, (w // 2, h // 2 - 16 + 40 * k), scale, color, thick,
                          shadow=False, align="center")
        if raw is not None:  # where the camera actually sees the fingertip
            cv2.circle(
                frame,
                (int(raw[0] * w), int(raw[1] * h)),
                7,
                (0, 0, 255),
                -1,
                cv2.LINE_AA,
            )
