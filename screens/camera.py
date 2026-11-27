"""Camera screen: hands-free photography and session countdowns."""

import math
from typing import TYPE_CHECKING, List

import numpy as np

from core.interaction import Button
from screens.base import CAMERA, FrameContext, Screen
from core.ui_widgets import draw_button, draw_toast

if TYPE_CHECKING:
    from core.gesture_app import GestureApp


class CameraScreen(Screen):
    mode = CAMERA

    def __init__(self, app: "GestureApp") -> None:
        super().__init__(app)
        self.camera_buttons = [
            Button("back", "Back", (12, 12, 110, 56)),
            Button("capture", "Capture", (132, 12, 140, 56)),
        ]

    def buttons(self) -> List[Button]:
        return self.camera_buttons

    def on_enter(self) -> None:
        self.app.camera.on_enter()

    def step(self, ctx: FrameContext) -> np.ndarray:
        clean = ctx.frame.copy()  # photos are saved from this, without any overlay
        result = self.app.selector.update(self.camera_buttons, ctx.cursor, ctx.pinching, ctx.now)
        note = self.app.camera.update(clean, ctx.hand, ctx.now)
        if note:
            self.app._toast_msg(note, ctx.now, 2.5)
            self.app._cue("shutter" if note.startswith("Saved") else "click")
        if self.app.camera.counting_down:  # one tick per countdown second
            tick = math.ceil(self.app.camera.countdown_end - ctx.now)
            if tick != self.app._last_tick:
                self.app._last_tick = tick
                self.app._cue("tick")
        else:
            self.app._last_tick = None
        if result.activated == "back":
            self.app._back_to_menu()
        elif result.activated == "capture":
            self.app._cue("click")
            self.app.camera.start_countdown(ctx.now)

        self.app.camera.draw(ctx.frame, ctx.now)
        for b in self.camera_buttons:
            draw_button(ctx.frame, b, result)
        draw_toast(ctx.frame, self.app._toast, ctx.now, self.app.width)
        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, False)
        return ctx.frame
