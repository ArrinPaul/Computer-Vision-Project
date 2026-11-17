"""Voice screen: wrapper around the legacy voice assistant module."""

from typing import TYPE_CHECKING

import numpy as np

from screens.base import VOICE, FrameContext, Screen

if TYPE_CHECKING:
    from gesture_app import GestureApp


class VoiceScreen(Screen):
    mode = VOICE

    def __init__(self, app: "GestureApp") -> None:
        super().__init__(app)

    def on_leave(self) -> None:
        if VOICE in self.app.legacy:
            self.app.legacy[VOICE].close()

    def step(self, ctx: FrameContext) -> np.ndarray:
        try:
            frame, should_exit = self.app.legacy[VOICE].run(
                ctx.frame, ctx.hand, (self.app.width, self.app.height)
            )
        except Exception as e:
            print(f"voice mode error: {e}")
            should_exit = True
        if should_exit:
            self.app._back_to_menu()
        return frame
