"""Media screen: hands-free music and volume control."""

from typing import TYPE_CHECKING, List

import cv2
import numpy as np

from interaction import INDEX_TIP, THUMB_TIP, Button
from screens.base import GESTURES, MEDIA, FrameContext, Screen
from ui_widgets import draw_button, draw_hint, draw_toast

if TYPE_CHECKING:
    from gesture_app import GestureApp


class MediaScreen(Screen):
    mode = MEDIA

    def __init__(self, app: "GestureApp") -> None:
        super().__init__(app)
        self.media_buttons = self._layout_media()

    def _layout_media(self) -> List[Button]:
        buttons = [
            Button("back", "Back", (12, 12, 110, 56)),
            Button("gestures", "My gestures", (132, 12, 210, 56)),
        ]
        controls = (
            ("m_prev", "Prev"),
            ("m_play", "Play/Pause"),
            ("m_next", "Next"),
            ("m_vol_down", "Vol -"),
            ("m_vol_up", "Vol +"),
            ("m_mute", "Mute"),
        )
        bw, gap = 150, 14
        x = (self.app.width - (len(controls) * bw + (len(controls) - 1) * gap)) // 2
        for bid, label in controls:
            buttons.append(Button(bid, label, (x, 150, bw, 90)))
            x += bw + gap
        return buttons

    def buttons(self) -> List[Button]:
        return self.media_buttons

    def on_enter(self) -> None:
        self.app.media.on_enter()

    def step(self, ctx: FrameContext) -> np.ndarray:
        base = cv2.convertScaleAbs(ctx.frame, alpha=0.5)
        result = self.app.selector.update(self.media_buttons, ctx.cursor, ctx.pinching, ctx.now)

        pinch_v = None
        if ctx.hand is not None:
            ty = ctx.hand.landmarks[THUMB_TIP][1]
            iy = ctx.hand.landmarks[INDEX_TIP][1]
            pinch_v = self.app.area.apply(0.5, (ty + iy) / 2)[1]
        note = self.app.media.update(
            ctx.hand, ctx.events, ctx.pinching, result.hovered is not None, pinch_v, ctx.now
        )
        if note:
            self.app._toast_msg(note, ctx.now, 2.0)
            self.app._cue("click")

        if result.activated:
            self._media_button(result.activated, ctx.now)

        for b in self.media_buttons:
            draw_button(base, b, result)
        self.app.media.draw(base, ctx.now)
        draw_hint(
            base,
            "Swipe = next / previous | open palm = play / pause | pinch and move up / down = volume",
            self.app.height,
        )
        if not self.app.actions.available:
            cv2.putText(
                base,
                "Media control is not available on this machine",
                (14, self.app.height - 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        draw_toast(base, self.app._toast, ctx.now, self.app.width)
        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, False)
        return base

    def _media_button(self, action: str, now: float) -> None:
        if action == "back":
            self.app._back_to_menu()
            return
        if action == "gestures":
            self.app._cue("select")
            self.app.open_mode(GESTURES)
            return
        mapping = {
            "m_prev": "prev_track",
            "m_play": "play_pause",
            "m_next": "next_track",
            "m_vol_down": "volume_down",
            "m_vol_up": "volume_up",
            "m_mute": "mute",
        }
        if action in mapping:
            self.app._cue("click")
            self.app._toast_msg(self.app.actions.run(mapping[action]) or "", now, 2.0)
