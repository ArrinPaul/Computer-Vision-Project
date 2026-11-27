"""Menu screen: top-level dashboard with module tiles, tutorial, and help."""

from typing import TYPE_CHECKING, List, Tuple

import cv2
import numpy as np

from core.hand_overlay import draw_info_panel
from core.interaction import Button, SelectorResult
from screens.base import (
    CAMERA,
    CANVAS,
    GAME,
    MEDIA,
    MENU,
    SETTINGS,
    VOICE,
    FrameContext,
    Screen,
)
from core.ui_widgets import (
    ACCENT,
    ACCENT_DIM,
    MUTED,
    SUCCESS,
    SURFACE,
    SURFACE_HOVER,
    TEXT,
    draw_button,
    draw_panel,
    draw_progress_bar,
    draw_text,
    get_icon,
    rounded_rect,
    blit,
)

if TYPE_CHECKING:
    from core.gesture_app import GestureApp
    from core.tutorial import Tutorial


class MenuScreen(Screen):
    mode = MENU

    def __init__(self, app: "GestureApp") -> None:
        super().__init__(app)
        self.menu_buttons = self._layout_menu()
        self.footer_buttons = self._layout_footer()
        self.help_close = Button(
            "help_close", "Close", (app.width // 2 - 70, app.height - 150, 140, 52)
        )

    def _layout_menu(self) -> List[Button]:
        cy = int(self.app.height * 0.46)
        items = (
            (VOICE, "Voice Assistant", 1),
            (CAMERA, "Camera", 2),
            (CANVAS, "Canvas", 3),
            (GAME, "Game", 4),
            (MEDIA, "Media", 5),
        )
        buttons = []
        for bid, label, k in items:
            cx = k * self.app.width // 6
            # hit area: round icon disc plus label plate underneath
            buttons.append(Button(bid, label, (cx - 75, cy - 80, 150, 240)))
        return buttons

    def _layout_footer(self) -> List[Button]:
        # Centered row, matching the centered title above the icon grid.
        bw, bh, gap = 130, 46, 16
        total = bw * 3 + gap * 2
        x0 = (self.app.width - total) // 2
        y = self.app.height - 78
        items = (("help", "Help"), ("settings", "Settings"), ("calibrate", "Calibrate"))
        return [
            Button(bid, label, (x0 + i * (bw + gap), y, bw, bh))
            for i, (bid, label) in enumerate(items)
        ]

    def buttons(self) -> List[Button]:
        if self.app.help_open:
            return [self.help_close]
        return self.menu_buttons + self.footer_buttons

    def step(self, ctx: FrameContext) -> np.ndarray:
        frame = ctx.frame

        tut = self.app.tutorial
        if tut is not None and tut.blocks_menu:
            result = SelectorResult()  # the tutorial must not open real modes
        elif self.app.help_open:
            result = self.app.selector.update([self.help_close], ctx.cursor, ctx.pinching, ctx.now)
        else:
            result = self.app.selector.update(
                self.menu_buttons + self.footer_buttons, ctx.cursor, ctx.pinching, ctx.now
            )

        if not self.app.help_open:
            draw_text(frame, "Choose a mode", (self.app.width // 2, 78), 1.0, TEXT, 2,
                      font=cv2.FONT_HERSHEY_DUPLEX, shadow=True, align="center")

        icons = {
            CANVAS: "paint_icon.png",
            CAMERA: "camera_icon.png",
            VOICE: "mic_icon.png",
            GAME: "game_icon.png",
            MEDIA: "media_icon.png",
        }
        for b in self.menu_buttons:
            self._draw_menu_item(frame, b, result, get_icon(icons[b.id], 120, self.app._icons))
        for b in self.footer_buttons:
            draw_button(frame, b, result)

        if result.hovered and result.progress > 0 and not self.app.help_open:
            draw_progress_bar(frame, result.progress, self.app.width, self.app.height)

        hand = self.app._ui_hand
        if hand is not None:
            gesture = "pinch" if ctx.pinching else hand.pose.value
            draw_info_panel(frame, gesture, hand.confidence, hand.handedness)
        draw_text(frame, "Q quit  ·  ? help", (self.app.width - 14, self.app.height - 18),
                  0.5, MUTED, 1, align="right")

        if tut is not None:
            self._draw_tutorial(frame, tut, ctx.now)
        if self.app.help_open:
            self._draw_help(frame, result)
        if result.activated:
            self._menu_action(result.activated)
        self.app._ui = (ctx.cursor, hand, ctx.pinching, result, False)
        return frame

    def _menu_action(self, action: str) -> None:
        if action in (CANVAS, CAMERA, VOICE, GAME, MEDIA):
            self.app._cue("select")
            self.app.open_mode(action)
        elif action == "help":
            self.app._cue("click")
            self.app.help_open = True
        elif action == "help_close":
            self.app._cue("back")
            self.app.help_open = False
        elif action == "calibrate":
            self.app._cue("click")
            self.app._enter_calibration()
        elif action == "settings":
            self.app._cue("click")
            self.app.open_mode(SETTINGS)

    def _draw_menu_item(self, frame: np.ndarray, b: Button, result: SelectorResult, icon) -> None:
        x, y, w, h = b.rect
        cx, cy = x + w // 2, y + 80
        hovered = result.hovered == b.id
        draw_panel(frame, (x, y, w, h), radius=20, fill=SURFACE_HOVER if hovered else SURFACE,
                   border=ACCENT if hovered else None, alpha=0.82 if hovered else 0.62,
                   shadow=not hovered)
        if hovered:
            cv2.circle(frame, (cx, cy), 72, ACCENT, 2, cv2.LINE_AA)
        blit(frame, icon, cx - 60, cy - 60)
        draw_text(frame, b.label, (cx, cy + 118), 0.75, TEXT, 2, shadow=False, align="center")
        if hovered and result.progress > 0:
            cv2.ellipse(frame, (cx, cy), (76, 76), -90, 0, int(360 * result.progress),
                        ACCENT, 3, cv2.LINE_AA)

    def _tutorial_box(self) -> Tuple[int, int, int, int]:
        return (self.app.width // 2 - 110, 134, 220, 100)

    def _draw_tutorial(self, frame: np.ndarray, tut: "Tutorial", now: float) -> None:
        if tut.blocks_menu:
            x, y, w, h = self._tutorial_box()
            if tut.step == "move":
                rounded_rect(frame, (x, y), (x + w, y + h), ACCENT, 3, radius=14)
                draw_text(frame, "Move here", (x + 48, y + 58), 0.8, ACCENT, 2)
        panel_w = 760
        x0 = (self.app.width - panel_w) // 2
        y0 = 520
        draw_panel(frame, (x0, y0, panel_w, 84), radius=16, border=ACCENT, alpha=0.9)
        draw_text(frame, tut.message, (x0 + 20, y0 + 38), 0.75, TEXT, 2, shadow=False)
        if tut.blocks_menu:
            draw_text(frame, "Press S to skip", (x0 + 20, y0 + 68), 0.5, MUTED, 1, shadow=False)
            prog = tut.progress(now)
            if prog > 0:
                rounded_rect(frame, (x0 + 20, y0 + 76), (x0 + panel_w - 20, y0 + 80), ACCENT_DIM, -1, radius=2)
                rounded_rect(frame, (x0 + 20, y0 + 76),
                             (x0 + 20 + int((panel_w - 40) * prog), y0 + 80), SUCCESS, -1, radius=2)

    def _help_lines(self) -> List[Tuple[str, str]]:
        return [
            ("Move the cursor", "Point with your index finger"),
            ("Click / draw", "Pinch thumb and index finger"),
            ("Select a button", "Hold the cursor on it, or pinch"),
            ("Voice push-to-talk", "Hold rock sign 0.6s or press V to speak commands"),
            ("Canvas: colour", "Swipe left or right"),
            ("Camera: photo", "Hold a peace sign"),
            ("Camera: continuous", "Thumbs up (on / off)"),
            (
                "Keys",
                "Q quit  H hand lines  F speed  M sound ("
                + ("on" if self.app.sound.enabled else "off")
                + ")",
            ),
            (
                "",
                "L preferred hand ("
                + self.app.settings.dominant_hand
                + ")  C calibrate  T tutorial  ? help",
            ),
        ]

    def _draw_help(self, frame: np.ndarray, result: SelectorResult) -> None:
        x0, y0, w, h = 170, 140, self.app.width - 340, self.app.height - 300
        draw_panel(frame, (x0, y0, w, h), radius=20, border=ACCENT, alpha=0.93)
        draw_text(frame, "Gestures and keys", (x0 + 24, y0 + 46), 1.0, TEXT, 2, shadow=False,
                  font=cv2.FONT_HERSHEY_DUPLEX)
        for i, (label, text) in enumerate(self._help_lines()):
            y = y0 + 90 + i * 34
            draw_text(frame, label, (x0 + 24, y), 0.65, ACCENT, 1, shadow=False)
            draw_text(frame, text, (x0 + 280, y), 0.65, TEXT, 1, shadow=False)
        draw_button(frame, self.help_close, result)
