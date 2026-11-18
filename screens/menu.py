"""Menu screen: top-level dashboard with module tiles, tutorial, and help."""

from typing import TYPE_CHECKING, List, Tuple

import cv2
import numpy as np

from hand_overlay import draw_info_panel
from interaction import Button, SelectorResult
from screens.base import AIR_MOUSE, CAMERA, CANVAS, GAME, MEDIA, MENU, PRESENTER, VOICE, FrameContext, Screen
from ui_widgets import (
    ACCENT,
    APP_TITLE,
    MUTED,
    PANEL,
    TEXT,
    draw_button,
    draw_progress_bar,
    get_icon,
    blit,
)

if TYPE_CHECKING:
    from gesture_app import GestureApp
    from tutorial import Tutorial


class MenuScreen(Screen):
    mode = MENU

    def __init__(self, app: "GestureApp") -> None:
        super().__init__(app)
        self.menu_buttons = self._layout_menu()
        self.footer_buttons = [
            Button("help", "Help", (app.width - 290, app.height - 78, 130, 46)),
            Button("calibrate", "Calibrate", (app.width - 150, app.height - 78, 140, 46)),
        ]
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
            (AIR_MOUSE, "Air Mouse", 6),
            (PRESENTER, "Present", 7),
        )
        buttons = []
        for bid, label, k in items:
            cx = k * self.app.width // 8
            # hit area: round icon disc plus label plate underneath
            buttons.append(Button(bid, label, (cx - 75, cy - 80, 150, 240)))
        return buttons

    def buttons(self) -> List[Button]:
        if self.app.help_open:
            return [self.help_close]
        return self.menu_buttons + self.footer_buttons

    def step(self, ctx: FrameContext) -> np.ndarray:
        frame = ctx.frame
        # live camera feed with dark header band
        gradient = np.linspace(60, 42, 120).astype(np.uint8)[:, None, None]
        frame[:120] = gradient
        title = APP_TITLE
        font = cv2.FONT_HERSHEY_DUPLEX
        size = cv2.getTextSize(title, font, 1.2, 2)[0]
        tx = (self.app.width - size[0]) // 2
        cv2.putText(frame, title, (tx + 2, 52), font, 1.2, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, title, (tx, 50), font, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        sub = "Point and hover to activate modules"
        ss = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
        cv2.putText(
            frame,
            sub,
            ((self.app.width - ss[0]) // 2, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        tut = self.app.tutorial
        if tut is not None and tut.blocks_menu:
            result = SelectorResult()  # the tutorial must not open real modes
        elif self.app.help_open:
            result = self.app.selector.update([self.help_close], ctx.cursor, ctx.pinching, ctx.now)
        else:
            result = self.app.selector.update(
                self.menu_buttons + self.footer_buttons, ctx.cursor, ctx.pinching, ctx.now
            )

        icons = {
            CANVAS: "paint_icon.png",
            CAMERA: "camera_icon.png",
            VOICE: "mic_icon.png",
            GAME: "game_icon.png",
            MEDIA: "media_icon.png",
            AIR_MOUSE: "mouse_icon.png",
            PRESENTER: "presenter_icon.png",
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
        cv2.putText(
            frame,
            "Q quit  |  ? help",
            (self.app.width - 190, self.app.height - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            MUTED,
            1,
            cv2.LINE_AA,
        )

        if tut is not None:
            self._draw_tutorial(frame, tut, ctx.now)
        if self.app.help_open:
            self._draw_help(frame, result)
        if result.activated:
            self._menu_action(result.activated)
        self.app._ui = (ctx.cursor, hand, ctx.pinching, result, False)
        return frame

    def _menu_action(self, action: str) -> None:
        if action in (CANVAS, CAMERA, VOICE, GAME, MEDIA, AIR_MOUSE, PRESENTER):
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

    def _draw_menu_item(self, frame: np.ndarray, b: Button, result: SelectorResult, icon) -> None:
        x, y, w, h = b.rect
        cx, cy = x + w // 2, y + 80
        if result.hovered == b.id:
            cv2.circle(frame, (cx, cy), 80, (0, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 70, (80, 80, 80), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 70, (120, 120, 120), 2, cv2.LINE_AA)
        blit(frame, icon, cx - 60, cy - 60)
        size = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        lx, ly = cx - size[0] // 2, cy + 120
        cv2.rectangle(frame, (lx - 10, ly - 25), (lx + size[0] + 10, ly + 5), (50, 50, 50), -1)
        cv2.rectangle(frame, (lx - 10, ly - 25), (lx + size[0] + 10, ly + 5), (100, 100, 100), 1)
        cv2.putText(
            frame, b.label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA
        )

    def _tutorial_box(self) -> Tuple[int, int, int, int]:
        return (self.app.width // 2 - 110, 134, 220, 100)

    def _draw_tutorial(self, frame: np.ndarray, tut: "Tutorial", now: float) -> None:
        if tut.blocks_menu:
            x, y, w, h = self._tutorial_box()
            if tut.step == "move":
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 3)
                cv2.putText(
                    frame,
                    "Move here",
                    (x + 48, y + 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
        panel_w = 760
        x0 = (self.app.width - panel_w) // 2
        y0 = 520
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + 84), (30, 30, 30), -1)
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + 84), ACCENT, 2)
        cv2.putText(
            frame,
            tut.message,
            (x0 + 20, y0 + 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if tut.blocks_menu:
            cv2.putText(
                frame,
                "Press S to skip",
                (x0 + 20, y0 + 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                MUTED,
                1,
                cv2.LINE_AA,
            )
            prog = tut.progress(now)
            if prog > 0:
                cv2.rectangle(
                    frame,
                    (x0 + 20, y0 + 76),
                    (x0 + 20 + int((panel_w - 40) * prog), y0 + 80),
                    (0, 255, 0),
                    -1,
                )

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
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + w, y0 + h), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)
        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), ACCENT, 2)
        cv2.putText(
            frame,
            "Gestures and keys",
            (x0 + 24, y0 + 46),
            cv2.FONT_HERSHEY_DUPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        for i, (label, text) in enumerate(self._help_lines()):
            y = y0 + 90 + i * 34
            cv2.putText(
                frame, label, (x0 + 24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ACCENT, 1, cv2.LINE_AA
            )
            cv2.putText(
                frame, text, (x0 + 280, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT, 1, cv2.LINE_AA
            )
        draw_button(frame, self.help_close, result)
