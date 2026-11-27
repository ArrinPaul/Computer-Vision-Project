"""Settings screen: a visible panel for preferences that were previously keyboard-only."""

from typing import TYPE_CHECKING, List

import cv2
import numpy as np

from core.interaction import Button, SelectorResult
from screens.base import MENU, SETTINGS, FrameContext, Screen
from core.settings import HANDS
from core.tutorial import Tutorial
from core.ui_widgets import (
    ACCENT,
    BORDER,
    MUTED,
    SUCCESS,
    SURFACE,
    TEXT,
    draw_button,
    draw_panel,
    draw_text,
    draw_toast,
)

if TYPE_CHECKING:
    from core.gesture_app import GestureApp

ROW_H = 64
ROW_GAP = 12
PANEL_W = 720


class SettingsScreen(Screen):
    mode = SETTINGS

    def __init__(self, app: "GestureApp") -> None:
        super().__init__(app)
        self.back_button = Button("back", "Back", (12, 12, 110, 56))
        self.rows = self._layout_rows()

    def _panel_origin(self):
        x0 = (self.app.width - PANEL_W) // 2
        y0 = 110
        return x0, y0

    def _layout_rows(self) -> List[Button]:
        x0, y0 = self._panel_origin()
        toggle_w, toggle_h = 190, 48
        tx = x0 + PANEL_W - 24 - toggle_w
        ids = ("hand", "sound", "skeleton", "consent", "highscore", "calibrate", "tutorial")
        rows = []
        for i, rid in enumerate(ids):
            ry = y0 + 24 + i * (ROW_H + ROW_GAP)
            rows.append(Button(rid, rid, (tx, ry + (ROW_H - toggle_h) // 2, toggle_w, toggle_h)))
        return rows

    def buttons(self) -> List[Button]:
        return [self.back_button] + self.rows

    def _row(self, rid: str) -> Button:
        return next(r for r in self.rows if r.id == rid)

    def step(self, ctx: FrameContext) -> np.ndarray:
        frame = cv2.convertScaleAbs(ctx.frame, alpha=0.4)
        all_buttons = [self.back_button] + self.rows
        result = self.app.selector.update(all_buttons, ctx.cursor, ctx.pinching, ctx.now)

        x0, y0 = self._panel_origin()
        panel_h = 24 + len(self.rows) * (ROW_H + ROW_GAP) + 16
        draw_panel(frame, (x0, y0, PANEL_W, panel_h), radius=22, border=ACCENT, alpha=0.9)
        draw_text(frame, "Settings", (x0 + 28, y0 - 24), 0.8, TEXT, 2, font=cv2.FONT_HERSHEY_DUPLEX)

        self._draw_row(frame, "hand", "Preferred hand", self.app.settings.dominant_hand.title(), result)
        self._draw_row(frame, "sound", "Sound cues", "On" if self.app.sound.enabled else "Off", result)
        self._draw_row(frame, "skeleton", "Hand skeleton overlay",
                       "On" if self.app.show_skeleton else "Off", result)
        self._draw_row(frame, "consent", "AI drawing guesses", self._consent_label(), result)
        self._draw_row(frame, "highscore", "Drawing game best score",
                       f"{self.app.settings.game_high_score} · Reset", result)
        self._draw_row(frame, "calibrate", "Active area", "Recalibrate", result)
        self._draw_row(frame, "tutorial", "Tutorial", "Replay", result)

        draw_button(frame, self.back_button, result)
        draw_toast(frame, self.app._toast, ctx.now, self.app.width)

        if result.activated:
            self._handle(result.activated, ctx.now)
        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, False)
        return frame

    def _consent_label(self) -> str:
        consent = self.app.settings.ai_drawings_consent
        if consent is True:
            return "Allowed"
        if consent is False:
            return "Friend mode only"
        return "Ask next time"

    def _draw_row(self, frame: np.ndarray, rid: str, label: str, value: str, result: SelectorResult) -> None:
        x0, y0 = self._panel_origin()
        idx = [r.id for r in self.rows].index(rid)
        ry = y0 + 24 + idx * (ROW_H + ROW_GAP)
        draw_text(frame, label, (x0 + 28, ry + ROW_H // 2 + 7), 0.65, TEXT, 1, shadow=False)

        btn = self._row(rid)
        hovered = result.hovered == rid
        draw_panel(frame, btn.rect, radius=12, fill=SURFACE, border=ACCENT if hovered else BORDER,
                   alpha=1.0, shadow=False)
        color = SUCCESS if value in ("On", "Allowed") else (ACCENT if hovered else MUTED)
        draw_text(frame, value, (btn.rect[0] + btn.rect[2] // 2, btn.rect[1] + btn.rect[3] // 2 + 6),
                  0.55, color, 1, shadow=False, align="center")
        if hovered and result.progress > 0:
            x, y, w, h = btn.rect
            track_y = y + h - 6
            fill_w = int((w - 12) * result.progress)
            cv2.rectangle(frame, (x + 6, track_y), (x + 6 + fill_w, track_y + 3), ACCENT, -1)

    def _handle(self, action: str, now: float) -> None:
        app = self.app
        if action == "back":
            app._cue("back")
            app.open_mode(MENU)
        elif action == "hand":
            nxt = HANDS[(HANDS.index(app.settings.dominant_hand) + 1) % len(HANDS)]
            app.settings.set("dominant_hand", nxt)
            app._cue("click")
        elif action == "sound":
            enabled = not app.sound.enabled
            app.sound.enabled = enabled
            app.settings.set("sound", enabled)
            if enabled:
                app._cue("click")
        elif action == "skeleton":
            app.show_skeleton = not app.show_skeleton
            app.settings.set("show_skeleton", app.show_skeleton)
            app._cue("click")
        elif action == "consent":
            consent = app.settings.ai_drawings_consent
            nxt = {True: False, False: None, None: True}[consent]
            app.settings.set("ai_drawings_consent", nxt)
            app._cue("click")
        elif action == "highscore":
            app.settings.set("game_high_score", 0)
            app._cue("back")
            app._toast_msg("High score reset", now)
        elif action == "calibrate":
            app._cue("click")
            app._enter_calibration()
        elif action == "tutorial":
            app._cue("click")
            app.help_open = False
            app.tutorial = Tutorial()
            app.open_mode(MENU)
