"""Gestures screen: custom hand gesture recording and action assignment."""

import math
from typing import TYPE_CHECKING, List, Optional, Tuple

import cv2
import numpy as np

from core.gesture_trainer import MAX_GESTURES, Recorder, extract_features
from core.interaction import Button
from modes.media_actions import ACTIONS, next_action
from screens.base import GESTURES, MEDIA, FrameContext, Screen
from core.ui_widgets import (
    ACCENT,
    BORDER,
    MUTED,
    SURFACE,
    SURFACE_HOVER,
    TEXT,
    draw_button,
    draw_hint,
    draw_panel,
    draw_text,
    draw_toast,
    rounded_rect,
)

if TYPE_CHECKING:
    from core.gesture_app import GestureApp


class GesturesScreen(Screen):
    mode = GESTURES

    def __init__(self, app: "GestureApp") -> None:
        super().__init__(app)
        self.gesture_buttons = [
            Button("back", "Back", (12, 12, 110, 56)),
            Button("record", "Record", (132, 12, 150, 56)),
            Button("action", "Action", (292, 12, 330, 56)),
            Button("delete", "Delete", (632, 12, 120, 56)),
        ]
        self.cancel_buttons = [
            Button("cancel", "Cancel", (app.width // 2 - 70, app.height - 90, 140, 52))
        ]

    def _gesture_rows(self) -> List[Button]:
        rows = []
        for i, g in enumerate(self.app.library.gestures[:8]):
            rows.append(Button(f"g:{g.name}", g.name, (40, 110 + i * 58, 400, 50)))
        return rows

    def buttons(self) -> List[Button]:
        if self.app.recorder.active:
            return self.cancel_buttons
        return self.gesture_buttons + self._gesture_rows()

    def on_enter(self) -> None:
        self.app.recorder.cancel()
        self.app._selected = None

    def step(self, ctx: FrameContext) -> np.ndarray:
        base = cv2.convertScaleAbs(ctx.frame, alpha=0.5)
        rec = self.app.recorder
        rows = self._gesture_rows()

        rec.update(ctx.hand, ctx.now)
        if rec.state == Recorder.DONE:
            self._finish_recording(ctx.now)
        elif rec.state == Recorder.FAILED:
            self.app._toast_msg(rec.message, ctx.now, 3.5)
            self.app._cue("back")
            rec.cancel()

        buttons = self.cancel_buttons if rec.active else (self.gesture_buttons + rows)
        result = self.app.selector.update(buttons, ctx.cursor, ctx.pinching, ctx.now)
        if result.activated:
            self._gestures_action(result.activated, ctx.now)
            rows = self._gesture_rows()  # the action may have added or deleted a gesture

        seen = None
        if ctx.hand is not None and not rec.active and self.app.library.gestures:
            seen = self.app.library.classify(extract_features(ctx.hand.landmarks, ctx.hand.handedness))

        self._draw_gestures_screen(base, rows, rec.active, result, seen, ctx.now)
        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, False)
        return base

    def _finish_recording(self, now: float) -> None:
        rec = self.app.recorder
        samples = rec.samples
        rec.cancel()
        similar = self.app.library.closest_other(samples)
        gesture = self.app.library.add(samples)
        if gesture is None:
            self.app._toast_msg("Could not save the gesture", now, 3.0)
            return
        self.app._selected = gesture.name
        self.app._cue("ok")
        msg = f"Saved {gesture.name}. Press Action to choose what it does."
        if similar and similar[1] < self.app.library.threshold:
            msg = f"Saved, but it looks like {similar[0]}. Pick a clearly different pose."
        self.app._toast_msg(msg, now, 4.0)

    def _gestures_action(self, action: str, now: float) -> None:
        if action == "back":
            self.app._cue("back")
            self.app.open_mode(MEDIA)
        elif action == "cancel":
            self.app.recorder.cancel()
            self.app._toast_msg("Recording cancelled", now)
        elif action == "record":
            if len(self.app.library.gestures) >= MAX_GESTURES:
                self.app._toast_msg("Gesture limit reached. Delete one first.", now, 3.0)
            else:
                self.app._cue("click")
                self.app.recorder.start(now)
        elif action == "action":
            gesture = self.app.library.get(self.app._selected) if self.app._selected else None
            if gesture is None:
                self.app._toast_msg("Select a gesture first", now)
            else:
                self.app._cue("click")
                self.app.library.set_action(gesture.name, next_action(gesture.action))
        elif action == "delete":
            name, until = self.app._delete_confirm
            if self.app._selected is None:
                self.app._toast_msg("Select a gesture first", now)
            elif name == self.app._selected and now < until:
                self.app.library.delete(self.app._selected)
                self.app._toast_msg(f"Deleted {self.app._selected}", now)
                self.app._cue("back")
                self.app._selected, self.app._delete_confirm = None, (None, 0.0)
            else:
                self.app._delete_confirm = (self.app._selected, now + 4.0)
                self.app._toast_msg("Hold Delete again to confirm", now, 3.0)
        elif action.startswith("g:"):
            self.app._cue("click")
            self.app._selected = action[2:]
            self.app._delete_confirm = (None, 0.0)

    def _draw_gestures_screen(
        self,
        frame: np.ndarray,
        rows: List[Button],
        recording: bool,
        result,
        seen: Optional[Tuple[str, float]],
        now: float,
    ) -> None:
        rec = self.app.recorder
        selected = self.app.library.get(self.app._selected) if self.app._selected else None
        for b in self.gesture_buttons:
            label = b.label
            if b.id == "action":
                label = f"Action: {ACTIONS[selected.action]}" if selected else "Action"
            draw_button(frame, Button(b.id, label, b.rect), result)
        if not self.app.library.gestures:
            draw_text(frame, "No personal gestures yet. Press Record, then hold a pose you like.",
                      (40, 150), 0.7, MUTED, 1)
        for row in rows:
            g = self.app.library.get(row.label)
            if g is None:
                continue
            x, y, w, h = row.rect
            chosen = row.label == self.app._selected
            hovered = result.hovered == row.id
            draw_panel(frame, (x, y, w, h), radius=10,
                       fill=SURFACE_HOVER if chosen else SURFACE,
                       border=ACCENT if (chosen or hovered) else BORDER, alpha=1.0, shadow=False)
            draw_text(frame, row.label, (x + 12, y + 32), 0.7, TEXT, 2, shadow=False)
            draw_text(frame, ACTIONS[g.action], (x + 190, y + 32), 0.6,
                      ACCENT if g.action != "none" else MUTED, 1, shadow=False)
            if hovered and result.progress > 0:
                rounded_rect(frame, (x, y + h - 5), (x + int(w * result.progress), y + h), ACCENT, -1, radius=2)
        if seen:
            draw_text(frame, f"Seen now: {seen[0]} ({seen[1]:.0%})", (500, 150), 0.9, ACCENT, 2)
        elif self.app.library.gestures and not recording:
            draw_text(frame, "Show a gesture to test it", (500, 150), 0.7, MUTED, 1)
        if recording:
            for b in self.cancel_buttons:
                draw_button(frame, b, result)
            if rec.state == Recorder.COUNTDOWN:
                n = str(max(1, math.ceil(rec.remaining(now))))
                draw_text(frame, n, (self.app.width // 2, 400), 5, TEXT, 7,
                          font=cv2.FONT_HERSHEY_DUPLEX, align="center")
                text = "Get your pose ready"
            else:
                text = f"Recording... hold the pose ({len(rec.samples)} samples)"
            draw_text(frame, text, (self.app.width // 2, 440), 0.9, ACCENT, 2, align="center")
        if not recording:
            draw_hint(
                frame,
                "Personal gestures only run in Media mode, and only the actions in the list",
                self.app.height,
            )
        draw_toast(frame, self.app._toast, now, self.app.width)
