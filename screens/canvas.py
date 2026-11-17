"""Canvas screen: air-drawing, shape identification, color palette, and erasing."""

from datetime import datetime
import os
import threading
from typing import TYPE_CHECKING, List

import cv2
import numpy as np

from hand_tracker_enhanced import HandPose
from interaction import Button, INDEX_TIP, THUMB_TIP
from screens.base import CANVAS, FrameContext, Screen
from shape_recognition import detect_shape
from ui_widgets import MUTED, SWATCHES, draw_button, draw_hint, draw_toast

if TYPE_CHECKING:
    from gesture_app import GestureApp

ERASER_RADIUS = 48


class CanvasScreen(Screen):
    mode = CANVAS

    def __init__(self, app: "GestureApp") -> None:
        super().__init__(app)
        self.canvas_buttons = self._layout_canvas()

    def _layout_canvas(self) -> List[Button]:
        buttons = []
        x = 12
        for bid, label in (
            ("back", "Back"),
            ("undo", "Undo"),
            ("redo", "Redo"),
            ("clear", "Clear"),
            ("save", "Save"),
            ("identify", "Identify"),
        ):
            buttons.append(Button(bid, label, (x, 12, 110, 56)))
            x += 120
        for bid, label in (("size-", "-"), ("size+", "+")):
            buttons.append(Button(bid, label, (x + 4, 12, 56, 56)))
            x += 64
        sw = 56
        x = self.app.width - 12 - len(SWATCHES) * (sw + 8) + 8
        for name in SWATCHES:
            buttons.append(Button(f"color:{name}", name, (x, 12, sw, sw)))
            x += sw + 8
        return buttons

    def buttons(self) -> List[Button]:
        return self.canvas_buttons

    def on_enter(self) -> None:
        if self.app.canvas.state.name in ("IDLE", "STOPPED", "ERROR"):
            self.app.canvas.start()
        else:
            self.app.canvas.resume()

    def on_leave(self) -> None:
        self._end_stroke()
        self.app._erasing = False
        self.app._palm_since = None
        self.app._eraser_pos = None
        self.app.canvas.pause()

    def _end_stroke(self) -> None:
        if self.app._was_drawing:
            self.app.canvas.end_stroke()
            self.app._was_drawing = False

    def step(self, ctx: FrameContext) -> np.ndarray:
        # camera feed, dimmed, with strokes composited on top
        base = cv2.convertScaleAbs(ctx.frame, alpha=0.45)

        result = self.app.selector.update(self.canvas_buttons, ctx.cursor, ctx.pinching, ctx.now)
        over_button = result.hovered is not None

        # draw only while pinching away from the toolbar
        drawing = bool(ctx.hand) and ctx.pinching and not over_button
        if drawing:
            tx, ty = ctx.hand.landmarks[THUMB_TIP][:2]
            ix, iy = ctx.hand.landmarks[INDEX_TIP][:2]
            px, py = self.app.brush.update(
                *self.app._to_px(self.app.area.apply((tx + ix) / 2, (ty + iy) / 2)), ctx.now
            )
            self.app.canvas.handle_gesture(
                "pinch", (px / (self.app.width - 1), py / (self.app.height - 1)), {}
            )
            self.app._was_drawing = True
            self.app._ink_dirty = True
        else:
            self._end_stroke()
            self.app.brush.reset()
            if not ctx.pinching and not self.app._erasing:
                for e in ctx.events:
                    if e.gesture_type.value == "swipe_left":
                        self.app.canvas.cycle_color(-1)
                    elif e.gesture_type.value == "swipe_right":
                        self.app.canvas.cycle_color(1)

        self._update_eraser(ctx.hand, ctx.pinching, over_button, ctx.now)

        if result.activated:
            self._run_canvas_action(result.activated, ctx.now)

        # Re-composite strokes only when changed (drawing, undo, clear)
        if self.app._ink_dirty or self.app._ink is None:
            self.app._ink = self.app.canvas.canvas.merge_layers()
            gray = cv2.cvtColor(self.app._ink, cv2.COLOR_BGR2GRAY)
            _, self.app._ink_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)
            self.app._ink_dirty = False
        cv2.copyTo(self.app._ink, self.app._ink_mask, base)
        frame = base
        if self.app._eraser_pos is not None:  # eraser preview ring
            cv2.circle(
                frame,
                self.app._eraser_pos,
                ERASER_RADIUS,
                (255, 255, 255),
                3 if self.app._erasing else 1,
                cv2.LINE_AA,
            )

        for b in self.canvas_buttons:
            draw_button(frame, b, result, canvas=self.app.canvas)
        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, drawing)
        draw_hint(
            frame,
            "Pinch to draw | open palm to erase | swipe to change colour",
            self.app.height,
        )
        self._draw_canvas_status(frame)
        draw_toast(frame, self.app._toast, ctx.now, self.app.width)
        return frame

    def _draw_canvas_status(self, frame: np.ndarray) -> None:
        c = self.app.canvas
        text = (
            f"Pen size {c.current_tool.size}   Undo {len(c.canvas.history)}   "
            f"Redo {len(c.canvas.redo_history)}"
        )
        cv2.putText(
            frame,
            text,
            (14, self.app.height - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            MUTED,
            1,
            cv2.LINE_AA,
        )

    def _run_canvas_action(self, action: str, now: float) -> None:
        if action in ("undo", "redo", "clear"):
            self.app._ink_dirty = True
        if action != "back":
            self.app._cue("ok" if action == "save" else "click")
        if action == "back":
            self.app._back_to_menu()
        elif action == "undo":
            self.app._toast_msg("Undone" if self.app.canvas.undo() else "Nothing to undo", now)
        elif action == "redo":
            self.app._toast_msg("Redone" if self.app.canvas.redo() else "Nothing to redo", now)
        elif action in ("size-", "size+"):
            self.app.canvas.set_brush_size(
                self.app.canvas.current_tool.size + (2 if action == "size+" else -2)
            )
            self.app._toast_msg(f"Pen size {self.app.canvas.current_tool.size}", now)
        elif action == "clear":
            self.app.canvas.clear_canvas()
            self.app._toast_msg("Cleared (Undo brings it back)", now)
        elif action == "identify":
            self._identify(now)
        elif action == "save":
            os.makedirs(self.app.save_dir, exist_ok=True)
            path = os.path.join(
                self.app.save_dir, f"canvas_{datetime.now():%Y%m%d_%H%M%S}.png"
            )
            ok = self.app.canvas.save_canvas(path)
            self.app._toast_msg(
                f"Saved {os.path.basename(path)}" if ok else "Save failed", now, 3.0
            )
        elif action.startswith("color:"):
            self.app.canvas.set_color(action.split(":", 1)[1])

    def _identify(self, now: float) -> None:
        strokes = self.app.canvas.canvas.merge_layers()
        name, conf = detect_shape(strokes)
        if name == "empty":
            self.app._toast_msg("Draw something first", now)
            return
        self.app._toast_msg(f"Looks like: {name.replace('_', ' ')} ({conf:.0%})", now, 4.0)
        if conf >= 0.7 or self.app._ai_busy:
            return
        if not self.app._analyzer_tried:
            self.app._analyzer_tried = True
            try:
                from ai_drawing_analyzer import AIDrawingAnalyzer

                self.app._analyzer = AIDrawingAnalyzer()
            except Exception as e:
                print(f"AI analyzer unavailable: {e}")
        if not self.app._analyzer or not self.app._analyzer.available:
            return

        picture = np.full_like(strokes, 255)  # ink on white reads better for the model
        mask = strokes.any(axis=2)
        picture[mask] = strokes[mask]
        self.app._ai_busy = True

        def ask():
            try:
                answer = self.app._analyzer.quick_identify(picture)
                self.app._toast = (f"AI: {answer}", self.app._last_now + 5.0)
            finally:
                self.app._ai_busy = False

        threading.Thread(target=ask, daemon=True).start()

    def _update_eraser(self, hand, pinching: bool, over_button: bool, now: float) -> None:
        palm = (
            hand is not None
            and hand.pose == HandPose.OPEN_PALM
            and not pinching
            and not over_button
        )
        if not palm:
            self.app._palm_since = None
            self.app._erasing = False
            self.app._eraser_pos = None
            self.app.eraser.reset()
            return
        if self.app._palm_since is None:
            self.app._palm_since = now
        pos = self.app.eraser.update(
            *self.app._to_px(self.app.area.apply(*hand.landmarks[9][:2])), now
        )
        self.app._eraser_pos = pos
        if now - self.app._palm_since >= 0.25:
            if not self.app._erasing:
                self.app.canvas.begin_erase()
                self.app._erasing = True
            self.app.canvas.erase(pos, ERASER_RADIUS)
            self.app._ink_dirty = True
