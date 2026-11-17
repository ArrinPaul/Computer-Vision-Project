"""The application: a menu plus the Canvas, Camera and Voice modes, driven by
the generation-2 core (HandTrackerEnhanced + GestureEngine).

`GestureApp.step(frame, hands)` takes one camera frame and the tracked hands and
returns the frame to display, so the whole app can be exercised in tests with
synthetic hands and no webcam. The camera loop lives in main.py.
"""

import math
import os
import threading
import time
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

from calibration import CORNERS, ActiveArea, Calibrator
from camera_mode import CameraMode
from canvas_module_enhanced import EnhancedCanvasModule
from gesture_engine import GestureEngine
from hand_overlay import draw_cursor, draw_hand_skeleton, draw_info_panel
from gesture_trainer import MAX_GESTURES, GestureLibrary, Recorder, extract_features
from hand_tracker_enhanced import HandPose, HandState
from media_actions import ACTIONS, MediaActions, next_action
from media_mode import MediaMode
from interaction import (
    Button,
    CursorSmoother,
    DwellSelector,
    PinchDetector,
    SelectorResult,
    INDEX_TIP,
    THUMB_TIP,
)
from module_manager import ModuleManager
from settings import HANDS, Settings
from shape_recognition import detect_shape
from sounds import SoundPlayer
from tutorial import Tutorial

HERE = os.path.dirname(os.path.abspath(__file__))

MENU, CANVAS, CAMERA, VOICE, CALIBRATE = "menu", "canvas", "camera", "voice", "calibrate"
MEDIA, GESTURES = "media", "gestures"

ERASER_RADIUS = 48

# BGR
ACCENT = (245, 135, 66)
TEXT = (235, 235, 235)
MUTED = (160, 160, 160)
PANEL = (48, 48, 48)

APP_TITLE = "AI Gesture Control System"

SWATCHES = ["red", "green", "blue", "yellow", "white"]


class LegacyModule:
    """Wraps a generation-1 mode (Camera, Voice) that exposes
    run(img, landmark_list[, size]) -> (img, should_exit). It is created only
    when the mode is first opened and thrown away when it exits."""

    def __init__(self, factory, wants_size: bool):
        self._factory = factory
        self._wants_size = wants_size
        self.instance = None

    def run(self, img, hand: Optional[HandState], size: Tuple[int, int]):
        if self.instance is None:
            self.instance = self._factory()
        lm_list = (
            [[i, p[0], p[1]] for i, p in enumerate(hand.landmarks)] if hand else []
        )
        if self._wants_size:
            return self.instance.run(img, lm_list, size)
        return self.instance.run(img, lm_list)

    def close(self) -> None:
        if self.instance is not None:
            try:
                self.instance.cleanup()
            except Exception as e:
                print(f"Module cleanup error: {e}")
            self.instance = None


def _make_voice_mode():
    from voice_assistant import VoiceAssistant

    return VoiceAssistant(os.path.join(HERE, "voice_config.json"))


class GestureApp:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        save_dir: Optional[str] = None,
        voice_factory=_make_voice_mode,
        analyzer=None,
        settings: Optional[Settings] = None,
        sound=None,
        actions=None,
        library=None,
    ):
        self.width, self.height = width, height
        self.save_dir = save_dir or os.path.join(HERE, "album")
        self.mode = MENU
        self.quit_requested = False

        self.settings = settings if settings is not None else Settings.load()
        self.area = ActiveArea(self.settings.active_area)
        self.sound = sound if sound is not None else SoundPlayer(self.settings.sound)
        self.tutorial: Optional[Tutorial] = None if self.settings.tutorial_done else Tutorial()
        self._tutorial_saved = self.settings.tutorial_done
        self.calibrator = Calibrator()
        self.help_open = False

        self.actions = actions if actions is not None else MediaActions(album_dir=self.save_dir)
        self.library = library if library is not None else GestureLibrary.load()
        self.media = MediaMode(self.actions, self.library)
        self.recorder = Recorder()
        self._selected: Optional[str] = None            # selected personal gesture
        self._delete_confirm: Tuple[Optional[str], float] = (None, 0.0)
        self._palm_since: Optional[float] = None
        self._erasing = False
        self._eraser_pos = None
        self.eraser = CursorSmoother(min_cutoff=1.5, beta=0.02)
        self._primary_id = None
        self._last_tick = None

        self.engine = GestureEngine()
        self.cursor = CursorSmoother(min_cutoff=1.2, beta=0.02)
        self.brush = CursorSmoother(min_cutoff=2.0, beta=0.03)
        self.pinch = PinchDetector()
        self.selector = DwellSelector(dwell=1.5)
        self._was_drawing = False

        self.canvas = EnhancedCanvasModule(width, height)
        self.canvas.show_palette = False  # the app draws its own palette buttons
        self.manager = ModuleManager()
        self.manager.register_module(self.canvas)

        self.legacy = {
            VOICE: LegacyModule(voice_factory, wants_size=True),
        }

        self.camera = CameraMode(self.save_dir)
        self.camera_buttons = self._layout_camera()
        self._analyzer = analyzer
        self._analyzer_tried = analyzer is not None
        self._ai_busy = False
        self._last_now = 0.0
        self._ink = None
        self._ink_mask = None
        self._ink_dirty = True
        self._icons = {}
        self.show_skeleton = True
        self.idle = False  # set by main.py while hand tracking is paused
        self._ui_hand = None
        self._ui = None  # (cursor, hand, pinching, result, drawing) for this frame
        self._toast: Tuple[str, float] = ("", 0.0)

        self.menu_buttons = self._layout_menu()
        self.canvas_buttons = self._layout_canvas()
        self.media_buttons = self._layout_media()
        self.gesture_buttons = self._layout_gestures()
        self.footer_buttons = [
            Button("help", "Help", (width - 290, height - 78, 130, 46)),
            Button("calibrate", "Calibrate", (width - 150, height - 78, 140, 46)),
        ]
        self.help_close = Button("help_close", "Close", (width // 2 - 70, height - 150, 140, 52))
        self.cancel_buttons = [Button("cancel", "Cancel", (width // 2 - 70, height - 90, 140, 52))]

    # ------------------------------------------------------------ layout

    def _layout_menu(self) -> List[Button]:
        cy = int(self.height * 0.46)
        items = ((VOICE, "Voice Assistant", 1), (CAMERA, "Camera", 2), (CANVAS, "Canvas", 3), (MEDIA, "Media", 4))
        buttons = []
        for bid, label, k in items:
            cx = k * self.width // 5
            # hit area: the round icon disc plus its label plate underneath
            buttons.append(Button(bid, label, (cx - 80, cy - 80, 160, 240)))
        return buttons

    def _layout_media(self) -> List[Button]:
        buttons = [Button("back", "Back", (12, 12, 110, 56)),
                   Button("gestures", "My gestures", (132, 12, 210, 56))]
        controls = (("m_prev", "Prev"), ("m_play", "Play/Pause"), ("m_next", "Next"),
                    ("m_vol_down", "Vol -"), ("m_vol_up", "Vol +"), ("m_mute", "Mute"))
        bw, gap = 150, 14
        x = (self.width - (len(controls) * bw + (len(controls) - 1) * gap)) // 2
        for bid, label in controls:
            buttons.append(Button(bid, label, (x, 150, bw, 90)))
            x += bw + gap
        return buttons

    def _layout_gestures(self) -> List[Button]:
        return [
            Button("back", "Back", (12, 12, 110, 56)),
            Button("record", "Record", (132, 12, 150, 56)),
            Button("action", "Action", (292, 12, 330, 56)),
            Button("delete", "Delete", (632, 12, 120, 56)),
        ]

    def _layout_camera(self) -> List[Button]:
        return [
            Button("back", "Back", (12, 12, 110, 56)),
            Button("capture", "Capture", (132, 12, 140, 56)),
        ]

    def _layout_canvas(self) -> List[Button]:
        buttons = []
        x = 12
        for bid, label in (("back", "Back"), ("undo", "Undo"), ("redo", "Redo"), ("clear", "Clear"), ("save", "Save"), ("identify", "Identify")):
            buttons.append(Button(bid, label, (x, 12, 110, 56)))
            x += 120
        for bid, label in (("size-", "-"), ("size+", "+")):
            buttons.append(Button(bid, label, (x + 4, 12, 56, 56)))
            x += 64
        sw = 56
        x = self.width - 12 - len(SWATCHES) * (sw + 8) + 8
        for name in SWATCHES:
            buttons.append(Button(f"color:{name}", name, (x, 12, sw, sw)))
            x += sw + 8
        return buttons

    # ------------------------------------------------------------ helpers

    def _primary_hand(self, hands: List[HandState]) -> Optional[HandState]:
        """The hand that drives the cursor. Keeps following the same hand while it
        stays visible (so a second hand does not steal the cursor), and prefers
        the user's chosen hand when it appears."""
        if not hands:
            self._primary_id = None
            return None
        pref = self.settings.dominant_hand
        preferred = [h for h in hands if pref != "any" and h.handedness.lower() == pref]
        pool = preferred or hands
        current = next((h for h in hands if h.hand_id == self._primary_id), None)
        if current is not None and any(current is h for h in pool):
            return current
        best = max(pool, key=lambda h: h.confidence)
        self._primary_id = best.hand_id
        return best

    def _cue(self, name: str) -> None:
        self.sound.play(name)

    def _to_px(self, point) -> Tuple[int, int]:
        return (
            int(min(max(point[0], 0.0), 1.0) * (self.width - 1)),
            int(min(max(point[1], 0.0), 1.0) * (self.height - 1)),
        )

    def _toast_msg(self, text: str, now: float, seconds: float = 2.0) -> None:
        self._toast = (text, now + seconds)

    def _icon(self, name: str, size: int = 110):
        if name not in self._icons:
            icon = cv2.imread(os.path.join(HERE, "assets", name), cv2.IMREAD_UNCHANGED)
            if icon is not None:
                icon = cv2.resize(icon, (size, size))
                if icon.ndim == 3 and icon.shape[2] == 3:
                    icon = cv2.cvtColor(icon, cv2.COLOR_BGR2BGRA)
            if icon is None and name == "media_icon.png":
                icon = self._make_media_icon(size)
            self._icons[name] = icon
        return self._icons[name]

    @staticmethod
    def _make_media_icon(size: int):
        """A play-and-pause glyph, drawn here because there is no asset file for it."""
        icon = np.zeros((size, size, 4), np.uint8)
        s = size / 110.0
        tri = np.array([[22, 25], [22, 85], [66, 55]], np.float32) * s
        cv2.fillPoly(icon, [tri.astype(np.int32)], (255, 255, 255, 255), cv2.LINE_AA)
        for x in (74, 90):
            cv2.rectangle(icon, (int(x * s), int(28 * s)), (int((x + 8) * s), int(82 * s)), (255, 255, 255, 255), -1)
        return icon

    @staticmethod
    def _blit(frame, icon, x: int, y: int) -> None:
        if icon is None:
            return
        h, w = icon.shape[:2]
        if x < 0 or y < 0 or y + h > frame.shape[0] or x + w > frame.shape[1]:
            return
        alpha = icon[:, :, 3:4].astype(np.float32) / 255.0
        region = frame[y : y + h, x : x + w].astype(np.float32)
        frame[y : y + h, x : x + w] = (alpha * icon[:, :, :3] + (1 - alpha) * region).astype(np.uint8)

    # ------------------------------------------------------------ modes

    def open_mode(self, mode: str) -> None:
        if mode == self.mode:
            return
        if self.mode == CANVAS:
            self._end_stroke()
            self._erasing = False
            self._palm_since = None
            self._eraser_pos = None
            self.canvas.pause()
        self.mode = mode
        if mode == CAMERA:
            self.camera.on_enter()
        if mode == MEDIA:
            self.media.on_enter()
        if mode == GESTURES:
            self.recorder.cancel()
            self._selected = None
        self.selector.reset()
        self.brush.reset()
        if mode == CANVAS:
            if self.canvas.state.name in ("IDLE", "STOPPED", "ERROR"):
                self.canvas.start()
            else:
                self.canvas.resume()

    def _close_legacy(self, mode: str) -> None:
        self.legacy[mode].close()

    def _back_to_menu(self) -> None:
        if self.mode in self.legacy:
            self._close_legacy(self.mode)
        self._cue("back")
        self.open_mode(MENU)

    def _end_stroke(self) -> None:
        if self._was_drawing:
            self.canvas.end_stroke()
            self._was_drawing = False

    # ------------------------------------------------------------ main step

    def step(self, frame: np.ndarray, hands: List[HandState], now: Optional[float] = None):
        """Advance the app by one frame and return the image to display."""
        now = time.time() if now is None else now
        self._last_now = now
        hand = self._primary_hand(hands)
        self._ui_hand = hand

        pinching = self.pinch.update(hand.landmarks if hand else None)
        cursor = None
        if hand:
            cursor = self.cursor.update(*self._to_px(self.area.apply(*hand.landmarks[INDEX_TIP][:2])), now)
        else:
            self.cursor.reset()

        events = self.engine.detect_gestures(hands)

        if self.tutorial is not None and self.mode == MENU:
            self.tutorial.update(hand is not None, cursor, pinching, now, self._tutorial_box())
            if self.tutorial.finished and not self._tutorial_saved:
                self.settings.set("tutorial_done", True)
                self._tutorial_saved = True
                self._cue("ok")
            if not self.tutorial.active:
                self.tutorial = None

        self._ui = None
        if self.mode == MENU:
            frame = self._step_menu(frame, cursor, pinching, now)
        elif self.mode == CANVAS:
            frame = self._step_canvas(frame, hand, cursor, pinching, events, now)
        elif self.mode == CAMERA:
            frame = self._step_camera(frame, hand, cursor, pinching, now)
        elif self.mode == CALIBRATE:
            frame = self._step_calibrate(frame, hand, cursor, pinching, now)
        elif self.mode == MEDIA:
            frame = self._step_media(frame, hand, cursor, pinching, events, now)
        elif self.mode == GESTURES:
            frame = self._step_gestures(frame, hand, cursor, pinching, now)
        else:
            frame = self._step_legacy(frame, hand, now)

        # hand skeleton first, then the cursor on top of it
        if self.show_skeleton:
            for h in hands:
                draw_hand_skeleton(frame, h.landmarks)
        if self._ui and self._ui[0] is not None:
            cur, ui_hand, ui_pinch, ui_result, ui_drawing = self._ui
            draw_cursor(
                frame, cur, ui_hand.confidence if ui_hand else 0.0, ui_pinch,
                drawing=ui_drawing, hold_progress=ui_result.progress,
            )
        if self.idle:
            text = "Idle - show your hand to wake"
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
            x = self.width - size[0] - 16
            cv2.rectangle(frame, (x - 8, 48), (x + size[0] + 8, 76), (30, 30, 30), -1)
            cv2.putText(frame, text, (x, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)
        return frame

    def _step_menu(self, frame, cursor, pinching, now):
        # live camera feed with the old dark header band
        gradient = np.linspace(60, 42, 120).astype(np.uint8)[:, None, None]
        frame[:120] = gradient
        title = APP_TITLE
        font = cv2.FONT_HERSHEY_DUPLEX
        size = cv2.getTextSize(title, font, 1.2, 2)[0]
        tx = (self.width - size[0]) // 2
        cv2.putText(frame, title, (tx + 2, 52), font, 1.2, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, title, (tx, 50), font, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        sub = "Point and hover to activate modules"
        ss = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
        cv2.putText(frame, sub, ((self.width - ss[0]) // 2, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

        tut = self.tutorial
        if tut is not None and tut.blocks_menu:
            result = SelectorResult()  # the tutorial must not open real modes
        elif self.help_open:
            result = self.selector.update([self.help_close], cursor, pinching, now)
        else:
            result = self.selector.update(self.menu_buttons + self.footer_buttons, cursor, pinching, now)
        icons = {CANVAS: "paint_icon.png", CAMERA: "camera_icon.png", VOICE: "mic_icon.png", MEDIA: "media_icon.png"}
        for b in self.menu_buttons:
            self._draw_menu_item(frame, b, result, self._icon(icons[b.id], 120))
        for b in self.footer_buttons:
            self._draw_button(frame, b, result)

        if result.hovered and result.progress > 0 and not self.help_open:
            self._draw_progress_bar(frame, result.progress)

        hand = self._ui_hand
        if hand is not None:
            gesture = "pinch" if pinching else hand.pose.value
            draw_info_panel(frame, gesture, hand.confidence, hand.handedness)
        cv2.putText(frame, "Q quit  |  ? help", (self.width - 190, self.height - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, MUTED, 1, cv2.LINE_AA)

        if tut is not None:
            self._draw_tutorial(frame, tut, now)
        if self.help_open:
            self._draw_help(frame, result)
        if result.activated:
            self._menu_action(result.activated)
        self._ui = (cursor, hand, pinching, result, False)
        return frame

    def _menu_action(self, action: str) -> None:
        if action in (CANVAS, CAMERA, VOICE, MEDIA):
            self._cue("select")
            self.open_mode(action)
        elif action == "help":
            self._cue("click")
            self.help_open = True
        elif action == "help_close":
            self._cue("back")
            self.help_open = False
        elif action == "calibrate":
            self._cue("click")
            self._enter_calibration()

    def _draw_menu_item(self, frame, b: Button, result, icon) -> None:
        x, y, w, h = b.rect
        cx, cy = x + w // 2, y + 80
        if result.hovered == b.id:
            cv2.circle(frame, (cx, cy), 80, (0, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 70, (80, 80, 80), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 70, (120, 120, 120), 2, cv2.LINE_AA)
        self._blit(frame, icon, cx - 60, cy - 60)
        size = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        lx, ly = cx - size[0] // 2, cy + 120
        cv2.rectangle(frame, (lx - 10, ly - 25), (lx + size[0] + 10, ly + 5), (50, 50, 50), -1)
        cv2.rectangle(frame, (lx - 10, ly - 25), (lx + size[0] + 10, ly + 5), (100, 100, 100), 1)
        cv2.putText(frame, b.label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_progress_bar(self, frame, progress: float) -> None:
        bw, bh = 300, 20
        bx, by = (self.width - bw) // 2, self.height - 80
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (60, 60, 60), -1)
        fill = int(bw * progress)
        if fill > 0:
            t = np.linspace(0.0, 1.0, fill)
            bar = np.zeros((bh, fill, 3), dtype=np.uint8)
            bar[:, :, 0] = (100 * t).astype(np.uint8)
            bar[:, :, 1] = 255
            bar[:, :, 2] = (50 * t).astype(np.uint8)
            frame[by : by + bh, bx : bx + fill] = bar
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (120, 120, 120), 2)
        text = f"Activating... {int(progress * 100)}%"
        ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
        cv2.putText(frame, text, ((self.width - ts[0]) // 2, by - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    def _step_canvas(self, frame, hand, cursor, pinching, events, now):
        # camera feed, dimmed, with strokes composited on top
        base = cv2.convertScaleAbs(frame, alpha=0.45)

        result = self.selector.update(self.canvas_buttons, cursor, pinching, now)
        over_button = result.hovered is not None

        # draw only while pinching away from the toolbar
        drawing = bool(hand) and pinching and not over_button
        if drawing:
            tx, ty = hand.landmarks[THUMB_TIP][:2]
            ix, iy = hand.landmarks[INDEX_TIP][:2]
            px, py = self.brush.update(*self._to_px(self.area.apply((tx + ix) / 2, (ty + iy) / 2)), now)
            self.canvas.handle_gesture(
                "pinch", (px / (self.width - 1), py / (self.height - 1)), {}
            )
            self._was_drawing = True
            self._ink_dirty = True
        else:
            self._end_stroke()
            self.brush.reset()
            if not pinching and not self._erasing:
                for e in events:
                    if e.gesture_type.value == "swipe_left":
                        self.canvas.cycle_color(-1)
                    elif e.gesture_type.value == "swipe_right":
                        self.canvas.cycle_color(1)

        self._update_eraser(hand, pinching, over_button, now)

        if result.activated:
            self._run_canvas_action(result.activated, now)

        # Re-composite the strokes only when they changed (drawing, undo, clear):
        # merging layers and building the mask is the costly part of this screen.
        if self._ink_dirty or self._ink is None:
            self._ink = self.canvas.canvas.merge_layers()
            gray = cv2.cvtColor(self._ink, cv2.COLOR_BGR2GRAY)
            _, self._ink_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)
            self._ink_dirty = False
        cv2.copyTo(self._ink, self._ink_mask, base)
        frame = base
        if self._eraser_pos is not None:  # eraser preview ring
            cv2.circle(frame, self._eraser_pos, ERASER_RADIUS, (255, 255, 255), 3 if self._erasing else 1, cv2.LINE_AA)

        for b in self.canvas_buttons:
            self._draw_button(frame, b, result)
        self._ui = (cursor, hand, pinching, result, drawing)
        self._draw_hint(frame, "Pinch to draw | open palm to erase | swipe to change colour")
        self._draw_canvas_status(frame)
        self._draw_toast(frame, now)
        return frame

    def _draw_canvas_status(self, frame) -> None:
        c = self.canvas
        text = (f"Pen size {c.current_tool.size}   Undo {len(c.canvas.history)}   "
                f"Redo {len(c.canvas.redo_history)}")
        cv2.putText(frame, text, (14, self.height - 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, MUTED, 1, cv2.LINE_AA)

    def _run_canvas_action(self, action: str, now: float) -> None:
        if action in ("undo", "redo", "clear"):
            self._ink_dirty = True
        if action != "back":
            self._cue("ok" if action == "save" else "click")
        if action == "back":
            self._back_to_menu()
        elif action == "undo":
            self._toast_msg("Undone" if self.canvas.undo() else "Nothing to undo", now)
        elif action == "redo":
            self._toast_msg("Redone" if self.canvas.redo() else "Nothing to redo", now)
        elif action in ("size-", "size+"):
            self.canvas.set_brush_size(self.canvas.current_tool.size + (2 if action == "size+" else -2))
            self._toast_msg(f"Pen size {self.canvas.current_tool.size}", now)
        elif action == "clear":
            self.canvas.clear_canvas()
            self._toast_msg("Cleared (Undo brings it back)", now)
        elif action == "identify":
            self._identify(now)
        elif action == "save":
            os.makedirs(self.save_dir, exist_ok=True)
            path = os.path.join(
                self.save_dir, f"canvas_{datetime.now():%Y%m%d_%H%M%S}.png"
            )
            ok = self.canvas.save_canvas(path)
            self._toast_msg(f"Saved {os.path.basename(path)}" if ok else "Save failed", now, 3.0)
        elif action.startswith("color:"):
            self.canvas.set_color(action.split(":", 1)[1])

    def _step_camera(self, frame, hand, cursor, pinching, now):
        clean = frame.copy()  # photos are saved from this, without any overlay
        result = self.selector.update(self.camera_buttons, cursor, pinching, now)
        note = self.camera.update(clean, hand, now)
        if note:
            self._toast_msg(note, now, 2.5)
            self._cue("shutter" if note.startswith("Saved") else "click")
        if self.camera.counting_down:  # one tick per countdown second
            tick = math.ceil(self.camera.countdown_end - now)
            if tick != self._last_tick:
                self._last_tick = tick
                self._cue("tick")
        else:
            self._last_tick = None
        if result.activated == "back":
            self._back_to_menu()
        elif result.activated == "capture":
            self._cue("click")
            self.camera.start_countdown(now)

        self.camera.draw(frame, now)
        for b in self.camera_buttons:
            self._draw_button(frame, b, result)
        self._draw_toast(frame, now)
        self._ui = (cursor, hand, pinching, result, False)
        return frame

    def _identify(self, now: float) -> None:
        """Guess what is drawn: instantly on-device, then ask Gemini when the
        on-device guess is not confident (if an API key is set)."""
        strokes = self.canvas.canvas.merge_layers()
        name, conf = detect_shape(strokes)
        if name == "empty":
            self._toast_msg("Draw something first", now)
            return
        self._toast_msg(f"Looks like: {name.replace('_', ' ')} ({conf:.0%})", now, 4.0)
        if conf >= 0.7 or self._ai_busy:
            return
        if not self._analyzer_tried:
            self._analyzer_tried = True
            try:
                from ai_drawing_analyzer import AIDrawingAnalyzer

                self._analyzer = AIDrawingAnalyzer()
            except Exception as e:
                print(f"AI analyzer unavailable: {e}")
        if not self._analyzer or not self._analyzer.available:
            return

        picture = np.full_like(strokes, 255)  # ink on white reads better for the model
        mask = strokes.any(axis=2)
        picture[mask] = strokes[mask]
        self._ai_busy = True

        def ask():
            try:
                answer = self._analyzer.quick_identify(picture)
                self._toast = (f"AI: {answer}", self._last_now + 5.0)
            finally:
                self._ai_busy = False

        threading.Thread(target=ask, daemon=True).start()

    def _step_legacy(self, frame, hand, now):
        try:
            frame, should_exit = self.legacy[self.mode].run(
                frame, hand, (self.width, self.height)
            )
        except Exception as e:
            print(f"{self.mode} mode error: {e}")
            should_exit = True
        if should_exit:
            self._back_to_menu()
        return frame

    # ------------------------------------------------------------ eraser

    def _update_eraser(self, hand, pinching: bool, over_button: bool, now: float) -> None:
        """An open palm (held briefly) rubs out ink under the palm."""
        palm = (hand is not None and hand.pose == HandPose.OPEN_PALM
                and not pinching and not over_button)
        if not palm:
            self._palm_since = None
            self._erasing = False
            self._eraser_pos = None
            self.eraser.reset()
            return
        if self._palm_since is None:
            self._palm_since = now
        pos = self.eraser.update(*self._to_px(self.area.apply(*hand.landmarks[9][:2])), now)
        self._eraser_pos = pos
        if now - self._palm_since >= 0.25:
            if not self._erasing:
                self.canvas.begin_erase()
                self._erasing = True
            self.canvas.erase(pos, ERASER_RADIUS)
            self._ink_dirty = True

    # ------------------------------------------------------------ media mode

    def _step_media(self, frame, hand, cursor, pinching, events, now):
        base = cv2.convertScaleAbs(frame, alpha=0.5)
        result = self.selector.update(self.media_buttons, cursor, pinching, now)

        pinch_v = None
        if hand is not None:
            ty = hand.landmarks[THUMB_TIP][1]
            iy = hand.landmarks[INDEX_TIP][1]
            pinch_v = self.area.apply(0.5, (ty + iy) / 2)[1]
        note = self.media.update(hand, events, pinching, result.hovered is not None, pinch_v, now)
        if note:
            self._toast_msg(note, now, 2.0)
            self._cue("click")

        if result.activated:
            self._media_button(result.activated, now)

        for b in self.media_buttons:
            self._draw_button(base, b, result)
        self.media.draw(base, now)
        self._draw_hint(base, "Swipe = next / previous | open palm = play / pause | pinch and move up / down = volume")
        if not self.actions.available:
            cv2.putText(base, "Media control is not available on this machine", (14, self.height - 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
        self._draw_toast(base, now)
        self._ui = (cursor, hand, pinching, result, False)
        return base

    def _media_button(self, action: str, now: float) -> None:
        if action == "back":
            self._back_to_menu()
            return
        if action == "gestures":
            self._cue("select")
            self.open_mode(GESTURES)
            return
        mapping = {"m_prev": "prev_track", "m_play": "play_pause", "m_next": "next_track",
                   "m_vol_down": "volume_down", "m_vol_up": "volume_up", "m_mute": "mute"}
        if action in mapping:
            self._cue("click")
            self._toast_msg(self.actions.run(mapping[action]) or "", now, 2.0)

    # ------------------------------------------------------------ personal gestures screen

    def _gesture_rows(self) -> List[Button]:
        rows = []
        for i, g in enumerate(self.library.gestures[:8]):
            rows.append(Button(f"g:{g.name}", g.name, (40, 110 + i * 58, 400, 50)))
        return rows

    def _step_gestures(self, frame, hand, cursor, pinching, now):
        base = cv2.convertScaleAbs(frame, alpha=0.5)
        rec = self.recorder
        rows = self._gesture_rows()

        rec.update(hand, now)
        if rec.state == Recorder.DONE:
            self._finish_recording(now)
        elif rec.state == Recorder.FAILED:
            self._toast_msg(rec.message, now, 3.5)
            self._cue("back")
            rec.cancel()

        if rec.active:
            buttons = self.cancel_buttons
        else:
            buttons = self.gesture_buttons + rows
        result = self.selector.update(buttons, cursor, pinching, now)
        if result.activated:
            self._gestures_action(result.activated, now)
            rows = self._gesture_rows()  # the action may have added or deleted a gesture

        seen = None
        if hand is not None and not rec.active and self.library.gestures:
            seen = self.library.classify(extract_features(hand.landmarks, hand.handedness))

        self._draw_gestures_screen(base, rows, rec.active, result, seen, now)
        self._ui = (cursor, hand, pinching, result, False)
        return base

    def _finish_recording(self, now: float) -> None:
        rec = self.recorder
        samples = rec.samples
        rec.cancel()
        similar = self.library.closest_other(samples)
        gesture = self.library.add(samples)
        if gesture is None:
            self._toast_msg("Could not save the gesture", now, 3.0)
            return
        self._selected = gesture.name
        self._cue("ok")
        msg = f"Saved {gesture.name}. Press Action to choose what it does."
        if similar and similar[1] < self.library.threshold:
            msg = f"Saved, but it looks like {similar[0]}. Pick a clearly different pose."
        self._toast_msg(msg, now, 4.0)

    def _gestures_action(self, action: str, now: float) -> None:
        if action == "back":
            self._cue("back")
            self.open_mode(MEDIA)
        elif action == "cancel":
            self.recorder.cancel()
            self._toast_msg("Recording cancelled", now)
        elif action == "record":
            if len(self.library.gestures) >= MAX_GESTURES:
                self._toast_msg("Gesture limit reached. Delete one first.", now, 3.0)
            else:
                self._cue("click")
                self.recorder.start(now)
        elif action == "action":
            gesture = self.library.get(self._selected) if self._selected else None
            if gesture is None:
                self._toast_msg("Select a gesture first", now)
            else:
                self._cue("click")
                self.library.set_action(gesture.name, next_action(gesture.action))
        elif action == "delete":
            name, until = self._delete_confirm
            if self._selected is None:
                self._toast_msg("Select a gesture first", now)
            elif name == self._selected and now < until:
                self.library.delete(self._selected)
                self._toast_msg(f"Deleted {self._selected}", now)
                self._cue("back")
                self._selected, self._delete_confirm = None, (None, 0.0)
            else:
                self._delete_confirm = (self._selected, now + 4.0)
                self._toast_msg("Hold Delete again to confirm", now, 3.0)
        elif action.startswith("g:"):
            self._cue("click")
            self._selected = action[2:]
            self._delete_confirm = (None, 0.0)

    def _draw_gestures_screen(self, frame, rows, recording: bool, result, seen, now: float) -> None:
        rec = self.recorder
        selected = self.library.get(self._selected) if self._selected else None
        for b in self.gesture_buttons:
            label = b.label
            if b.id == "action":
                label = f"Action: {ACTIONS[selected.action]}" if selected else "Action"
            self._draw_button(frame, Button(b.id, label, b.rect), result)
        if not self.library.gestures:
            cv2.putText(frame, "No personal gestures yet. Press Record, then hold a pose you like.",
                        (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, MUTED, 1, cv2.LINE_AA)
        for row in rows:
            g = self.library.get(row.label)
            if g is None:
                continue
            x, y, w, h = row.rect
            chosen = row.label == self._selected
            cv2.rectangle(frame, (x, y), (x + w, y + h), (70, 55, 40) if chosen else PANEL, -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h),
                          ACCENT if (chosen or result.hovered == row.id) else (100, 100, 100), 2)
            cv2.putText(frame, row.label, (x + 12, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT, 2, cv2.LINE_AA)
            cv2.putText(frame, ACTIONS[g.action], (x + 190, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255) if g.action != "none" else MUTED, 1, cv2.LINE_AA)
            if result.hovered == row.id and result.progress > 0:
                cv2.rectangle(frame, (x, y + h - 5), (x + int(w * result.progress), y + h), ACCENT, -1)
        if seen:
            cv2.putText(frame, f"Seen now: {seen[0]} ({seen[1]:.0%})", (500, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        elif self.library.gestures and not recording:
            cv2.putText(frame, "Show a gesture to test it", (500, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        MUTED, 1, cv2.LINE_AA)
        if recording:
            for b in self.cancel_buttons:
                self._draw_button(frame, b, result)
            if rec.state == Recorder.COUNTDOWN:
                n = str(max(1, math.ceil(rec.remaining(now))))
                size = cv2.getTextSize(n, cv2.FONT_HERSHEY_DUPLEX, 5, 7)[0]
                cv2.putText(frame, n, ((self.width - size[0]) // 2, 360), cv2.FONT_HERSHEY_DUPLEX, 5,
                            (255, 255, 255), 7, cv2.LINE_AA)
                text = "Get your pose ready"
            else:
                text = f"Recording... hold the pose ({len(rec.samples)} samples)"
            ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
            cv2.putText(frame, text, ((self.width - ts[0]) // 2, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 255), 2, cv2.LINE_AA)
        if not recording:
            self._draw_hint(frame, "Personal gestures only run in Media mode, and only the actions in the list")
        self._draw_toast(frame, now)

    # ------------------------------------------------------------ calibration

    def _enter_calibration(self) -> None:
        if self.mode != MENU:
            self._back_to_menu()
        self.help_open = False
        self.calibrator = Calibrator()
        self.open_mode(CALIBRATE)

    def _step_calibrate(self, frame, hand, cursor, pinching, now):
        base = cv2.convertScaleAbs(frame, alpha=0.5)
        cal = self.calibrator
        raw = tuple(hand.landmarks[INDEX_TIP][:2]) if hand else None  # unmapped fingertip
        if cal.update(raw, now):
            self._cue("select")

        result = self.selector.update(self.cancel_buttons, cursor, pinching, now)
        if result.activated == "cancel":
            self._toast_msg("Calibration cancelled", now)
            self._back_to_menu()
        elif cal.done:
            area = cal.result()
            if area is not None:
                self.area = area
                self.settings.set("active_area", list(area.as_tuple()))
                self._toast_msg("Calibration saved", now, 2.5)
                self._cue("ok")
                self.open_mode(MENU)
            else:
                self._toast_msg(cal.message, now, 4.0)
                self._cue("back")
                cal.restart()

        if self.mode == CALIBRATE:
            self._draw_calibration(base, raw, now)
            for b in self.cancel_buttons:
                self._draw_button(base, b, result)
            self._ui = (cursor, hand, pinching, result, False)
        self._draw_toast(base, now)
        return base

    def _draw_calibration(self, frame, raw, now: float) -> None:
        cal = self.calibrator
        pad = 44
        for i, (name, (fx, fy)) in enumerate(CORNERS):
            pos = (pad + int(fx * (self.width - 2 * pad)), pad + int(fy * (self.height - 2 * pad)))
            if i < cal.index:
                cv2.circle(frame, pos, 22, (0, 200, 0), -1, cv2.LINE_AA)
            elif i == cal.index:
                pulse = 26 + int(4 * math.sin(now * 6))
                cv2.circle(frame, pos, pulse, (0, 255, 255), 3, cv2.LINE_AA)
                if cal.progress(now) > 0:
                    cv2.ellipse(frame, pos, (34, 34), -90, 0, int(360 * cal.progress(now)),
                                ACCENT, 5, cv2.LINE_AA)
            else:
                cv2.circle(frame, pos, 22, (110, 110, 110), 2, cv2.LINE_AA)
        if cal.current:
            name = cal.current[0]
            lines = [
                f"Calibration {cal.index + 1}/4: reach toward the {name} corner",
                "Hold your fingertip still at the furthest point you can comfortably reach",
            ]
            for k, text in enumerate(lines):
                size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8 if k == 0 else 0.6, 2 if k == 0 else 1)[0]
                cv2.putText(frame, text, ((self.width - size[0]) // 2, self.height // 2 - 20 + 40 * k),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8 if k == 0 else 0.6, TEXT if k == 0 else MUTED,
                            2 if k == 0 else 1, cv2.LINE_AA)
        if raw is not None:  # where the camera actually sees the fingertip
            cv2.circle(frame, (int(raw[0] * self.width), int(raw[1] * self.height)), 7, (0, 0, 255), -1, cv2.LINE_AA)

    # ------------------------------------------------------------ tutorial and help

    def _tutorial_box(self) -> Tuple[int, int, int, int]:
        return (self.width // 2 - 110, 134, 220, 100)

    def _draw_tutorial(self, frame, tut: Tutorial, now: float) -> None:
        if tut.blocks_menu:
            x, y, w, h = self._tutorial_box()
            if tut.step == "move":
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 3)
                cv2.putText(frame, "Move here", (x + 48, y + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 255), 2, cv2.LINE_AA)
        panel_w = 760
        x0 = (self.width - panel_w) // 2
        y0 = 520
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + 84), (30, 30, 30), -1)
        cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + 84), ACCENT, 2)
        cv2.putText(frame, tut.message, (x0 + 20, y0 + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (255, 255, 255), 2, cv2.LINE_AA)
        if tut.blocks_menu:
            cv2.putText(frame, "Press S to skip", (x0 + 20, y0 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        MUTED, 1, cv2.LINE_AA)
            prog = tut.progress(now)
            if prog > 0:
                cv2.rectangle(frame, (x0 + 20, y0 + 76), (x0 + 20 + int((panel_w - 40) * prog), y0 + 80),
                              (0, 255, 0), -1)

    def _help_lines(self) -> List[Tuple[str, str]]:
        return [
            ("Move the cursor", "Point with your index finger"),
            ("Click / draw", "Pinch thumb and index finger"),
            ("Select a button", "Hold the cursor on it, or pinch"),
            ("Canvas: colour", "Swipe left or right"),
            ("Camera: photo", "Hold a peace sign"),
            ("Camera: continuous", "Thumbs up (on / off)"),
            ("Keys", "Q quit  H hand lines  F speed  M sound (" + ("on" if self.sound.enabled else "off") + ")"),
            ("", "L preferred hand (" + self.settings.dominant_hand + ")  C calibrate  T tutorial  ? help"),
        ]

    def _draw_help(self, frame, result) -> None:
        x0, y0, w, h = 170, 140, self.width - 340, self.height - 300
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + w, y0 + h), (25, 25, 25), -1)
        cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)
        cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), ACCENT, 2)
        cv2.putText(frame, "Gestures and keys", (x0 + 24, y0 + 46), cv2.FONT_HERSHEY_DUPLEX, 1.0,
                    (255, 255, 255), 2, cv2.LINE_AA)
        for i, (label, text) in enumerate(self._help_lines()):
            y = y0 + 90 + i * 34
            cv2.putText(frame, label, (x0 + 24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ACCENT, 1, cv2.LINE_AA)
            cv2.putText(frame, text, (x0 + 280, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT, 1, cv2.LINE_AA)
        self._draw_button(frame, self.help_close, result)

    # ------------------------------------------------------------ keyboard

    def handle_key(self, key: int) -> None:
        """Keys that main.py passes on (q / Esc / f are handled there)."""
        if key < 0 or key > 255:
            return
        ch = chr(key).lower()
        now = self._last_now
        if ch == "h":
            self.show_skeleton = not self.show_skeleton
        elif ch == "l":
            nxt = HANDS[(HANDS.index(self.settings.dominant_hand) + 1) % len(HANDS)]
            self.settings.set("dominant_hand", nxt)
            self._toast_msg(f"Preferred hand: {nxt}", now)
        elif ch == "m":
            enabled = not self.sound.enabled
            self.sound.enabled = enabled
            self.settings.set("sound", enabled)
            self._toast_msg("Sound on" if enabled else "Sound off", now)
        elif ch == "c":
            self._enter_calibration()
        elif ch in ("?", "/"):
            if self.mode == MENU:
                self.help_open = not self.help_open
        elif ch == "s":
            if self.tutorial is not None:
                self.tutorial.skip()
        elif ch == "t":
            if self.mode != MENU:
                self._back_to_menu()
            self.help_open = False
            self.tutorial = Tutorial()

    # ------------------------------------------------------------ drawing

    def _draw_button(self, frame, b: Button, result, icon=None) -> None:
        x, y, w, h = b.rect
        hovered = result.hovered == b.id
        is_swatch = b.id.startswith("color:")
        if is_swatch:
            color = self.canvas.color_picker.PALETTE[b.label]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
            selected = self.canvas.current_tool.color == color
            border = (255, 255, 255) if selected else (90, 90, 90)
            cv2.rectangle(frame, (x, y), (x + w, y + h), border, 3 if selected else 1)
        else:
            cv2.rectangle(frame, (x, y), (x + w, y + h), PANEL, -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), ACCENT if hovered else (100, 100, 100), 2)
            if icon is not None:
                self._blit(frame, icon, x + (w - icon.shape[1]) // 2, y + 20)
                ty = y + h - 22
            else:
                ty = y + h // 2 + 8
            size = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            cv2.putText(frame, b.label, (x + (w - size[0]) // 2, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT, 2, cv2.LINE_AA)
        if hovered and result.progress > 0:  # hold-to-select progress bar
            cv2.rectangle(frame, (x, y + h - 6), (x + int(w * result.progress), y + h), ACCENT, -1)

    def _draw_hint(self, frame, text: str) -> None:
        cv2.putText(frame, text, (14, self.height - 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, MUTED, 1, cv2.LINE_AA)

    def _draw_toast(self, frame, now: float) -> None:
        text, until = self._toast
        if text and now < until:
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
            x = (self.width - size[0]) // 2
            cv2.rectangle(frame, (x - 14, 90), (x + size[0] + 14, 90 + size[1] + 24), PANEL, -1)
            cv2.putText(frame, text, (x, 90 + size[1] + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT, 2, cv2.LINE_AA)

    # ------------------------------------------------------------ lifecycle

    def cleanup(self) -> None:
        self._end_stroke()
        for m in self.legacy.values():
            m.close()
        try:
            self.sound.close()
        except Exception:
            pass
        try:
            self.canvas.stop()
        except Exception as e:
            print(f"Canvas cleanup error: {e}")
