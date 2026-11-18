"""The application: orchestrates GestureApp screens, shared services, and tracking loop."""

import os
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from calibration import ActiveArea, Calibrator
from camera_mode import CameraMode
from canvas_module_enhanced import EnhancedCanvasModule
from gesture_engine import GestureEngine
from gesture_trainer import GestureLibrary, Recorder
from hand_overlay import draw_cursor, draw_hand_skeleton
from hand_tracker_enhanced import HandPose, HandState
from interaction import (
    Button,
    CursorSmoother,
    DwellSelector,
    INDEX_TIP,
    PinchDetector,
    SelectorResult,
)
from media_actions import MediaActions
from media_mode import MediaMode
from module_manager import ModuleManager
from hud_window import HudWindow
from voice_bridge import (
    COMMAND_SCREENS,
    AppCommand,
    VoiceBridge,
    parse_command,
)
from screens import (
    AIR_MOUSE,
    CALIBRATE,
    CAMERA,
    CANVAS,
    GAME,
    GESTURES,
    MEDIA,
    MENU,
    PRESENTER,
    VOICE,
    CalibrateScreen,
    CameraScreen,
    CanvasScreen,
    FrameContext,
    GesturesScreen,
    MediaScreen,
    MenuScreen,
    Screen,
    VoiceScreen,
    create_screens,
)
from settings import HANDS, Settings
from sounds import SoundPlayer
from tutorial import Tutorial
import ui_widgets

HERE = os.path.dirname(os.path.abspath(__file__))

# Re-export mode constants for backward compatibility
MENU, CANVAS, CAMERA, VOICE, CALIBRATE = MENU, CANVAS, CAMERA, VOICE, CALIBRATE
MEDIA, GESTURES, AIR_MOUSE, PRESENTER, GAME = MEDIA, GESTURES, AIR_MOUSE, PRESENTER, GAME
ERASER_RADIUS = 48


class LegacyModule:
    """Wraps a generation-1 mode (Camera, Voice) that exposes
    run(img, landmark_list[, size]) -> (img, should_exit). It is created only
    when the mode is first opened and thrown away when it exits."""

    def __init__(self, factory, wants_size: bool):
        self._factory = factory
        self._wants_size = wants_size
        self.instance = None

    def run(self, img, hand: Optional[HandState], size: Tuple[int, int], area=None):
        if self.instance is None:
            self.instance = self._factory()
        if hand and area is not None:
            lm_list = [[i, *area.apply(p[0], p[1])] for i, p in enumerate(hand.landmarks)]
        elif hand:
            lm_list = [[i, p[0], p[1]] for i, p in enumerate(hand.landmarks)]
        else:
            lm_list = []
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
        voice_bridge: Optional[VoiceBridge] = None,
    ):
        self.width, self.height = width, height
        self.save_dir = save_dir or os.path.join(HERE, "album")
        self.mode = MENU
        self.quit_requested = False

        self.voice_bridge = voice_bridge if voice_bridge is not None else VoiceBridge()
        self._rock_since: Optional[float] = None
        self._rock_armed = True

        self.settings = settings if settings is not None else Settings.load()
        self.area = ActiveArea(self.settings.active_area)
        self.sound = sound if sound is not None else SoundPlayer(self.settings.sound)
        self.tutorial: Optional[Tutorial] = None if self.settings.tutorial_done else Tutorial()
        self._tutorial_saved = self.settings.tutorial_done
        self.calibrator = Calibrator()
        self.help_open = False
        self.hud = HudWindow("Gesture Control")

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
        self._analyzer = analyzer
        self._analyzer_tried = analyzer is not None
        self._ai_busy = False
        self._last_now = 0.0
        self._ink = None
        self._ink_mask = None
        self._ink_dirty = True
        self._icons = {}
        self.show_skeleton = True
        self.show_debug = False
        self.idle = False  # set by main.py while hand tracking is paused
        self._ui_hand = None
        self._ui = None  # (cursor, hand, pinching, result, drawing) for this frame
        self._toast: Tuple[str, float] = ("", 0.0)

        # Screens registry
        self.screens: Dict[str, Screen] = create_screens(self)

    @property
    def hud_mode_active(self) -> bool:
        return self.mode in (AIR_MOUSE, PRESENTER) and hasattr(self, "hud") and self.hud.active

    def stop_hud_mode(self) -> None:
        if self.hud_mode_active:
            self._back_to_menu()

    # ------------------------------------------------------------ compatibility properties

    @property
    def menu_buttons(self) -> List[Button]:
        screen: MenuScreen = self.screens[MENU]
        return screen.menu_buttons

    @property
    def footer_buttons(self) -> List[Button]:
        screen: MenuScreen = self.screens[MENU]
        return screen.footer_buttons

    @property
    def help_close(self) -> Button:
        screen: MenuScreen = self.screens[MENU]
        return screen.help_close

    @property
    def camera_buttons(self) -> List[Button]:
        screen: CameraScreen = self.screens[CAMERA]
        return screen.camera_buttons

    @property
    def canvas_buttons(self) -> List[Button]:
        screen: CanvasScreen = self.screens[CANVAS]
        return screen.canvas_buttons

    @property
    def media_buttons(self) -> List[Button]:
        screen: MediaScreen = self.screens[MEDIA]
        return screen.media_buttons

    @property
    def gesture_buttons(self) -> List[Button]:
        screen: GesturesScreen = self.screens[GESTURES]
        return screen.gesture_buttons

    @property
    def cancel_buttons(self) -> List[Button]:
        screen: CalibrateScreen = self.screens[CALIBRATE]
        return screen.cancel_buttons

    def _tutorial_box(self) -> Tuple[int, int, int, int]:
        screen: MenuScreen = self.screens[MENU]
        return screen._tutorial_box()

    def _help_lines(self) -> List[Tuple[str, str]]:
        screen: MenuScreen = self.screens[MENU]
        return screen._help_lines()

    def _gesture_rows(self) -> List[Button]:
        screen: GesturesScreen = self.screens[GESTURES]
        return screen._gesture_rows()

    def _identify(self, now: float) -> None:
        screen: CanvasScreen = self.screens[CANVAS]
        screen._identify(now)

    def _end_stroke(self) -> None:
        screen: CanvasScreen = self.screens[CANVAS]
        screen._end_stroke()

    # ------------------------------------------------------------ helpers

    def _primary_hand(self, hands: List[HandState]) -> Optional[HandState]:
        """The hand that drives cursor. Keeps following same hand while visible."""
        if not hands:
            self._primary_id = None
            return None
        pref = (getattr(self.settings, "dominant_hand", "Right") or "Right").lower()
        preferred = [h for h in hands if pref != "any" and (getattr(h, "handedness", "") or "").lower() == pref]
        pool = preferred or hands
        current = next((h for h in hands if h.hand_id == self._primary_id), None)
        if current is not None and any(current is h for h in pool):
            return current
        best = max(pool, key=lambda h: getattr(h, "confidence", 0.0))
        self._primary_id = best.hand_id
        return best

    def _cue(self, name: str) -> None:
        self.sound.play(name)

    def _to_px(self, point) -> Tuple[int, int]:
        return (
            int(min(max(point[0], 0.0), 1.0) * (self.width - 1)),
            int(min(max(point[1], 0.0), 1.0) * (self.height - 1)),
        )

    def _toast_msg(self, text: str, now: float, seconds: float = 2.0, duration: Optional[float] = None) -> None:
        sec = duration if duration is not None else seconds
        self._toast = (text, now + sec)

    def _icon(self, name: str, size: int = 110):
        return ui_widgets.get_icon(name, size, self._icons)

    @staticmethod
    def _make_media_icon(size: int):
        return ui_widgets.make_media_icon(size)

    @staticmethod
    def _blit(frame, icon, x: int, y: int) -> None:
        ui_widgets.blit(frame, icon, x, y)

    def _draw_button(self, frame, b: Button, result: SelectorResult, icon=None) -> None:
        ui_widgets.draw_button(frame, b, result, icon=icon, canvas=self.canvas)

    def _draw_hint(self, frame, text: str) -> None:
        ui_widgets.draw_hint(frame, text, self.height)

    def _draw_toast(self, frame, now: float) -> None:
        ui_widgets.draw_toast(frame, self._toast, now, self.width)

    def _draw_progress_bar(self, frame, progress: float) -> None:
        ui_widgets.draw_progress_bar(frame, progress, self.width, self.height)

    # ------------------------------------------------------------ modes

    def open_mode(self, mode: str) -> None:
        if mode == self.mode:
            return
        if mode == VOICE:
            self.voice_bridge.cancel()
        if self.mode in self.screens:
            self.screens[self.mode].on_leave()
        self.mode = mode
        self.selector.reset()
        self.brush.reset()
        if mode in self.screens:
            self.screens[mode].on_enter()

    def _trigger_push_to_talk(self, now: float) -> None:
        if self.mode == VOICE:
            self._toast_msg("Voice screen owns the microphone", now, duration=2.0)
            return
        ok, reason = self.voice_bridge.start_listening(now, self.mode)
        if ok:
            self._cue("listen_on")
        else:
            self._toast_msg(reason or "Mic not available", now, duration=2.0)

    def run_app_command(self, cmd: AppCommand, now: float) -> bool:
        allowed = COMMAND_SCREENS.get(cmd.name, ["any"])
        if "any" not in allowed and self.mode not in allowed:
            friendly = allowed[0].capitalize()
            self._toast_msg(f"That only works on the {friendly} screen", now, duration=2.5)
            return False

        if cmd.name == "go_to":
            target = cmd.args.get("mode")
            if target in self.screens or target in self.legacy:
                self.open_mode(target)
                self._cue("ok")
                return True
            return False

        if cmd.name == "back":
            self._cue("back")
            self._back_to_menu()
            return True

        if cmd.name == "help":
            self._cue("click")
            self.help_open = True
            return True

        if cmd.name == "canvas_undo":
            self.canvas.undo()
            self._ink_dirty = True
            self._cue("click")
            return True

        if cmd.name == "canvas_redo":
            if hasattr(self.canvas, "redo"):
                self.canvas.redo()
                self._ink_dirty = True
                self._cue("click")
                return True
            return False

        if cmd.name == "canvas_clear":
            self.canvas.clear_canvas()
            self._ink_dirty = True
            self._cue("click")
            return True

        if cmd.name == "canvas_save":
            os.makedirs(self.save_dir, exist_ok=True)
            path = os.path.join(self.save_dir, f"canvas_{datetime.now():%Y%m%d_%H%M%S}.png")
            ok = self.canvas.save_canvas(path)
            self._toast_msg(f"Saved {os.path.basename(path)}" if ok else "Save failed", now, 3.0)
            self._cue("ok" if ok else "click")
            return bool(ok)

        if cmd.name == "canvas_identify":
            if CANVAS in self.screens:
                self.screens[CANVAS]._identify(now)
                return True
            return False

        if cmd.name == "canvas_color":
            col = cmd.args.get("color")
            if col:
                self.canvas.set_color(col)
                self._cue("click")
                return True
            return False

        if cmd.name == "canvas_size":
            if "size" in cmd.args:
                s = cmd.args["size"]
                self.canvas.current_tool.size = s
                self._toast_msg(f"Pen size {s}", now)
                self._cue("click")
                return True
            if "delta" in cmd.args:
                cur = getattr(self.canvas.current_tool, "size", 4)
                new_s = max(1, min(50, cur + cmd.args["delta"]))
                self.canvas.current_tool.size = new_s
                self._toast_msg(f"Pen size {new_s}", now)
                self._cue("click")
                return True
            return False

        if cmd.name == "camera_capture":
            if CAMERA in self.screens:
                self.camera.start_countdown(now)
                self._cue("click")
                return True
            return False

        if cmd.name == "camera_continuous":
            st = cmd.args.get("state", "toggle")
            cam = self.camera
            if st == "on":
                cam.continuous = True
            elif st == "off":
                cam.continuous = False
            else:
                cam.continuous = not cam.continuous
            self._toast_msg(f"Continuous capture {'on' if cam.continuous else 'off'}", now)
            self._cue("ok")
            return True

        if cmd.name == "media_next":
            msg = self.actions.run("next_track")
            if msg:
                self._toast_msg(msg, now)
            self._cue("click")
            return True

        if cmd.name == "media_prev":
            msg = self.actions.run("prev_track")
            if msg:
                self._toast_msg(msg, now)
            self._cue("click")
            return True

        if cmd.name == "media_play_pause":
            msg = self.actions.run("play_pause")
            if msg:
                self._toast_msg(msg, now)
            self._cue("click")
            return True

        if cmd.name == "media_vol_up":
            msg = self.actions.run("volume_up")
            if msg:
                self._toast_msg(msg, now)
            self._cue("click")
            return True

        if cmd.name == "media_vol_down":
            msg = self.actions.run("volume_down")
            if msg:
                self._toast_msg(msg, now)
            self._cue("click")
            return True

        if cmd.name == "media_mute":
            msg = self.actions.run("mute")
            if msg:
                self._toast_msg(msg, now)
            self._cue("click")
            return True

        if cmd.name == "gestures_record":
            if self.mode == GESTURES and GESTURES in self.screens:
                self.screens[GESTURES]._start_recording()
                self._cue("click")
                return True
            return False

        return False

    def _close_legacy(self, mode: str) -> None:
        if mode in self.legacy:
            self.legacy[mode].close()

    def _back_to_menu(self) -> None:
        if self.mode in self.legacy:
            self._close_legacy(self.mode)
        self._cue("back")
        self.open_mode(MENU)

    def _enter_calibration(self) -> None:
        if self.mode != MENU:
            self._back_to_menu()
        self.help_open = False
        self.open_mode(CALIBRATE)

    # ------------------------------------------------------------ main step

    def step(self, frame: np.ndarray, hands: List[HandState], now: Optional[float] = None):
        """Advance the app by one frame and return the image to display."""
        now = time.time() if now is None else now
        self._last_now = now

        # Voice bridge poll
        bridge_res = self.voice_bridge.poll(now)
        if bridge_res is not None:
            text, status = bridge_res
            if text:
                self._cue("listen_off")
                self._toast_msg(f"Heard: {text}", now, duration=2.5)
                cmd = parse_command(text, self.mode)
                if cmd is None:
                    cmd = self.voice_bridge.gemini_parse(text, self.mode)
                if cmd is not None:
                    self.run_app_command(cmd, now)
                else:
                    self._toast_msg("I didn't understand that", now, duration=2.5)
            else:
                self._cue("listen_off")
                if status in ("No speech detected within timeout", "timeout"):
                    self._toast_msg("Didn't catch that", now, duration=2.0)
                elif "not available" in status.lower():
                    self._toast_msg("Mic not available", now, duration=2.5)
                else:
                    self._toast_msg("Didn't catch that", now, duration=2.0)

        hand = self._primary_hand(hands)
        self._ui_hand = hand

        # Rock gesture push-to-talk trigger (hold 0.6s)
        if hands:
            primary = hand or hands[0]
            is_rock = (getattr(primary, "pose", None) == HandPose.ROCK and getattr(primary, "pose_confidence", 0.0) >= 0.8)
            if is_rock:
                if self._rock_armed:
                    if self._rock_since is None:
                        self._rock_since = now
                    elif (now - self._rock_since) >= 0.6:
                        self._rock_armed = False
                        self._rock_since = None
                        self._trigger_push_to_talk(now)
            else:
                self._rock_since = None
                self._rock_armed = True
        else:
            self._rock_since = None
            self._rock_armed = True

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
        ctx = FrameContext(
            frame=frame,
            hands=hands,
            hand=hand,
            cursor=cursor,
            pinching=pinching,
            events=events,
            now=now,
        )

        if self.mode in self.screens:
            frame = self.screens[self.mode].step(ctx)

        # hand skeleton first, then cursor on top of it
        if self.show_skeleton:
            for h in hands:
                draw_hand_skeleton(frame, h.landmarks)
        if self._ui and self._ui[0] is not None:
            cur, ui_hand, ui_pinch, ui_result, ui_drawing = self._ui
            draw_cursor(
                frame,
                cur,
                ui_hand.confidence if ui_hand else 0.0,
                ui_pinch,
                drawing=ui_drawing,
                hold_progress=ui_result.progress if ui_result is not None else 0.0,
            )
        if self.idle:
            text = "Idle - show your hand to wake"
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
            x = self.width - size[0] - 16
            cv2.rectangle(frame, (x - 8, 48), (x + size[0] + 8, 76), (30, 30, 30), -1)
            cv2.putText(
                frame, text, (x, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA
            )

        if self.voice_bridge.listening:
            rem = max(0.0, self.voice_bridge.listen_seconds - (now - self.voice_bridge._listen_start))
            frac = min(1.0, max(0.0, rem / self.voice_bridge.listen_seconds))
            bx, by, bw, bh = self.width // 2 - 120, 20, 240, 44
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (25, 25, 25), -1)
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
            cv2.circle(frame, (bx + 24, by + 22), 8, (0, 0, 255), -1)
            cv2.putText(frame, "Listening...", (bx + 42, by + 28), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
            bar_w = int((bw - 20) * frac)
            cv2.rectangle(frame, (bx + 10, by + bh - 6), (bx + 10 + bar_w, by + bh - 3), (0, 0, 255), -1)

        if self.show_debug:
            self._draw_debug_overlay(frame, hands, hand, pinching, now)

        return frame

    def _draw_debug_overlay(self, frame: np.ndarray, hands: List[HandState], hand: Optional[HandState], pinching: bool, now: float) -> None:
        lines = [
            f"Hands: {len(hands)} | Mode: {self.mode}",
            f"Pose: {hand.pose.name if hand else 'None'} ({getattr(hand, 'pose_confidence', 0.0):.0%})",
            f"Pinch: {'YES' if pinching else 'no'} (ratio {getattr(self.pinch, 'last_ratio', 0.0):.2f})",
            f"Velocity: ({hand.velocity[0]:.2f}, {hand.velocity[1]:.2f})" if hand else "Velocity: (0, 0)",
            f"Bridge: {'LISTENING' if self.voice_bridge.listening else 'idle'}",
        ]
        x0, y0 = 16, self.height - 24 - len(lines) * 22
        cv2.rectangle(frame, (x0 - 8, y0 - 8), (x0 + 260, y0 + len(lines) * 22 + 4), (20, 20, 20), -1)
        cv2.rectangle(frame, (x0 - 8, y0 - 8), (x0 + 260, y0 + len(lines) * 22 + 4), (0, 255, 255), 1)
        for i, text in enumerate(lines):
            cv2.putText(frame, text, (x0, y0 + 16 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------ keyboard

    def handle_key(self, key: int) -> None:
        """Keys that main.py passes on (q / Esc / f are handled there)."""
        if key < 0 or key > 255:
            return
        ch = chr(key).lower()
        now = self._last_now
        if ch == "h":
            self.show_skeleton = not self.show_skeleton
        elif ch == "d":
            self.show_debug = not self.show_debug
            self._toast_msg(f"Debug overlay {'on' if self.show_debug else 'off'}", now)
        elif ch == "v":
            if self.voice_bridge.listening:
                self.voice_bridge.cancel()
                self._cue("listen_off")
                self._toast_msg("Listening cancelled", now, duration=1.5)
            else:
                self._trigger_push_to_talk(now)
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

    # ------------------------------------------------------------ lifecycle

    def cleanup(self) -> None:
        self._end_stroke()
        if hasattr(self, "voice_bridge") and self.voice_bridge:
            try:
                self.voice_bridge.close()
            except Exception:
                pass
        if hasattr(self, "hud") and self.hud:
            try:
                self.hud.leave()
            except Exception:
                pass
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
