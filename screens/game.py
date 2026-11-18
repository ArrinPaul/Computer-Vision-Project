"""Drawing game screen: Pictionary-style game against Gemini AI or in friend mode."""

import threading
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

import cv2
import numpy as np

from game_ai import guess_drawing
from game_mode import (
    DRAWING,
    GUESSING,
    INTRO,
    QUIT,
    RESULT,
    SUMMARY,
    GameSession,
    RoundResult,
)
from hand_tracker_enhanced import HandPose
from interaction import Button, INDEX_TIP, THUMB_TIP
from screens.base import GAME, FrameContext, Screen
from ui_widgets import (
    ACCENT,
    MUTED,
    PANEL,
    SWATCHES,
    TEXT,
    draw_button,
    draw_hint,
    draw_toast,
)
from words import WordBank

if TYPE_CHECKING:
    from gesture_app import GestureApp

ERASER_RADIUS = 48
STATE_CONSENT = "consent"
STATE_QUIT_CONFIRM = "quit_confirm"


class GameScreen(Screen):
    mode = GAME

    def __init__(
        self,
        app: "GestureApp",
        guesser_fn: Optional[Callable[[np.ndarray], List[str]]] = None,
        bank: Optional[WordBank] = None,
    ) -> None:
        super().__init__(app)
        self.guesser_fn = guesser_fn
        self.bank = bank if bank is not None else WordBank()
        self.session = GameSession(self.bank)

        self.ui_state: str = INTRO  # INTRO, DRAWING, GUESSING, RESULT, SUMMARY, STATE_CONSENT, STATE_QUIT_CONFIRM
        self._prev_session_state: str = ""
        self._last_tick_sec: int = -1

        # Threading for AI guess
        self._thread_busy: bool = False
        self._round_token: int = 0
        self._pending_guesses: Optional[List[str]] = None
        self._guess_error: bool = False

        # Prebuilt button sets
        self._drawing_buttons: List[Button] = []
        self._consent_buttons: List[Button] = []
        self._confirm_buttons: List[Button] = []
        self._friend_buttons: List[Button] = []
        self._summary_buttons: List[Button] = []
        self._init_buttons()

    def _init_buttons(self) -> None:
        w, h = self.app.width, self.app.height

        # Drawing toolbar
        d_btns = [
            Button("done", "Done", (12, 12, 110, 56)),
            Button("undo", "Undo", (132, 12, 110, 56)),
            Button("clear", "Clear", (252, 12, 110, 56)),
            Button("quit_game", "Quit", (372, 12, 110, 56)),
        ]
        sw = 56
        x = w - 12 - len(SWATCHES) * (sw + 8) + 8
        for name in SWATCHES:
            d_btns.append(Button(f"color:{name}", name, (x, 12, sw, sw)))
            x += sw + 8
        self._drawing_buttons = d_btns

        # Consent dialog buttons
        cx, cy = w // 2, h // 2
        self._consent_buttons = [
            Button("consent_yes", "Allow (AI mode)", (cx - 240, cy + 60, 220, 60)),
            Button("consent_no", "No (Friend mode)", (cx + 20, cy + 60, 220, 60)),
        ]

        # Friend mode judge buttons
        self._friend_buttons = [
            Button("friend_ok", "They got it! (+100)", (cx - 250, cy + 60, 230, 60)),
            Button("friend_fail", "Not this time (0)", (cx + 20, cy + 60, 230, 60)),
        ]

        # Summary buttons
        self._summary_buttons = [
            Button("play_again", "Play again", (cx - 230, h - 90, 210, 60)),
            Button("back_menu", "Back to menu", (cx + 20, h - 90, 210, 60)),
        ]

        # Quit confirm buttons
        self._confirm_buttons = [
            Button("confirm_quit_yes", "Quit to menu", (cx - 230, cy + 40, 210, 60)),
            Button("confirm_quit_no", "Keep playing", (cx + 20, cy + 40, 210, 60)),
        ]

    def buttons(self) -> List[Button]:
        if self.ui_state == STATE_CONSENT:
            return self._consent_buttons
        if self.ui_state == STATE_QUIT_CONFIRM:
            return self._confirm_buttons
        if self.ui_state == DRAWING:
            return self._drawing_buttons
        if self.ui_state == GUESSING and not self._is_ai_mode():
            return self._friend_buttons
        if self.ui_state == SUMMARY:
            return self._summary_buttons
        return []

    def _is_ai_mode(self) -> bool:
        consent = getattr(getattr(self.app, "settings", None), "ai_drawings_consent", None)
        return bool(consent)

    def on_enter(self) -> None:
        if self.app.canvas.state.name in ("IDLE", "STOPPED", "ERROR"):
            self.app.canvas.start()
        else:
            self.app.canvas.resume()

        consent = getattr(getattr(self.app, "settings", None), "ai_drawings_consent", None)
        if consent is None:
            self.ui_state = STATE_CONSENT
        else:
            self._start_new_game(self.app._last_now)

    def on_leave(self) -> None:
        self._end_stroke()
        self.session.quit()
        self._round_token += 1
        self.app._erasing = False
        self.app._palm_since = None
        self.app._eraser_pos = None
        self.app.canvas.pause()

    def _start_new_game(self, now: float) -> None:
        self.session.start(now)
        self.ui_state = INTRO
        self._prev_session_state = INTRO
        self._round_token += 1
        self._pending_guesses = None
        self._guess_error = False
        self._clear_canvas()

    def _clear_canvas(self) -> None:
        self.app.canvas.clear_canvas()
        self.app.canvas.canvas.history.clear()
        self.app.canvas.canvas.redo_history.clear()
        self.app._ink_dirty = True

    def _end_stroke(self) -> None:
        if self.app._was_drawing:
            self.app.canvas.end_stroke()
            self.app._was_drawing = False

    def step(self, ctx: FrameContext) -> np.ndarray:
        # Base dimmed camera feed
        base = cv2.convertScaleAbs(ctx.frame, alpha=0.45)

        # 1. Handle Consent state
        if self.ui_state == STATE_CONSENT:
            return self._step_consent(base, ctx)

        # 2. Handle Quit Confirmation
        if self.ui_state == STATE_QUIT_CONFIRM:
            return self._step_quit_confirm(base, ctx)

        # 3. Advance pure game logic session
        self.session.update(ctx.now)
        self.ui_state = self.session.state

        # Check for round state transitions
        if self.session.state != self._prev_session_state:
            prev = self._prev_session_state
            self._prev_session_state = self.session.state

            if self.session.state == INTRO:
                self._clear_canvas()
            elif self.session.state == DRAWING:
                self.app._cue("round_start")
                self._last_tick_sec = -1
            elif self.session.state == GUESSING:
                self._on_enter_guessing(ctx.now)
            elif self.session.state == SUMMARY:
                self._on_enter_summary()

        # Step active phase
        if self.ui_state == INTRO:
            return self._step_intro(base, ctx)
        elif self.ui_state == DRAWING:
            return self._step_drawing(base, ctx)
        elif self.ui_state == GUESSING:
            return self._step_guessing(base, ctx)
        elif self.ui_state == RESULT:
            return self._step_result(base, ctx)
        elif self.ui_state == SUMMARY:
            return self._step_summary(base, ctx)

        return base

    # ------------------------------------------------------------------------- Sub-screens
    def _step_consent(self, base: np.ndarray, ctx: FrameContext) -> np.ndarray:
        w, h = self.app.width, self.app.height
        result = self.app.selector.update(self._consent_buttons, ctx.cursor, ctx.pinching, ctx.now)

        cx, cy = w // 2, h // 2
        cv2.rectangle(base, (cx - 300, cy - 140), (cx + 300, cy + 140), PANEL, -1)
        cv2.rectangle(base, (cx - 300, cy - 140), (cx + 300, cy + 140), ACCENT, 2)

        title = "AI Drawing Guessing Consent"
        t_sz = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)[0]
        cv2.putText(base, title, (cx - t_sz[0] // 2, cy - 80), cv2.FONT_HERSHEY_DUPLEX, 0.9, TEXT, 2, cv2.LINE_AA)

        msg1 = "To let Gemini guess your sketches, your drawing"
        msg2 = "is sent to Google. No personal info is attached."
        msg3 = "Choose Friend mode to judge locally without sending."
        for idx, m in enumerate((msg1, msg2, msg3)):
            m_sz = cv2.getTextSize(m, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
            cv2.putText(base, m, (cx - m_sz[0] // 2, cy - 30 + idx * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, MUTED, 1, cv2.LINE_AA)

        for b in self._consent_buttons:
            draw_button(base, b, result)

        if result.activated == "consent_yes":
            self.app.settings.set("ai_drawings_consent", True)
            self.app._cue("ok")
            self._start_new_game(ctx.now)
        elif result.activated == "consent_no":
            self.app.settings.set("ai_drawings_consent", False)
            self.app._cue("click")
            self._start_new_game(ctx.now)

        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, False)
        return base

    def _step_quit_confirm(self, base: np.ndarray, ctx: FrameContext) -> np.ndarray:
        w, h = self.app.width, self.app.height
        result = self.app.selector.update(self._confirm_buttons, ctx.cursor, ctx.pinching, ctx.now)

        cx, cy = w // 2, h // 2
        cv2.rectangle(base, (cx - 260, cy - 100), (cx + 260, cy + 120), PANEL, -1)
        cv2.rectangle(base, (cx - 260, cy - 100), (cx + 260, cy + 120), (0, 0, 255), 2)

        txt = "Quit game and return to menu?"
        sz = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)[0]
        cv2.putText(base, txt, (cx - sz[0] // 2, cy - 30), cv2.FONT_HERSHEY_DUPLEX, 0.8, TEXT, 2, cv2.LINE_AA)

        for b in self._confirm_buttons:
            draw_button(base, b, result)

        if result.activated == "confirm_quit_yes":
            self.app._cue("back")
            self.session.quit()
            self.app._back_to_menu()
        elif result.activated == "confirm_quit_no":
            self.app._cue("click")
            self.ui_state = self.session.state

        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, False)
        return base

    def _step_intro(self, base: np.ndarray, ctx: FrameContext) -> np.ndarray:
        w, h = self.app.width, self.app.height
        cx, cy = w // 2, h // 2

        # Intro Card
        cv2.rectangle(base, (cx - 280, cy - 120), (cx + 280, cy + 120), PANEL, -1)
        cv2.rectangle(base, (cx - 280, cy - 120), (cx + 280, cy + 120), ACCENT, 2)

        round_txt = f"Round {self.session.round_no} of {self.session.rounds}"
        r_sz = cv2.getTextSize(round_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0]
        cv2.putText(base, round_txt, (cx - r_sz[0] // 2, cy - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, MUTED, 1, cv2.LINE_AA)

        draw_word = self.session.word.upper()
        w_sz = cv2.getTextSize(draw_word, cv2.FONT_HERSHEY_DUPLEX, 1.8, 3)[0]
        cv2.putText(base, draw_word, (cx - w_sz[0] // 2, cy + 30), cv2.FONT_HERSHEY_DUPLEX, 1.8, (0, 255, 255), 3, cv2.LINE_AA)

        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, None, False)
        return base

    def _step_drawing(self, base: np.ndarray, ctx: FrameContext) -> np.ndarray:
        w, h = self.app.width, self.app.height
        result = self.app.selector.update(self._drawing_buttons, ctx.cursor, ctx.pinching, ctx.now)
        over_button = result.hovered is not None

        # Drawing strokes
        drawing = bool(ctx.hand) and ctx.pinching and not over_button
        if drawing:
            tx, ty = ctx.hand.landmarks[THUMB_TIP][:2]
            ix, iy = ctx.hand.landmarks[INDEX_TIP][:2]
            px, py = self.app.brush.update(
                *self.app._to_px(self.app.area.apply((tx + ix) / 2, (ty + iy) / 2)), ctx.now
            )
            self.app.canvas.handle_gesture(
                "pinch", (px / (w - 1), py / (h - 1)), {}
            )
            self.app._was_drawing = True
            self.app._ink_dirty = True
        else:
            self._end_stroke()
            self.app.brush.reset()

        self._update_eraser(ctx.hand, ctx.pinching, over_button, ctx.now)

        if result.activated:
            self._handle_drawing_action(result.activated, ctx.now)

        # Composite ink onto base
        if self.app._ink_dirty or self.app._ink is None:
            self.app._ink = self.app.canvas.canvas.merge_layers()
            gray = cv2.cvtColor(self.app._ink, cv2.COLOR_BGR2GRAY)
            _, self.app._ink_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)
            self.app._ink_dirty = False
        cv2.copyTo(self.app._ink, self.app._ink_mask, base)

        # Draw buttons
        for b in self._drawing_buttons:
            draw_button(base, b, result, canvas=self.app.canvas)

        # Top timer bar and word display
        rem = self.session.remaining(ctx.now)
        bar_frac = rem / self.session.draw_seconds
        bar_w = int(w * bar_frac)
        bar_color = (0, 255, 0) if rem > 10 else ((0, 200, 255) if rem > 5 else (0, 0, 255))
        cv2.rectangle(base, (0, 0), (bar_w, 6), bar_color, -1)

        # Tick audio cue in final 5 seconds
        if rem <= 5.0:
            int_sec = int(rem)
            if int_sec != self._last_tick_sec:
                self._last_tick_sec = int_sec
                self.app._cue("tick")

        # Header Word and Score
        word_banner = f"Draw: {self.session.word.upper()}   |   Score: {self.session.score}"
        wb_sz = cv2.getTextSize(word_banner, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0]
        cv2.putText(base, word_banner, ((w - wb_sz[0]) // 2, 45), cv2.FONT_HERSHEY_DUPLEX, 0.7, TEXT, 2, cv2.LINE_AA)

        # Eraser preview ring
        if self.app._eraser_pos is not None:
            cv2.circle(
                base,
                self.app._eraser_pos,
                ERASER_RADIUS,
                (255, 255, 255),
                3 if self.app._erasing else 1,
                cv2.LINE_AA,
            )

        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, drawing)
        draw_hint(base, "Pinch: draw | open palm: erase | press Done when finished", h)
        draw_toast(base, self.app._toast, ctx.now, w)
        return base

    def _handle_drawing_action(self, action: str, now: float) -> None:
        if action == "done":
            self.app._cue("ok")
            self.session.done_drawing(now)
        elif action == "undo":
            self.app._cue("click")
            self.app.canvas.undo()
            self.app._ink_dirty = True
        elif action == "clear":
            self.app._cue("click")
            self.app.canvas.clear_canvas()
            self.app._ink_dirty = True
        elif action == "quit_game":
            self.app._cue("click")
            self.ui_state = STATE_QUIT_CONFIRM
        elif action.startswith("color:"):
            self.app._cue("click")
            self.app.canvas.set_color(action.split(":", 1)[1])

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

    def _on_enter_guessing(self, now: float) -> None:
        self._end_stroke()
        # If AI mode is active, trigger background AI guessing
        if self._is_ai_mode():
            strokes = self.app.canvas.canvas.merge_layers()
            token = self._round_token

            def run_guess():
                try:
                    if self.guesser_fn is not None:
                        guesses = self.guesser_fn(strokes)
                    else:
                        guesses = guess_drawing(strokes)
                    if token == self._round_token:
                        self._pending_guesses = guesses
                except Exception as e:
                    print(f"Game AI guessing failed: {e}")
                    if token == self._round_token:
                        self._guess_error = True

            threading.Thread(target=run_guess, daemon=True).start()

    def _step_guessing(self, base: np.ndarray, ctx: FrameContext) -> np.ndarray:
        w, h = self.app.width, self.app.height
        cx, cy = w // 2, h // 2

        # In AI mode: wait for AI response or show error fallback
        if self._is_ai_mode():
            if self._pending_guesses is not None:
                guesses = self._pending_guesses
                self._pending_guesses = None
                res = self.session.submit_guesses(guesses, ctx.now)
                self.app._cue("correct" if res.matched else "wrong")
                return base

            if not self._guess_error:
                # Still thinking
                cv2.rectangle(base, (cx - 200, cy - 80), (cx + 200, cy + 80), PANEL, -1)
                cv2.rectangle(base, (cx - 200, cy - 80), (cx + 200, cy + 80), ACCENT, 2)
                txt = "AI is thinking..."
                sz = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)[0]
                cv2.putText(base, txt, (cx - sz[0] // 2, cy + 10), cv2.FONT_HERSHEY_DUPLEX, 1.0, TEXT, 2, cv2.LINE_AA)
                self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, None, False)
                return base

        # Friend mode judging (or fallback after AI error)
        result = self.app.selector.update(self._friend_buttons, ctx.cursor, ctx.pinching, ctx.now)
        cv2.rectangle(base, (cx - 280, cy - 110), (cx + 280, cy + 140), PANEL, -1)
        cv2.rectangle(base, (cx - 280, cy - 110), (cx + 280, cy + 140), (0, 255, 255), 2)

        hdr = "Friend Mode Judgment" if not self._guess_error else "AI Unreachable - Friend Judgment"
        h_sz = cv2.getTextSize(hdr, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)[0]
        cv2.putText(base, hdr, (cx - h_sz[0] // 2, cy - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, MUTED, 1, cv2.LINE_AA)

        target_txt = f"Target: {self.session.word.upper()}"
        t_sz = cv2.getTextSize(target_txt, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)[0]
        cv2.putText(base, target_txt, (cx - t_sz[0] // 2, cy - 10), cv2.FONT_HERSHEY_DUPLEX, 1.1, (0, 255, 255), 2, cv2.LINE_AA)

        for b in self._friend_buttons:
            draw_button(base, b, result)

        if result.activated == "friend_ok":
            res = self.session.judge_manual(True, ctx.now)
            self.app._cue("correct")
        elif result.activated == "friend_fail":
            res = self.session.judge_manual(False, ctx.now)
            self.app._cue("wrong")

        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, False)
        return base

    def _step_result(self, base: np.ndarray, ctx: FrameContext) -> np.ndarray:
        w, h = self.app.width, self.app.height
        cx, cy = w // 2, h // 2
        res = self.session.last_result

        # Result card
        matched = res.matched if res else False
        b_color = (0, 255, 0) if matched else (0, 0, 255)
        cv2.rectangle(base, (cx - 300, cy - 130), (cx + 300, cy + 130), PANEL, -1)
        cv2.rectangle(base, (cx - 300, cy - 130), (cx + 300, cy + 130), b_color, 2)

        header = "CORRECT!" if matched else "NOT THIS TIME"
        h_sz = cv2.getTextSize(header, cv2.FONT_HERSHEY_DUPLEX, 1.3, 3)[0]
        cv2.putText(base, header, (cx - h_sz[0] // 2, cy - 60), cv2.FONT_HERSHEY_DUPLEX, 1.3, b_color, 3, cv2.LINE_AA)

        pts_txt = f"+{res.total_points} points" if (res and matched) else "+0 points"
        p_sz = cv2.getTextSize(pts_txt, cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)[0]
        cv2.putText(base, pts_txt, (cx - p_sz[0] // 2, cy - 15), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

        ans_txt = f"It was: {res.word.upper()}" if res else ""
        a_sz = cv2.getTextSize(ans_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0]
        cv2.putText(base, ans_txt, (cx - a_sz[0] // 2, cy + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT, 1, cv2.LINE_AA)

        if res and res.guesses and not res.manual:
            g_txt = f"Guesses: {', '.join(res.guesses)}"
            g_sz = cv2.getTextSize(g_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
            cv2.putText(base, g_txt, (cx - g_sz[0] // 2, cy + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, MUTED, 1, cv2.LINE_AA)

        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, None, False)
        return base

    def _on_enter_summary(self) -> None:
        self._end_stroke()
        # Check and update personal best in settings
        curr_high = getattr(self.app.settings, "game_high_score", 0)
        if self.session.score > curr_high:
            self.app.settings.set("game_high_score", self.session.score)

    def _step_summary(self, base: np.ndarray, ctx: FrameContext) -> np.ndarray:
        w, h = self.app.width, self.app.height
        cx, cy = w // 2, h // 2
        result = self.app.selector.update(self._summary_buttons, ctx.cursor, ctx.pinching, ctx.now)

        # Summary box
        cv2.rectangle(base, (cx - 320, cy - 200), (cx + 320, cy + 180), PANEL, -1)
        cv2.rectangle(base, (cx - 320, cy - 200), (cx + 320, cy + 180), ACCENT, 2)

        title = "GAME OVER"
        t_sz = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 1.4, 3)[0]
        cv2.putText(base, title, (cx - t_sz[0] // 2, cy - 145), cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 255, 255), 3, cv2.LINE_AA)

        score_txt = f"Final Score: {self.session.score}"
        s_sz = cv2.getTextSize(score_txt, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)[0]
        cv2.putText(base, score_txt, (cx - s_sz[0] // 2, cy - 95), cv2.FONT_HERSHEY_DUPLEX, 1.0, TEXT, 2, cv2.LINE_AA)

        best = getattr(self.app.settings, "game_high_score", self.session.score)
        b_txt = f"Personal Best: {best}"
        b_sz = cv2.getTextSize(b_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)[0]
        cv2.putText(base, b_txt, (cx - b_sz[0] // 2, cy - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, MUTED, 1, cv2.LINE_AA)

        # Per-round breakdown
        for idx, r in enumerate(self.session.history[:5]):
            m_icon = "+" if r.matched else "-"
            r_line = f"R{r.round_no}: {r.word.capitalize()} -> {m_icon}{r.total_points} pts"
            col = (0, 255, 0) if r.matched else (100, 100, 100)
            cv2.putText(base, r_line, (cx - 160, cy - 15 + idx * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1, cv2.LINE_AA)

        for b in self._summary_buttons:
            draw_button(base, b, result)

        if result.activated == "play_again":
            self.app._cue("ok")
            self._start_new_game(ctx.now)
        elif result.activated == "back_menu":
            self.app._cue("back")
            self.app._back_to_menu()

        self.app._ui = (ctx.cursor, ctx.hand, ctx.pinching, result, False)
        return base
