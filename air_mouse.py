"""Pure logic engine for desktop cursor control with safety rules, click anchoring, and gestures."""

from collections import deque
import math
from typing import Deque, List, Optional, Tuple

from calibration import ActiveArea
from hand_tracker_enhanced import HandPose, HandState
from input_backend import InputBackend
from interaction import (
    CursorSmoother,
    INDEX_TIP,
    MIDDLE_TIP,
    PinchDetector,
)


class AirMouse:
    """Controls the Windows cursor with hand gestures, with ten safety rules built in."""

    def __init__(
        self,
        backend: InputBackend,
        area: Optional[ActiveArea] = None,
        screen: Tuple[int, int] = (1920, 1080),
        click_max: float = 0.35,
        engage_hold: float = 1.0,
        release_hold: float = 0.7,
        lost_after: float = 0.5,
        takeover_px: int = 25,
        gain: float = 1.0,
        scroll_gain: float = 25.0,
    ) -> None:
        self.backend = backend
        self.area = area if area is not None else ActiveArea((0.08, 0.08, 0.92, 0.92))
        self.screen_w, self.screen_h = screen
        self.click_max = click_max
        self.engage_hold = engage_hold
        self.release_hold = release_hold
        self.lost_after = lost_after
        self.takeover_px = takeover_px
        self.gain = gain
        self.scroll_gain = scroll_gain

        # State: disengaged by default
        self.state: str = "disengaged"  # "disengaged" | "engaged"
        self.status: str = "Hold palm to engage"

        # Timing & clutches
        self._engaged_at: float = 0.0
        self._disengaged_at: float = 0.0
        self._palm_since: Optional[float] = None
        self._fist_since: Optional[float] = None
        self._last_hand_time: float = 0.0
        self._two_palm_since: Optional[float] = None
        self._wants_exit: bool = False

        # Tracking & smoothing
        self._primary_id: Optional[int] = None
        self._smoother = CursorSmoother(min_cutoff=1.0, beta=0.007)
        self._history: Deque[Tuple[float, int, int]] = deque(maxlen=30)  # ~150-200ms history
        self._mapped_cursor: Optional[Tuple[int, int]] = None

        # Takeover detection
        self._last_commanded_pos: Optional[Tuple[int, int]] = None
        self._takeover_frames: int = 0

        # Pinch detectors (one thumb-index, one thumb-middle)
        self._pinch_index = PinchDetector(finger_tip=INDEX_TIP)
        self._pinch_middle = PinchDetector(finger_tip=MIDDLE_TIP)

        # Left click vs drag state
        self._left_pinch_start: Optional[float] = None
        self._left_anchor_pos: Optional[Tuple[int, int]] = None
        self._left_anchor_norm: Optional[Tuple[float, float]] = None
        self._is_dragging: bool = False

        # Right click state
        self._right_pinch_start: Optional[float] = None
        self._right_anchor_pos: Optional[Tuple[int, int]] = None

        # Scrolling state
        self._scroll_prev_y: Optional[float] = None
        self._scroll_remainder: float = 0.0

    @property
    def mapped_cursor(self) -> Optional[Tuple[int, int]]:
        return self._mapped_cursor

    def wants_exit(self) -> bool:
        return self._wants_exit

    def stop(self) -> None:
        """Immediately release buttons and disengage. Idempotent."""
        try:
            self.backend.release_all()
        except Exception:
            pass
        self.state = "disengaged"
        self.status = "Hold palm to engage"
        self._left_pinch_start = None
        self._right_pinch_start = None
        self._is_dragging = False
        self._palm_since = None
        self._fist_since = None
        self._smoother.reset()
        self._history.clear()
        self._last_commanded_pos = None
        self._takeover_frames = 0

    def _get_anchored_pos(self, now: float, target_delay: float = 0.12) -> Tuple[int, int]:
        """Look back ~120ms in cursor history to find pre-pinch position."""
        target_time = now - target_delay
        if not self._history:
            return self._mapped_cursor or (0, 0)
        # Find entry closest to target_time
        best = min(self._history, key=lambda entry: abs(entry[0] - target_time))
        return (best[1], best[2])

    def _select_primary_hand(self, hands: List[HandState]) -> Optional[HandState]:
        if not hands:
            self._primary_id = None
            return None
        current = next((h for h in hands if h.hand_id == self._primary_id), None)
        if current is not None:
            return current
        best = max(hands, key=lambda h: h.confidence)
        self._primary_id = best.hand_id
        return best

    def update(self, hands: List[HandState], now: float) -> None:
        # Check two-palm exit gesture (1.5s continuous)
        if (
            len(hands) >= 2
            and hands[0].pose == HandPose.OPEN_PALM
            and hands[1].pose == HandPose.OPEN_PALM
        ):
            if self._two_palm_since is None:
                self._two_palm_since = now
            elif now - self._two_palm_since >= 1.5:
                self._wants_exit = True
                self.stop()
                return
        else:
            self._two_palm_since = None

        primary = self._select_primary_hand(hands)

        # Safety Rule 2: Hand lost >= 0.5s -> disengage & release buttons
        if primary is None:
            if self.state == "engaged" and (now - self._last_hand_time >= self.lost_after):
                self.backend.release_all()
                self.state = "disengaged"
                self.status = "Hand lost - paused"
                self._is_dragging = False
                self._left_pinch_start = None
                self._right_pinch_start = None
            self._palm_since = None
            self._fist_since = None
            self._scroll_prev_y = None
            return

        self._last_hand_time = now

        # Compute mapped & smoothed cursor position
        raw_x, raw_y = primary.landmarks[INDEX_TIP][:2]
        mapped_x, mapped_y = self.area.apply(raw_x, raw_y)
        mapped_x = max(0.0, min(1.0, mapped_x))
        mapped_y = max(0.0, min(1.0, mapped_y))
        target_px_x = int(mapped_x * (self.screen_w - 1))
        target_px_y = int(mapped_y * (self.screen_h - 1))

        smoothed_x, smoothed_y = self._smoother.update(target_px_x, target_px_y, now)
        self._mapped_cursor = (smoothed_x, smoothed_y)
        self._history.append((now, smoothed_x, smoothed_y))

        # Check User Takeover Detection (Safety Rule 4)
        if self.state == "engaged" and self._last_commanded_pos is not None:
            real_x, real_y = self.backend.cursor_pos()
            cmd_x, cmd_y = self._last_commanded_pos
            dist = math.hypot(real_x - cmd_x, real_y - cmd_y)
            if dist > self.takeover_px:
                self._takeover_frames += 1
                if self._takeover_frames >= 3:
                    self.backend.release_all()
                    self.state = "disengaged"
                    self.status = "Mouse taken over"
                    self._is_dragging = False
                    self._left_pinch_start = None
                    self._right_pinch_start = None
                    self._last_commanded_pos = None
                    return
            else:
                self._takeover_frames = 0

        # Disengaged state logic: waiting for palm clutch engage
        if self.state == "disengaged":
            if primary.pose == HandPose.OPEN_PALM:
                # Require 0.3s gap from last disengage
                if now - self._disengaged_at >= 0.3:
                    if self._palm_since is None:
                        self._palm_since = now
                    elif now - self._palm_since >= self.engage_hold:
                        self.state = "engaged"
                        self.status = "ENGAGED"
                        self._engaged_at = now
                        self._palm_since = None
                        self._fist_since = None
                        self._takeover_frames = 0
            else:
                self._palm_since = None
            return

        # Engaged state: fist disengages (0.7s continuous)
        if primary.pose == HandPose.CLOSED_FIST:
            if self._fist_since is None:
                self._fist_since = now
            elif now - self._fist_since >= self.release_hold:
                self.backend.release_all()
                self.state = "disengaged"
                self.status = "Hold palm to engage"
                self._disengaged_at = now
                self._is_dragging = False
                self._left_pinch_start = None
                self._right_pinch_start = None
                self._fist_since = None
                return
        else:
            self._fist_since = None

        # Scrolling via PEACE pose
        if primary.pose == HandPose.PEACE:
            curr_y = primary.landmarks[9][1]
            if self._scroll_prev_y is not None:
                dy = curr_y - self._scroll_prev_y
                # Moving hand up (dy < 0) means scroll up (positive clicks)
                total = (-dy * self.scroll_gain) + self._scroll_remainder
                clicks = int(total)
                self._scroll_remainder = total - clicks
                if clicks != 0:
                    clamped_clicks = max(-5, min(5, clicks))
                    self.backend.scroll(clamped_clicks)
            self._scroll_prev_y = curr_y
        else:
            self._scroll_prev_y = None

        # Pinches
        left_pinching = self._pinch_index.update(primary.landmarks)
        right_pinching = self._pinch_middle.update(primary.landmarks)

        # Disambiguate if both triggers are close: pick the closer finger tip
        if left_pinching and right_pinching:
            t = primary.landmarks[4]
            i_gap = math.hypot(t[0] - primary.landmarks[INDEX_TIP][0], t[1] - primary.landmarks[INDEX_TIP][1])
            m_gap = math.hypot(t[0] - primary.landmarks[MIDDLE_TIP][0], t[1] - primary.landmarks[MIDDLE_TIP][1])
            if i_gap <= m_gap:
                right_pinching = False
            else:
                left_pinching = False

        # ---------------- Right Click Handling ----------------
        if right_pinching and not left_pinching and not self._is_dragging:
            if self._right_pinch_start is None:
                self._right_pinch_start = now
                self._right_anchor_pos = self._get_anchored_pos(now)
        else:
            if self._right_pinch_start is not None:
                duration = now - self._right_pinch_start
                if duration < self.click_max and (now - self._engaged_at >= 0.5):
                    # Send right click at anchor pos
                    anchor = self._right_anchor_pos or (smoothed_x, smoothed_y)
                    self.backend.move_to(*anchor)
                    self.backend.mouse_down("right")
                    self.backend.mouse_up("right")
                    self._last_commanded_pos = anchor
                self._right_pinch_start = None
                self._right_anchor_pos = None

        # ---------------- Left Click / Drag Handling ----------------
        if left_pinching and not right_pinching:
            if self._left_pinch_start is None:
                self._left_pinch_start = now
                self._left_anchor_pos = self._get_anchored_pos(now)
                self._left_anchor_norm = (mapped_x, mapped_y)

            duration = now - self._left_pinch_start
            anchor_norm = self._left_anchor_norm or (mapped_x, mapped_y)
            moved_dist = math.hypot(mapped_x - anchor_norm[0], mapped_y - anchor_norm[1])

            # Drag transition
            if duration >= self.click_max or moved_dist > 0.03:
                if not self._is_dragging:
                    self._is_dragging = True
                    # Down at anchored position
                    anchor = self._left_anchor_pos or (smoothed_x, smoothed_y)
                    self.backend.move_to(*anchor)
                    self.backend.mouse_down("left")
                # Follow cursor during drag
                self.backend.move_to(smoothed_x, smoothed_y)
                self._last_commanded_pos = (smoothed_x, smoothed_y)
            else:
                # Still within click threshold: freeze cursor at anchored position
                freeze_pos = self._left_anchor_pos or (smoothed_x, smoothed_y)
                self.backend.move_to(*freeze_pos)
                self._last_commanded_pos = freeze_pos
        else:
            if self._is_dragging:
                # Drag ended
                self.backend.mouse_up("left")
                self._is_dragging = False
            elif self._left_pinch_start is not None:
                # Released before click_max -> Left Click
                duration = now - self._left_pinch_start
                # Safety Rule 5: No click within 0.5s of engaging
                if duration < self.click_max and (now - self._engaged_at >= 0.5):
                    click_pos = self._left_anchor_pos or (smoothed_x, smoothed_y)
                    self.backend.move_to(*click_pos)
                    self.backend.mouse_down("left")
                    self.backend.mouse_up("left")
                    self._last_commanded_pos = click_pos

            self._left_pinch_start = None
            self._left_anchor_pos = None
            self._left_anchor_norm = None

            # Normal pointer movement when not pinching
            if not right_pinching:
                self.backend.move_to(smoothed_x, smoothed_y)
                self._last_commanded_pos = (smoothed_x, smoothed_y)
