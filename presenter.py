"""Pure logic engine for slide-show presenter mode with HUD targeting and safety rules."""

from typing import Callable, List, Optional, Set

from hand_tracker_enhanced import HandPose, HandState
from input_backend import ALLOWED_KEYS, START_KEYS, InputBackend


class Presenter:
    """Controls slides in presentations via gestures with target window verification and safety gates."""

    HUD_TITLES = {"Presenter - HUD", "Air Mouse - HUD", "JARVIS HUD"}

    def __init__(
        self,
        backend: InputBackend,
        target_title: Optional[Callable[[], str]] = None,
        arm_hold: float = 1.0,
        key_cooldown: float = 0.8,
        hold: float = 0.8,
        auto_disarm: float = 30.0,
        allow_start_keys: bool = False,
    ) -> None:
        self.backend = backend
        self.target_title = target_title if target_title is not None else (lambda: "")
        self.arm_hold = arm_hold
        self.key_cooldown = key_cooldown
        self.hold = hold
        self.auto_disarm = auto_disarm
        self.allow_start_keys = allow_start_keys

        # Allowed keys set
        self._allowed_keys: Set[str] = set(ALLOWED_KEYS)
        if self.allow_start_keys:
            self._allowed_keys.update(START_KEYS)

        # Public state
        self.armed: bool = False
        self.last_action: str = ""
        self.status: str = "Hold thumbs-up to arm"

        # Timing & hold state
        self._last_key_time: float = 0.0
        self._last_hand_time: float = 0.0

        self._thumbs_up_since: Optional[float] = None
        self._thumbs_up_triggered: bool = False

        self._fist_since: Optional[float] = None
        self._fist_triggered: bool = False

        self._palm_since: Optional[float] = None
        self._palm_triggered: bool = False

        self._two_palm_since: Optional[float] = None
        self._wants_exit: bool = False

    def wants_exit(self) -> bool:
        return self._wants_exit

    def stop(self) -> None:
        """Immediately disarm and reset hold states. Idempotent."""
        self.armed = False
        self.status = "Hold thumbs-up to arm"
        self._thumbs_up_since = None
        self._thumbs_up_triggered = False
        self._fist_since = None
        self._fist_triggered = False
        self._palm_since = None
        self._palm_triggered = False
        self._two_palm_since = None

    def _is_invalid_target(self, title: str) -> bool:
        """Check if target window is invalid or belongs to the HUD/app itself."""
        if not title or not title.strip():
            return True
        t_clean = title.strip()
        if t_clean in self.HUD_TITLES:
            return True
        t_lower = t_clean.lower()
        if "hud" in t_lower or "gestureapp" in t_lower or "gesture app" in t_lower:
            return True
        return False

    def _send_key(self, key: str, now: float) -> bool:
        """Internal key sender enforcing armed gate, allow-list, cooldown, and target window."""
        if not self.armed:
            return False

        k_norm = key.lower().strip()
        if k_norm not in self._allowed_keys:
            return False

        target = self.target_title() if self.target_title else ""
        if self._is_invalid_target(target):
            self.status = "No target window"
            return False

        if now - self._last_key_time < self.key_cooldown:
            return False

        self._last_key_time = now
        self.last_action = k_norm
        self.status = f"Sent: {k_norm}"
        try:
            self.backend.press(k_norm)
        except Exception:
            pass
        return True

    def update(self, hands: List[HandState], events: list, now: float) -> None:
        """Advance one frame with detected hands and gesture engine events."""
        # 1. No-hand auto-disarm tracking
        if not hands:
            self._primary_id = None
            if self._last_hand_time > 0 and (now - self._last_hand_time >= self.auto_disarm):
                if self.armed:
                    self.armed = False
                    self.status = "Auto-disarmed (no hand)"
                    self.last_action = "Auto-disarm"
            self._thumbs_up_since = None
            self._fist_since = None
            self._palm_since = None
            self._two_palm_since = None
            return

        self._last_hand_time = now

        # 2. Exit gesture: two open palms held for 1.5s
        if len(hands) >= 2 and all(getattr(h, "pose", None) == HandPose.OPEN_PALM for h in hands[:2]):
            if self._two_palm_since is None:
                self._two_palm_since = now
            elif now - self._two_palm_since >= 1.5:
                self._wants_exit = True
                self.stop()
                return
        else:
            self._two_palm_since = None

        if not hasattr(self, "_primary_id"):
            self._primary_id = None
        current = next((h for h in hands if h.hand_id == self._primary_id), None)
        if current is not None:
            primary = current
        else:
            primary = max(hands, key=lambda h: getattr(h, "confidence", 0.0))
            self._primary_id = primary.hand_id
        pose = getattr(primary, "pose", None)

        # 3. Arm / Disarm toggle via thumbs-up (1.0s hold)
        if pose == HandPose.THUMBS_UP:
            if self._thumbs_up_since is None:
                self._thumbs_up_since = now
            elif not self._thumbs_up_triggered and (now - self._thumbs_up_since >= self.arm_hold):
                self.armed = not self.armed
                self._thumbs_up_triggered = True
                if self.armed:
                    self.status = "Armed"
                    self.last_action = "Armed"
                else:
                    self.status = "Hold thumbs-up to arm"
                    self.last_action = "Disarmed"
        else:
            self._thumbs_up_since = None
            self._thumbs_up_triggered = False

        # If disarmed, no slide control gestures run
        if not self.armed:
            self._fist_since = None
            self._fist_triggered = False
            self._palm_since = None
            self._palm_triggered = False
            return

        # Target window label update when armed
        target = self.target_title() if self.target_title else ""
        if self._is_invalid_target(target):
            self.status = "No target window"
        elif self.status in ("Hold thumbs-up to arm", "No target window", "Armed"):
            self.status = f"Keys go to: {target.strip()}"

        # 4. Swipes (swipe_right -> next slide 'right', swipe_left -> previous slide 'left')
        for e in events:
            gtype = getattr(e, "gesture_type", e)
            kind = getattr(gtype, "value", str(gtype))
            if kind == "swipe_right":
                self._send_key("right", now)
            elif kind == "swipe_left":
                self._send_key("left", now)

        # 5. Hold closed fist (0.8s) -> toggle black screen ('b')
        if pose == HandPose.CLOSED_FIST:
            if self._fist_since is None:
                self._fist_since = now
            elif not self._fist_triggered and (now - self._fist_since >= self.hold):
                if self._send_key("b", now):
                    self._fist_triggered = True
        else:
            self._fist_since = None
            self._fist_triggered = False

        # 6. Hold open palm (0.8s) -> toggle white screen ('w')
        if pose == HandPose.OPEN_PALM and len(hands) == 1:
            if self._palm_since is None:
                self._palm_since = now
            elif not self._palm_triggered and (now - self._palm_since >= self.hold):
                if self._send_key("w", now):
                    self._palm_triggered = True
        else:
            self._palm_since = None
            self._palm_triggered = False
