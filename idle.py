"""Auto-pause: when no hand has been visible for a while, hand tracking (the
costliest step) runs only a few times a second. It wakes the moment a hand is
seen, so the only cost is a short delay on the first frame after you return.
"""


class IdleGovernor:
    def __init__(self, idle_after: float = 8.0, idle_interval: float = 0.25):
        """idle_after:    seconds without a hand before going idle
        idle_interval: seconds between tracking attempts while idle"""
        self.idle_after = idle_after
        self.idle_interval = idle_interval
        self._last_hand: float = 0.0
        self._last_track: float = -1e9
        self._started = False

    def idle(self, now: float) -> bool:
        if not self._started:
            return False
        return now - self._last_hand >= self.idle_after

    def should_track(self, now: float) -> bool:
        """Whether to run hand tracking on this frame."""
        if not self._started:
            self._started = True
            self._last_hand = now  # the idle timer starts with the first frame
        if not self.idle(now):
            self._last_track = now
            return True
        if now - self._last_track >= self.idle_interval:
            self._last_track = now
            return True
        return False

    def update(self, hands_present: bool, now: float) -> None:
        """Report the result of a tracked frame."""
        if hands_present:
            self._last_hand = now
