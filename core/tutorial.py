"""First-run tutorial: show your hand, move the cursor into a box, pinch.
It never touches the real menu: the app ignores menu selections while it runs."""

from typing import Optional, Tuple

SHOW, MOVE, PINCH, DONE = "show", "move", "pinch", "done"

MESSAGES = {
    SHOW: "Hold your hand up so the camera can see it",
    MOVE: "Point with your index finger and move the cursor into the box",
    PINCH: "Now pinch your thumb and index finger together",
    DONE: "That's it! Pick a mode to start. (Press ? any time for help)",
}


class Tutorial:
    def __init__(self, hand_hold: float = 0.6, box_hold: float = 1.0, done_show: float = 3.0):
        self.hand_hold = hand_hold
        self.box_hold = box_hold
        self.done_show = done_show
        self.step = SHOW
        self.finished = False   # all steps done (the final message may still be showing)
        self.active = True
        self._since: Optional[float] = None
        self._done_at = 0.0
        self._prev_pinch = False

    @property
    def message(self) -> str:
        return MESSAGES[self.step]

    @property
    def blocks_menu(self) -> bool:
        """While True, the menu must not open modes."""
        return self.active and self.step != DONE

    def progress(self, now: float) -> float:
        if self._since is None:
            return 0.0
        need = self.hand_hold if self.step == SHOW else self.box_hold
        return min(1.0, (now - self._since) / need)

    def skip(self) -> None:
        self.step = DONE
        self.finished = True
        self.active = False

    def update(self, hand_present: bool, cursor: Optional[Tuple[int, int]], pinching: bool,
               now: float, box: Tuple[int, int, int, int]) -> None:
        if not self.active:
            return
        pinch_edge = pinching and not self._prev_pinch
        self._prev_pinch = pinching

        if self.step == SHOW:
            if self._hold(hand_present, now, self.hand_hold):
                self.step, self._since = MOVE, None
        elif self.step == MOVE:
            x, y, w, h = box
            inside = cursor is not None and x <= cursor[0] <= x + w and y <= cursor[1] <= y + h
            if self._hold(inside, now, self.box_hold):
                self.step, self._since = PINCH, None
        elif self.step == PINCH:
            if hand_present and pinch_edge:
                self.step, self._done_at = DONE, now
                self.finished = True
        elif self.step == DONE:
            if now - self._done_at >= self.done_show:
                self.active = False

    def _hold(self, condition: bool, now: float, needed: float) -> bool:
        if not condition:
            self._since = None
            return False
        if self._since is None:
            self._since = now
        return now - self._since >= needed
