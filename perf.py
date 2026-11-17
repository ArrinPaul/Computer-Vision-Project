"""Tiny frame-time profiler: rolling averages per stage plus FPS, drawn as an
overlay (toggle with F in the app)."""

import time
from collections import defaultdict, deque
from contextlib import contextmanager

import cv2


class FrameStats:
    def __init__(self, window: int = 60):
        self._stages = defaultdict(lambda: deque(maxlen=window))
        self._frames = deque(maxlen=window)

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._stages[name].append((time.perf_counter() - t0) * 1000.0)

    def add(self, name: str, ms: float) -> None:
        """Record a value measured elsewhere (e.g. frame age)."""
        self._stages[name].append(ms)

    def frame_done(self, now: float = None) -> None:
        self._frames.append(time.perf_counter() if now is None else now)

    def avg_ms(self, name: str) -> float:
        d = self._stages.get(name)
        return sum(d) / len(d) if d else 0.0

    @property
    def fps(self) -> float:
        if len(self._frames) < 2:
            return 0.0
        span = self._frames[-1] - self._frames[0]
        return (len(self._frames) - 1) / span if span > 0 else 0.0

    def draw(self, frame) -> None:
        h, w = frame.shape[:2]
        parts = [f"{self.fps:4.1f} fps"] + [f"{n} {self.avg_ms(n):.1f}ms" for n in self._stages]
        text = "  |  ".join(parts)
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0]
        x, y = w - size[0] - 16, 28
        cv2.rectangle(frame, (x - 8, y - 20), (x + size[0] + 8, y + 8), (30, 30, 30), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
