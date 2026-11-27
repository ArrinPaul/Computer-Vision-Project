"""Personal gestures: record a hand pose a few times, then recognise it later.

A pose is turned into a feature vector that ignores where the hand is, how big
it looks and (via mirroring) which hand it is, so a pose recorded with the right
hand also matches the left hand. Recognition is a nearest-neighbour vote over
the recorded samples and refuses to answer when nothing is close enough.
"""

import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.interaction import hand_scale
from modes.media_actions import ACTIONS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(HERE, "custom_gestures.json")

N_POINTS = 21
MAX_GESTURES = 30
MAX_SAMPLES = 60


def extract_features(landmarks: Sequence[Sequence[float]], handedness: str = "Right") -> Optional[List[float]]:
    """42 numbers: every landmark relative to the wrist, in units of hand size.
    Left hands are mirrored so both hands share one feature space."""
    if not landmarks or len(landmarks) < N_POINTS:
        return None
    wx, wy = landmarks[0][0], landmarks[0][1]
    scale = hand_scale(landmarks)
    mirror = -1.0 if handedness == "Left" else 1.0
    feats: List[float] = []
    for p in landmarks[:N_POINTS]:
        feats.append(mirror * (p[0] - wx) / scale)
        feats.append((p[1] - wy) / scale)
    return feats


def pose_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Root-mean-square distance between two poses, in hand-size units."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / N_POINTS)


class Gesture:
    def __init__(self, name: str, action: str, samples: List[List[float]]):
        self.name = name
        self.action = action if action in ACTIONS else "none"
        self.samples = samples


class GestureLibrary:
    def __init__(self, path: Optional[str] = DEFAULT_PATH, threshold: float = 0.18, k: int = 5):
        """`path=None` keeps everything in memory. `threshold` is the largest
        average distance (hand-size units) at which a pose still counts as a match."""
        self.path = path
        self.threshold = threshold
        self.k = k
        self.gestures: List[Gesture] = []
        self._matrix: Optional[np.ndarray] = None
        self._labels: List[int] = []

    # ---------------------------------------------------------------- storage

    @classmethod
    def load(cls, path: str = DEFAULT_PATH, **kw) -> "GestureLibrary":
        lib = cls(path, **kw)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return lib
        if not isinstance(data, dict):
            return lib
        for name, entry in list(data.items())[:MAX_GESTURES]:
            if not isinstance(entry, dict) or not isinstance(entry.get("samples"), list):
                continue
            samples = [s for s in entry["samples"][:MAX_SAMPLES]
                       if isinstance(s, list) and len(s) == 2 * N_POINTS
                       and all(isinstance(v, (int, float)) and math.isfinite(v) for v in s)]
            if samples:
                lib.gestures.append(Gesture(str(name), entry.get("action", "none"), samples))
        lib._rebuild()
        return lib

    def save(self) -> bool:
        if not self.path:
            return True
        data = {g.name: {"action": g.action, "samples": [[round(v, 4) for v in s] for s in g.samples]}
                for g in self.gestures}
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self.path)
            return True
        except OSError as e:
            print(f"Could not save gestures: {e}")
            return False

    # ---------------------------------------------------------------- editing

    def names(self) -> List[str]:
        return [g.name for g in self.gestures]

    def get(self, name: str) -> Optional[Gesture]:
        return next((g for g in self.gestures if g.name == name), None)

    def new_name(self) -> str:
        n = len(self.gestures) + 1
        while self.get(f"Gesture {n}") is not None:
            n += 1
        return f"Gesture {n}"

    def add(self, samples: List[List[float]], name: Optional[str] = None) -> Optional[Gesture]:
        """Store a new gesture; returns None if the library is full or there are no samples."""
        if len(self.gestures) >= MAX_GESTURES or not samples:
            return None
        gesture = Gesture(name or self.new_name(), "none", list(samples[:MAX_SAMPLES]))
        self.gestures.append(gesture)
        self._rebuild()
        self.save()
        return gesture

    def delete(self, name: str) -> bool:
        gesture = self.get(name)
        if gesture is None:
            return False
        self.gestures.remove(gesture)
        self._rebuild()
        self.save()
        return True

    def set_action(self, name: str, action: str) -> bool:
        gesture = self.get(name)
        if gesture is None or action not in ACTIONS:
            return False
        gesture.action = action
        self.save()
        return True

    def closest_other(self, samples: List[List[float]], ignore: Optional[str] = None) -> Optional[Tuple[str, float]]:
        """The existing gesture whose samples are nearest to `samples` (to warn
        about look-alike poses), as (name, distance)."""
        if not samples or self._matrix is None:
            return None
        mean = np.mean(np.asarray(samples, dtype=np.float64), axis=0)
        dists = np.sqrt(((self._matrix - mean) ** 2).sum(axis=1) / N_POINTS)
        best_name, best = None, float("inf")
        for idx, d in enumerate(dists):
            gesture = self.gestures[self._labels[idx]]
            if gesture.name != ignore and d < best:
                best_name, best = gesture.name, float(d)
        return (best_name, best) if best_name else None

    def _rebuild(self) -> None:
        rows, labels = [], []
        for gi, g in enumerate(self.gestures):
            for s in g.samples:
                rows.append(s)
                labels.append(gi)
        self._matrix = np.asarray(rows, dtype=np.float64) if rows else None
        self._labels = labels

    # ---------------------------------------------------------------- recognition

    def classify(self, features: Optional[Sequence[float]]) -> Optional[Tuple[str, float]]:
        """(gesture name, confidence 0-1) for a pose, or None if nothing matches."""
        if features is None or self._matrix is None:
            return None
        dists = np.sqrt(((self._matrix - np.asarray(features, dtype=np.float64)) ** 2).sum(axis=1) / N_POINTS)
        k = min(self.k, len(dists))
        nearest = np.argsort(dists)[:k]
        votes: Dict[int, List[float]] = {}
        for idx in nearest:
            votes.setdefault(self._labels[idx], []).append(float(dists[idx]))
        # most neighbours first, then the closest on average
        label, ds = min(votes.items(), key=lambda kv: (-len(kv[1]), sum(kv[1]) / len(kv[1])))
        if len(ds) < min(3, k):
            return None
        mean_d = sum(ds) / len(ds)
        if mean_d > self.threshold:
            return None
        return self.gestures[label].name, max(0.0, 1.0 - mean_d / self.threshold)


class Recorder:
    """Captures samples of a pose: a short countdown to get ready, then
    `duration` seconds of samples every `interval` seconds while a hand is visible."""

    IDLE, COUNTDOWN, RECORDING, DONE, FAILED = "idle", "countdown", "recording", "done", "failed"

    def __init__(self, countdown: float = 3.0, duration: float = 2.0, interval: float = 0.1,
                 min_samples: int = 12):
        self.countdown = countdown
        self.duration = duration
        self.interval = interval
        self.min_samples = min_samples
        self.state = self.IDLE
        self.samples: List[List[float]] = []
        self.message = ""
        self._t0 = 0.0
        self._last_sample = -1e9

    @property
    def active(self) -> bool:
        return self.state in (self.COUNTDOWN, self.RECORDING)

    def start(self, now: float) -> None:
        self.state, self.samples, self.message = self.COUNTDOWN, [], ""
        self._t0 = now
        self._last_sample = -1e9

    def cancel(self) -> None:
        self.state, self.samples = self.IDLE, []

    def remaining(self, now: float) -> float:
        return max(0.0, self.countdown - (now - self._t0))

    def update(self, hand, now: float) -> None:
        """Feed the current hand (a HandState-like object with .landmarks and
        .handedness) or None."""
        if self.state == self.COUNTDOWN:
            if now - self._t0 >= self.countdown:
                self.state, self._t0 = self.RECORDING, now
            return
        if self.state != self.RECORDING:
            return
        if hand is not None and now - self._last_sample >= self.interval:
            feats = extract_features(hand.landmarks, hand.handedness)
            if feats is not None:
                self.samples.append(feats)
                self._last_sample = now
        if now - self._t0 >= self.duration:
            if len(self.samples) >= self.min_samples:
                self.state, self.message = self.DONE, f"Recorded {len(self.samples)} samples"
            else:
                self.state = self.FAILED
                self.message = "Your hand left the camera too often. Try again."
