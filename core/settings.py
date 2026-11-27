"""User settings saved to settings.json next to the app. Bad or missing values
fall back to defaults, so a corrupt file can never stop the app from starting."""

import json
import os
from typing import Any, Dict, Optional, Tuple

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(HERE, "settings.json")

DEFAULT_AREA = (0.08, 0.08, 0.92, 0.92)
HANDS = ("any", "right", "left")
MIN_AREA_SIZE = 0.15

DEFAULTS: Dict[str, Any] = {
    "tutorial_done": False,
    "active_area": list(DEFAULT_AREA),
    "dominant_hand": "any",
    "sound": True,
    "show_skeleton": True,
    "ai_drawings_consent": None,
    "game_high_score": 0,
}


def _valid_area(value) -> Optional[Tuple[float, float, float, float]]:
    try:
        x0, y0, x1, y1 = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if not all(0.0 <= v <= 1.0 for v in (x0, y0, x1, y1)):
        return None
    if x1 - x0 < MIN_AREA_SIZE or y1 - y0 < MIN_AREA_SIZE:
        return None
    return (x0, y0, x1, y1)


INVALID = object()  # distinct from None, which is itself a valid ai_drawings_consent value


def _clean(key: str, value):
    """Return a valid value for `key`, or INVALID when `value` is not acceptable."""
    if key in ("tutorial_done", "sound", "show_skeleton"):
        return value if isinstance(value, bool) else INVALID
    if key == "ai_drawings_consent":
        return value if (value is None or isinstance(value, bool)) else INVALID
    if key == "game_high_score":
        return int(value) if (isinstance(value, int) and not isinstance(value, bool) and value >= 0) else INVALID
    if key == "dominant_hand":
        return value if value in HANDS else INVALID
    if key == "active_area":
        area = _valid_area(value)
        return list(area) if area else INVALID
    return INVALID


class Settings:
    def __init__(self, path: Optional[str] = DEFAULT_PATH, **overrides):
        """`path=None` keeps everything in memory (used by tests)."""
        self.path = path
        self.data: Dict[str, Any] = {k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULTS.items()}
        for key, value in overrides.items():
            cleaned = _clean(key, value)
            if cleaned is not INVALID:
                self.data[key] = cleaned

    @classmethod
    def load(cls, path: str = DEFAULT_PATH) -> "Settings":
        settings = cls(path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                stored = json.load(f)
        except (OSError, ValueError):
            return settings
        if isinstance(stored, dict):
            for key in DEFAULTS:
                cleaned = _clean(key, stored.get(key))
                if cleaned is not INVALID:
                    settings.data[key] = cleaned
        return settings

    def save(self) -> bool:
        if not self.path:
            return True
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp, self.path)  # atomic: never leaves half a file
            return True
        except OSError as e:
            print(f"Could not save settings: {e}")
            return False

    def set(self, key: str, value) -> bool:
        cleaned = _clean(key, value)
        if cleaned is INVALID:
            return False
        self.data[key] = cleaned
        self.save()
        return True

    # convenient typed access
    @property
    def tutorial_done(self) -> bool:
        return self.data["tutorial_done"]

    @property
    def sound(self) -> bool:
        return self.data["sound"]

    @property
    def show_skeleton(self) -> bool:
        return self.data["show_skeleton"]

    @property
    def ai_drawings_consent(self) -> Optional[bool]:
        return self.data.get("ai_drawings_consent")

    @property
    def game_high_score(self) -> int:
        return self.data.get("game_high_score", 0)

    @property
    def dominant_hand(self) -> str:
        return self.data["dominant_hand"]

    @property
    def active_area(self) -> Tuple[float, float, float, float]:
        return tuple(self.data["active_area"])
