"""Short sound cues (select, back, click, countdown tick, shutter).

The tones are generated at start-up into a temp folder and played through
winsound without blocking. If winsound is missing (non-Windows) or playing
fails, every call silently does nothing.
"""

import math
import os
import shutil
import struct
import tempfile
import wave
from typing import Dict, List, Tuple

RATE = 22050

# cue name -> list of (frequency Hz, milliseconds); frequency 0 = silence
CUES: Dict[str, List[Tuple[int, int]]] = {
    "select": [(880, 60), (1320, 70)],
    "back": [(660, 60), (440, 90)],
    "click": [(1000, 45)],
    "tick": [(700, 40)],
    "shutter": [(1900, 25), (0, 15), (900, 70)],
    "ok": [(660, 70), (880, 70), (1320, 120)],
    "round_start": [(523, 70), (659, 70), (784, 100)],
    "correct": [(587, 80), (880, 140)],
    "wrong": [(440, 100), (330, 150)],
    "listen_on": [(440, 60), (660, 60), (880, 80)],
    "listen_off": [(880, 60), (660, 60), (440, 80)],
}


def write_cue(path: str, notes: List[Tuple[int, int]], volume: float = 0.3) -> float:
    """Write a mono 16-bit WAV for `notes`; returns its duration in seconds."""
    frames = bytearray()
    for freq, ms in notes:
        n = int(RATE * ms / 1000)
        for i in range(n):
            if freq <= 0:
                sample = 0.0
            else:
                fade = min(1.0, i / 120, (n - i) / 240)  # avoid clicks at the ends
                sample = math.sin(2 * math.pi * freq * i / RATE) * volume * fade
            frames += struct.pack("<h", int(sample * 32767))
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(frames))
    return len(frames) / 2 / RATE


class SoundPlayer:
    def __init__(self, enabled: bool = True, backend=None):
        """`backend` lets tests inject an object with PlaySound/SND_* like winsound."""
        self.enabled = enabled
        self._backend = backend
        if self._backend is None:
            try:
                import winsound

                self._backend = winsound
            except ImportError:
                self._backend = None
        self._dir = tempfile.mkdtemp(prefix="gesture_sounds_")
        self.files: Dict[str, str] = {}
        for name, notes in CUES.items():
            path = os.path.join(self._dir, f"{name}.wav")
            try:
                write_cue(path, notes)
                self.files[name] = path
            except OSError:
                pass

    def play(self, name: str) -> bool:
        """Start a cue without blocking. Returns True if it was started."""
        if not self.enabled or self._backend is None or name not in self.files:
            return False
        try:
            flags = self._backend.SND_FILENAME | self._backend.SND_ASYNC | self._backend.SND_NODEFAULT
            self._backend.PlaySound(self.files[name], flags)
            return True
        except Exception:
            return False

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)
