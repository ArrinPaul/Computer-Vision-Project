"""Input backend for OS cursor and keyboard control with rate-limiting and allow-lists."""

import sys
import time
from typing import Callable, List, Optional, Protocol, Set, Tuple

# Allowed keys for presenter and navigation; anything else raises ValueError
ALLOWED_KEYS: Set[str] = {
    "right",
    "left",
    "up",
    "down",
    "pageup",
    "pagedown",
    "home",
    "end",
    "b",
    "w",
    "period",
}

# Optional keys that can be enabled by opt-in setting (e.g. Presenter allow start keys)
START_KEYS: Set[str] = {"f5", "esc"}


class InputBackend(Protocol):
    """Protocol defining low-level mouse and keyboard capabilities."""

    def screen_size(self) -> Tuple[int, int]:
        ...

    def cursor_pos(self) -> Tuple[int, int]:
        ...

    def move_to(self, x: int, y: int) -> None:
        ...

    def mouse_down(self, button: str) -> None:  # "left" | "right"
        ...

    def mouse_up(self, button: str) -> None:
        ...

    def scroll(self, clicks: int) -> None:  # positive = up, negative = down
        ...

    def press(self, key: str) -> None:
        ...

    def release_all(self) -> None:
        ...


class SafeInput:
    """Wrapper that enforces rate limits, key allow-lists, clamping, and button cleanup."""

    def __init__(
        self,
        backend: InputBackend,
        allowed_keys: Optional[Set[str]] = None,
        max_mouse_rate: int = 120,
        max_key_rate: int = 5,
        time_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.backend = backend
        self.allowed_keys = set(allowed_keys if allowed_keys is not None else ALLOWED_KEYS)
        self.max_mouse_rate = max_mouse_rate
        self.max_key_rate = max_key_rate
        self.time_fn = time_fn if time_fn is not None else time.time

        self._min_mouse_interval = 1.0 / max_mouse_rate if max_mouse_rate > 0 else 0.0
        self._min_key_interval = 1.0 / max_key_rate if max_key_rate > 0 else 0.0

        self._last_mouse_time = 0.0
        self._last_key_time = 0.0

        self.buttons_down: Set[str] = set()

    def screen_size(self) -> Tuple[int, int]:
        return self.backend.screen_size()

    def cursor_pos(self) -> Tuple[int, int]:
        return self.backend.cursor_pos()

    def move_to(self, x: int, y: int) -> None:
        now = self.time_fn()
        if now - self._last_mouse_time < self._min_mouse_interval:
            return  # Drop rate-limited mouse event
        self._last_mouse_time = now

        w, h = self.screen_size()
        clamped_x = max(0, min(x, w - 1))
        clamped_y = max(0, min(y, h - 1))
        self.backend.move_to(clamped_x, clamped_y)

    def mouse_down(self, button: str) -> None:
        if button not in ("left", "right"):
            raise ValueError(f"Unsupported mouse button: {button}")
        now = self.time_fn()
        if now - self._last_mouse_time < self._min_mouse_interval:
            return
        self._last_mouse_time = now
        self.buttons_down.add(button)
        self.backend.mouse_down(button)

    def mouse_up(self, button: str) -> None:
        if button not in ("left", "right"):
            raise ValueError(f"Unsupported mouse button: {button}")
        now = self.time_fn()
        if now - self._last_mouse_time < self._min_mouse_interval:
            return
        self._last_mouse_time = now
        self.buttons_down.discard(button)
        self.backend.mouse_up(button)

    def scroll(self, clicks: int) -> None:
        now = self.time_fn()
        if now - self._last_mouse_time < self._min_mouse_interval:
            return
        self._last_mouse_time = now
        self.backend.scroll(clicks)

    def press(self, key: str) -> None:
        key_lower = key.lower().strip()
        if key_lower not in self.allowed_keys:
            raise ValueError(f"Key '{key}' is not in the allowed keys list")
        now = self.time_fn()
        if now - self._last_key_time < self._min_key_interval:
            return  # Drop rate-limited key event
        self._last_key_time = now
        self.backend.press(key_lower)

    def release_all(self) -> None:
        """Release any mouse buttons currently down; always safe and idempotent."""
        if self.buttons_down:
            for b in list(self.buttons_down):
                try:
                    self.backend.mouse_up(b)
                except Exception:
                    pass
            self.buttons_down.clear()
        self.backend.release_all()

    def close(self) -> None:
        self.release_all()


class FakeInput:
    """In-memory backend recording all events without OS effects; for tests."""

    def __init__(self, size: Tuple[int, int] = (1920, 1080), initial_pos: Tuple[int, int] = (0, 0)) -> None:
        self._size = size
        self._pos = initial_pos
        self.events: List[Tuple[str, tuple]] = []
        self.buttons_down: Set[str] = set()

    def screen_size(self) -> Tuple[int, int]:
        return self._size

    def cursor_pos(self) -> Tuple[int, int]:
        return self._pos

    def set_cursor_pos(self, x: int, y: int) -> None:
        self._pos = (x, y)

    def move_to(self, x: int, y: int) -> None:
        self._pos = (x, y)
        self.events.append(("move_to", (x, y)))

    def mouse_down(self, button: str) -> None:
        self.buttons_down.add(button)
        self.events.append(("mouse_down", (button,)))

    def mouse_up(self, button: str) -> None:
        self.buttons_down.discard(button)
        self.events.append(("mouse_up", (button,)))

    def scroll(self, clicks: int) -> None:
        self.events.append(("scroll", (clicks,)))

    def press(self, key: str) -> None:
        self.events.append(("press", (key,)))

    def release_all(self) -> None:
        for b in list(self.buttons_down):
            self.events.append(("mouse_up", (b,)))
        self.buttons_down.clear()
        self.events.append(("release_all", ()))


class WindowsInput:
    """Real Windows implementation using ctypes SendInput / SetCursorPos / GetCursorPos."""

    _VK_MAP = {
        "left": 0x25,
        "up": 0x26,
        "right": 0x27,
        "down": 0x28,
        "pageup": 0x21,
        "pagedown": 0x22,
        "home": 0x24,
        "end": 0x23,
        "b": 0x42,
        "w": 0x57,
        "period": 0xBE,
        "f5": 0x74,
        "esc": 0x1B,
    }

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsInput is only supported on Windows")
        import ctypes

        self.user32 = ctypes.windll.user32

        # Make process DPI aware for accurate pixel coordinates
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
        except Exception:
            try:
                self.user32.SetProcessDPIAware()
            except Exception:
                pass

        self._setup_types()

    def _setup_types(self) -> None:
        import ctypes

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        self.POINT = POINT

        ptr_size = ctypes.sizeof(ctypes.c_void_p)
        extra_type = ctypes.c_ulonglong if ptr_size == 8 else ctypes.c_ulong

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [
                ("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", extra_type),
            ]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [
                ("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", extra_type),
            ]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [
                ("uMsg", ctypes.c_ulong),
                ("wParamL", ctypes.c_ushort),
                ("wParamH", ctypes.c_ushort),
            ]

        class INPUT_UNION(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", ctypes.c_ulong), ("u", INPUT_UNION)]

        self.INPUT = INPUT
        self.MOUSEINPUT = MOUSEINPUT
        self.KEYBDINPUT = KEYBDINPUT

    def screen_size(self) -> Tuple[int, int]:
        w = self.user32.GetSystemMetrics(0)  # SM_CXSCREEN
        h = self.user32.GetSystemMetrics(1)  # SM_CYSCREEN
        return (w, h)

    def cursor_pos(self) -> Tuple[int, int]:
        import ctypes

        pt = self.POINT()
        self.user32.GetCursorPos(ctypes.byref(pt))
        return (int(pt.x), int(pt.y))

    def move_to(self, x: int, y: int) -> None:
        self.user32.SetCursorPos(int(x), int(y))

    def _send_mouse(self, flags: int, data: int = 0) -> None:
        import ctypes

        inp = self.INPUT()
        inp.type = 0  # INPUT_MOUSE
        inp.u.mi.dx = 0
        inp.u.mi.dy = 0
        inp.u.mi.mouseData = data
        inp.u.mi.dwFlags = flags
        inp.u.mi.time = 0
        inp.u.mi.dwExtraInfo = 0
        self.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))

    def mouse_down(self, button: str) -> None:
        flags = 0x0002 if button == "left" else 0x0008  # MOUSEEVENTF_LEFTDOWN / RIGHTDOWN
        self._send_mouse(flags)

    def mouse_up(self, button: str) -> None:
        flags = 0x0004 if button == "left" else 0x0010  # MOUSEEVENTF_LEFTUP / RIGHTUP
        self._send_mouse(flags)

    def scroll(self, clicks: int) -> None:
        # positive = up, negative = down; each click is 120 units
        data = int(clicks * 120)
        self._send_mouse(0x0800, data)  # MOUSEEVENTF_WHEEL

    def press(self, key: str) -> None:
        import ctypes

        vk = self._VK_MAP.get(key.lower())
        if vk is None:
            raise ValueError(f"Unknown virtual key: {key}")

        down = self.INPUT()
        down.type = 1  # INPUT_KEYBOARD
        down.u.ki.wVk = vk
        down.u.ki.wScan = 0
        down.u.ki.dwFlags = 0
        down.u.ki.time = 0
        down.u.ki.dwExtraInfo = 0

        up = self.INPUT()
        up.type = 1
        up.u.ki.wVk = vk
        up.u.ki.wScan = 0
        up.u.ki.dwFlags = 0x0002  # KEYEVENTF_KEYUP
        up.u.ki.time = 0
        up.u.ki.dwExtraInfo = 0

        # Send both down and up in sequence
        inputs = (self.INPUT * 2)(down, up)
        self.user32.SendInput(2, inputs, ctypes.sizeof(self.INPUT))

    def release_all(self) -> None:
        # Release both left and right buttons to be safe
        self.mouse_up("left")
        self.mouse_up("right")
