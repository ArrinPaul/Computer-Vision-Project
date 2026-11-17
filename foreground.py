"""Foreground window tracking and global panic key detection (works without window focus)."""

import sys
from typing import Optional, Protocol, Tuple

PANIC_VK = 0x7B  # Virtual key code for F12


class ForegroundBackend(Protocol):
    def get_foreground_title(self) -> str:
        ...

    def get_cursor_pos(self) -> Tuple[int, int]:
        ...

    def key_is_down(self, vk: int) -> bool:
        ...


class FakeForeground:
    """In-memory backend simulating foreground window and keys; for tests."""

    def __init__(
        self,
        title: str = "Presentation.pptx - PowerPoint",
        cursor: Tuple[int, int] = (500, 500),
    ) -> None:
        self.title = title
        self.cursor = cursor
        self.pressed_vks: set = set()

    def get_foreground_title(self) -> str:
        return self.title

    def get_cursor_pos(self) -> Tuple[int, int]:
        return self.cursor

    def key_is_down(self, vk: int) -> bool:
        return vk in self.pressed_vks


class WindowsForeground:
    """Windows implementation using ctypes user32 API."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsForeground is only supported on Windows")
        import ctypes

        self.user32 = ctypes.windll.user32

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        self.POINT = POINT

    def get_foreground_title(self) -> str:
        import ctypes

        hwnd = self.user32.GetForegroundWindow()
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(512)
        length = self.user32.GetWindowTextW(hwnd, buf, 512)
        return buf.value if length > 0 else ""

    def get_cursor_pos(self) -> Tuple[int, int]:
        import ctypes

        pt = self.POINT()
        self.user32.GetCursorPos(ctypes.byref(pt))
        return (int(pt.x), int(pt.y))

    def key_is_down(self, vk: int) -> bool:
        # GetAsyncKeyState returns short; high bit is set if the key is currently pressed
        val = self.user32.GetAsyncKeyState(int(vk))
        return bool(val & 0x8000)


_DEFAULT_BACKEND: Optional[ForegroundBackend] = None


def get_default_backend() -> Optional[ForegroundBackend]:
    global _DEFAULT_BACKEND
    if _DEFAULT_BACKEND is None and sys.platform == "win32":
        try:
            _DEFAULT_BACKEND = WindowsForeground()
        except Exception:
            _DEFAULT_BACKEND = None
    return _DEFAULT_BACKEND


def foreground_window_title(backend: Optional[ForegroundBackend] = None) -> str:
    """Return the title of the current foreground window; '' if unknown or on failure."""
    b = backend or get_default_backend()
    if b is None:
        return ""
    try:
        return b.get_foreground_title()
    except Exception:
        return ""


def cursor_pos(backend: Optional[ForegroundBackend] = None) -> Tuple[int, int]:
    """Return the real cursor position (x, y) on screen."""
    b = backend or get_default_backend()
    if b is None:
        return (0, 0)
    try:
        return b.get_cursor_pos()
    except Exception:
        return (0, 0)


def key_is_down(vk: int = PANIC_VK, backend: Optional[ForegroundBackend] = None) -> bool:
    """Check if a virtual key is pressed (works globally without window focus)."""
    b = backend or get_default_backend()
    if b is None:
        return False
    try:
        return b.key_is_down(vk)
    except Exception:
        return False
