"""Always-on-top, non-activating HUD window controller for desktop-controlling modes."""

import sys
from typing import Optional, Protocol, Tuple

# Win32 Window Constants
GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
HWND_TOPMOST = -1
HWND_NOTOPMOST = -2
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040


class WindowBackend(Protocol):
    def find(self, title: str) -> Optional[int]:
        ...

    def screen_size(self) -> Tuple[int, int]:
        ...

    def get_rect(self, hwnd: int) -> Tuple[int, int, int, int]:  # (x, y, w, h)
        ...

    def set_rect(
        self,
        hwnd: int,
        x: int,
        y: int,
        w: int,
        h: int,
        topmost: bool,
        no_activate: bool,
    ) -> None:
        ...

    def get_style(self, hwnd: int) -> int:
        ...

    def set_style(self, hwnd: int, style: int) -> None:
        ...


class FakeWindowBackend:
    """In-memory backend simulating window geometry and extended styles for tests."""

    def __init__(
        self,
        title: str = "Gesture Control",
        hwnd: int = 12345,
        screen_size: Tuple[int, int] = (1920, 1080),
        rect: Tuple[int, int, int, int] = (100, 100, 1280, 720),
        style: int = 0,
    ) -> None:
        self.known_windows = {title: hwnd}
        self._screen_size = screen_size
        self._rect = rect
        self._style = style
        self._topmost = False

    def find(self, title: str) -> Optional[int]:
        return self.known_windows.get(title)

    def screen_size(self) -> Tuple[int, int]:
        return self._screen_size

    def get_rect(self, hwnd: int) -> Tuple[int, int, int, int]:
        return self._rect

    def set_rect(
        self,
        hwnd: int,
        x: int,
        y: int,
        w: int,
        h: int,
        topmost: bool,
        no_activate: bool,
    ) -> None:
        self._rect = (x, y, w, h)
        self._topmost = topmost

    def get_style(self, hwnd: int) -> int:
        return self._style

    def set_style(self, hwnd: int, style: int) -> None:
        self._style = style


class WindowsWindowBackend:
    """Win32 window backend using ctypes user32."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsWindowBackend is only supported on Windows")
        import ctypes

        self.user32 = ctypes.windll.user32

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        self.RECT = RECT

        # SetWindowLongPtr signature
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self._GetWindowLong = self.user32.GetWindowLongPtrW
            self._SetWindowLong = self.user32.SetWindowLongPtrW
            self._GetWindowLong.restype = ctypes.c_longlong
            self._SetWindowLong.restype = ctypes.c_longlong
            self._GetWindowLong.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._SetWindowLong.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong]
        else:
            self._GetWindowLong = self.user32.GetWindowLongW
            self._SetWindowLong = self.user32.SetWindowLongW
            self._GetWindowLong.restype = ctypes.c_long
            self._SetWindowLong.restype = ctypes.c_long
            self._GetWindowLong.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._SetWindowLong.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_long]

    def find(self, title: str) -> Optional[int]:
        import ctypes

        hwnd = self.user32.FindWindowW(None, title)
        return int(hwnd) if hwnd else None

    def screen_size(self) -> Tuple[int, int]:
        w = self.user32.GetSystemMetrics(0)
        h = self.user32.GetSystemMetrics(1)
        return (w, h)

    def get_rect(self, hwnd: int) -> Tuple[int, int, int, int]:
        import ctypes

        r = self.RECT()
        self.user32.GetWindowRect(hwnd, ctypes.byref(r))
        return (int(r.left), int(r.top), int(r.right - r.left), int(r.bottom - r.top))

    def set_rect(
        self,
        hwnd: int,
        x: int,
        y: int,
        w: int,
        h: int,
        topmost: bool,
        no_activate: bool,
    ) -> None:
        flags = SWP_FRAMECHANGED | SWP_SHOWWINDOW
        if no_activate:
            flags |= SWP_NOACTIVATE
        z_order = HWND_TOPMOST if topmost else HWND_NOTOPMOST
        self.user32.SetWindowPos(hwnd, z_order, int(x), int(y), int(w), int(h), flags)

    def get_style(self, hwnd: int) -> int:
        return int(self._GetWindowLong(hwnd, GWL_EXSTYLE))

    def set_style(self, hwnd: int, style: int) -> None:
        self._SetWindowLong(hwnd, GWL_EXSTYLE, int(style))


class HudWindow:
    """Manages transitioning a full window to a compact, topmost, non-activating HUD."""

    def __init__(self, title: str, backend: Optional[WindowBackend] = None) -> None:
        self.title = title
        if backend is not None:
            self.backend = backend
        elif sys.platform == "win32":
            try:
                self.backend = WindowsWindowBackend()
            except Exception:
                self.backend = None
        else:
            self.backend = None

        self._active = False
        self._hwnd: Optional[int] = None
        self._orig_rect: Optional[Tuple[int, int, int, int]] = None
        self._orig_style: Optional[int] = None

    @property
    def available(self) -> bool:
        if self.backend is None:
            return False
        return self.backend.find(self.title) is not None

    @property
    def active(self) -> bool:
        return self._active

    def enter(
        self,
        size: Tuple[int, int] = (320, 180),
        corner: str = "bottom-right",
        margin: int = 16,
    ) -> bool:
        """Shrink window to corner HUD with non-activating style and topmost z-order."""
        if self._active:
            return True
        if self.backend is None:
            return False

        hwnd = self.backend.find(self.title)
        if hwnd is None:
            return False

        self._hwnd = hwnd
        self._orig_rect = self.backend.get_rect(hwnd)
        self._orig_style = self.backend.get_style(hwnd)

        # Set extended style to prevent window activation
        new_style = self._orig_style | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        self.backend.set_style(hwnd, new_style)

        # Calculate corner position
        sw, sh = self.backend.screen_size()
        w, h = size
        if corner == "bottom-right":
            x = sw - w - margin
            y = sh - h - margin
        elif corner == "bottom-left":
            x = margin
            y = sh - h - margin
        elif corner == "top-right":
            x = sw - w - margin
            y = margin
        elif corner == "top-left":
            x = margin
            y = margin
        else:
            x = sw - w - margin
            y = sh - h - margin

        self.backend.set_rect(hwnd, x, y, w, h, topmost=True, no_activate=True)
        self._active = True
        return True

    def leave(self) -> None:
        """Restore window to original geometry and style. Always safe and idempotent."""
        if not self._active or self.backend is None or self._hwnd is None:
            return

        try:
            if self._orig_style is not None:
                self.backend.set_style(self._hwnd, self._orig_style)
            if self._orig_rect is not None:
                x, y, w, h = self._orig_rect
                self.backend.set_rect(
                    self._hwnd, x, y, w, h, topmost=False, no_activate=False
                )
        except Exception:
            pass
        finally:
            self._active = False
            self._hwnd = None
            self._orig_rect = None
            self._orig_style = None
