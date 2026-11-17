# I1: HUD window, OS input backend, foreground-window info

**Type:** shared infrastructure for the air mouse (02) and presenter mode (03).
**Size:** medium. **Depends on:** nothing (R0 optional). **Blocks:** 02, 03.

## Why this exists

The air mouse and presenter mode both control *other* programs. That cannot work while this app's
big OpenCV window has focus and covers the screen, because:

* Keyboard events (`pyautogui`, arrow keys) go to the **focused** window, which would be this app.
* The real mouse cursor cannot click through a full-screen OpenCV window.
* `cv2.waitKey` only receives keys while its window is focused, so the user could not stop the mode
  from the keyboard.

So those modes run with the app shrunk to a small **always-on-top HUD that never takes focus**, the
real input goes through a small **input backend**, and there is a **global panic key** that works
without focus.

## Goals

1. `hud_window.py`: turn the OpenCV window into a small, topmost, no-activate HUD and restore it.
2. `input_backend.py`: one interface for real mouse/key output with a Windows implementation and a
   fake for tests, with safety limits built in.
3. `foreground.py`: read the title of the foreground window (so presenter mode can show where keys
   will go) and the real cursor position.
4. A global panic key check usable from the main loop.

## Non-goals

* No air mouse or presenter logic here (those are 02 and 03).
* No multi-monitor support (primary monitor only).
* No macOS/Linux implementation: provide the interface and a clear `available == False` fallback.

## Design

### `hud_window.py`

```python
class HudWindow:
    def __init__(self, title: str, backend: "WindowBackend" = None): ...
    @property
    def available(self) -> bool            # False on non-Windows or if the window cannot be found
    def enter(self, size=(320, 180), corner="bottom-right", margin=16) -> bool
    def leave(self) -> None                # restores size, position, style
    @property
    def active(self) -> bool
```

* Find the native handle with `FindWindowW(None, title)` via `ctypes.windll.user32`.
* `enter`: remember `GetWindowRect` and the extended style; set `WS_EX_NOACTIVATE |
  WS_EX_TOOLWINDOW` (hides from Alt-Tab) with `SetWindowLongPtrW`; `SetWindowPos(HWND_TOPMOST,
  x, y, w, h, SWP_NOACTIVATE | SWP_FRAMECHANGED)`; also `cv2.setWindowProperty(title,
  cv2.WND_PROP_TOPMOST, 1)` as a fallback.
* `leave`: restore rect/style, remove topmost. **Must be idempotent and called from `finally`.**
* All Win32 calls live behind a `WindowBackend` object (`find`, `get_rect`, `set_rect`, `get_style`,
  `set_style`, `set_topmost`) so tests use a fake. The real one is only constructed when
  `sys.platform == "win32"`.
* The HUD renders a **scaled-down copy** of the app frame (the main loop passes the same frame, the
  window just becomes smaller; OpenCV scales the image). Keep text legible at 320x180: HUD modes
  draw a dedicated compact view (see 02/03), not the full-size UI.

### `input_backend.py`

```python
class InputBackend(Protocol):
    def screen_size(self) -> Tuple[int, int]
    def cursor_pos(self) -> Tuple[int, int]
    def move_to(self, x: int, y: int) -> None
    def mouse_down(self, button: str) -> None       # "left" | "right"
    def mouse_up(self, button: str) -> None
    def scroll(self, clicks: int) -> None           # positive = up
    def press(self, key: str) -> None               # allow-listed keys only
    def release_all(self) -> None                   # mouse buttons up; always safe to call

class WindowsInput:   # ctypes SendInput / SetCursorPos / GetCursorPos / GetSystemMetrics
class FakeInput:      # records events in a list, simulates cursor position; for tests
```

Required behavior of **every** backend (enforce in a shared wrapper `SafeInput(backend)`):

* **Key allow-list** (constant `ALLOWED_KEYS`): `right, left, up, down, pageup, pagedown, home,
  end, b, w, period`. `f5` and `esc` are **not** in the default list (presenter opt-in, see 03).
  Anything else raises `ValueError` and sends nothing. There is no way to type text.
* **Rate limit:** at most 120 mouse events per second and 5 key presses per second; extra events
  are dropped (not queued).
* **Button bookkeeping:** remember which buttons are down; `release_all()` releases them; the
  wrapper calls it on `close()`.
* **Bounds:** `move_to` clamps to the screen.
* DPI: call `SetProcessDpiAwareness(2)` (or `SetProcessDPIAware`) once so coordinates are real
  pixels; use `GetSystemMetrics(SM_CXSCREEN/SM_CYSCREEN)` for the size.
* Do **not** use `pyautogui` here (it adds a 0.1 s pause per call and has a corner fail-safe that
  would trigger while the cursor is moved by the hand).

### `foreground.py`

```python
def foreground_window_title(backend=None) -> str      # "" if unknown
def cursor_pos(backend=None) -> Tuple[int, int]
def key_is_down(vk: int, backend=None) -> bool        # GetAsyncKeyState, works without focus
PANIC_VK = 0x7B   # F12
```

The main loop should poll `key_is_down(PANIC_VK)` once per frame **only while a HUD mode is active**
and tell the active mode to stop.

## Tasks

1. Write the three modules with fakes first, then the Windows backends.
2. Add `tests/test_hud_input.py` (see below).
3. Add a small **manual QA script** `scripts/hud_demo.py`: shrinks the window to a HUD for 10 s,
   prints foreground window titles every second, moves the real cursor in a slow circle for 3 s
   (with a 3-second countdown and F12 abort), then restores everything. This is for a human to run;
   never run it from tests or CI.
4. Document F12 and the HUD in the README (a short "HUD modes" paragraph, expanded by 02/03).

## Tests (all with fakes)

* `SafeInput`: allow-list accepts each allowed key and rejects `esc`, `f5`, `enter`, `a`, `""`,
  `"ctrl+c"`, unicode, very long strings; nothing is sent for rejected keys.
* Rate limit: 1,000 `move_to` in one second send at most 120; keys at most 5/s; time is injected.
* Bounds clamping at all four edges and negative values.
* `release_all` releases exactly the buttons that are down; `close()` calls it; calling it twice is
  harmless; it is called even if an exception happens in the caller (test via `try/finally` usage).
* `HudWindow` with a fake `WindowBackend`: `enter` saves the original rect/style and applies the
  new ones; `leave` restores them exactly; `leave` twice is harmless; `enter` when the window is
  not found returns False and changes nothing; `available` is False when the backend is None.
* `foreground_window_title` returns "" on failure instead of raising.
* Sabotage: remove an allowed-key check, the rate limit and the `release_all` in `close`; each must
  fail a test.

## Acceptance criteria

- [ ] All new tests pass; the full suite still passes.
- [ ] No test touches the real OS (verify by running the suite with the Windows backends replaced by
      a class that raises on any call).
- [ ] `WindowsInput` is only constructed on `win32`; importing the modules on other platforms works.
- [ ] Manual QA (human): HUD appears bottom-right, stays on top, does not steal focus (click into
      Notepad, type, the HUD does not take focus), F12 detected from another app, window restored
      to its original size and position, cursor circle works, nothing stays pressed.

## Risks and open questions

* **Foreground stealing rules.** The no-activate style should prevent the HUD from taking focus,
  but verify on real Windows 11 with `scripts/hud_demo.py`. If a given OpenCV build re-activates the
  window on every `imshow`, fall back to `SetWindowPos(..., SWP_NOACTIVATE)` after each show.
* **Elevated windows** ignore injected input; document it.
* **`SendInput` vs `SetCursorPos`:** `SetCursorPos` is simplest for moving; use `SendInput` for
  buttons and wheel.
* Open: should the panic key be configurable? Default F12, add a `settings.json` key later if asked.
