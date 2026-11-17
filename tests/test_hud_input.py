"""Tests for HUD window management, safe OS input backend, and foreground detection."""

import unittest

from foreground import FakeForeground, PANIC_VK, cursor_pos, foreground_window_title, key_is_down
from hud_window import (
    HudWindow,
    FakeWindowBackend,
    WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW,
)
from input_backend import ALLOWED_KEYS, FakeInput, SafeInput


class SafeInputTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeInput(size=(1920, 1080))
        self.time = 1000.0
        self.safe = SafeInput(
            self.fake,
            max_mouse_rate=120,
            max_key_rate=5,
            time_fn=lambda: self.time,
        )

    def test_allow_list_accepts_all_allowed_keys(self):
        for key in ALLOWED_KEYS:
            self.time += 1.0  # Respect rate limit
            self.safe.press(key)
        sent_keys = [args[0] for name, args in self.fake.events if name == "press"]
        self.assertEqual(set(sent_keys), ALLOWED_KEYS)

    def test_allow_list_rejects_disallowed_keys(self):
        disallowed = ["esc", "f5", "enter", "a", "", "ctrl+c", "alt+f4", "🚀", "x" * 200]
        for bad in disallowed:
            with self.assertRaises(ValueError):
                self.safe.press(bad)
        # Nothing should have reached the backend
        self.assertEqual(len(self.fake.events), 0)

    def test_mouse_rate_limiting(self):
        # Fire 1,000 move_to events in 1 simulated second
        for i in range(1000):
            self.time = 1000.0 + (i / 1000.0)
            self.safe.move_to(i, i)

        moves = [e for e in self.fake.events if e[0] == "move_to"]
        # Max 120 mouse events per second
        self.assertLessEqual(len(moves), 121)
        self.assertGreater(len(moves), 100)

    def test_key_rate_limiting(self):
        # Fire 50 key presses in 1 simulated second
        for i in range(50):
            self.time = 1000.0 + (i / 50.0)
            self.safe.press("right")

        presses = [e for e in self.fake.events if e[0] == "press"]
        # Max 5 key events per second
        self.assertLessEqual(len(presses), 6)
        self.assertGreaterEqual(len(presses), 4)

    def test_bounds_clamping(self):
        # Beyond top-left
        self.safe.move_to(-50, -100)
        self.assertEqual(self.fake.cursor_pos(), (0, 0))

        # Beyond bottom-right (1920x1080 -> max index 1919, 1079)
        self.time += 0.1
        self.safe.move_to(3000, 2000)
        self.assertEqual(self.fake.cursor_pos(), (1919, 1079))

        # In-bounds
        self.time += 0.1
        self.safe.move_to(500, 600)
        self.assertEqual(self.fake.cursor_pos(), (500, 600))

    def test_mouse_buttons_and_release_all(self):
        self.safe.mouse_down("left")
        self.assertIn("left", self.safe.buttons_down)

        self.time += 0.1
        self.safe.mouse_down("right")
        self.assertIn("right", self.safe.buttons_down)

        # release_all should clear tracking and release both buttons
        self.safe.release_all()
        self.assertEqual(len(self.safe.buttons_down), 0)
        self.assertEqual(len(self.fake.buttons_down), 0)

        # Calling again is idempotent
        self.safe.release_all()
        self.assertEqual(len(self.safe.buttons_down), 0)

    def test_close_calls_release_all(self):
        self.safe.mouse_down("left")
        self.safe.close()
        self.assertEqual(len(self.safe.buttons_down), 0)

    def test_invalid_mouse_button_raises(self):
        with self.assertRaises(ValueError):
            self.safe.mouse_down("middle")
        with self.assertRaises(ValueError):
            self.safe.mouse_up("extra")


class HudWindowTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeWindowBackend(
            title="Gesture Control",
            hwnd=999,
            screen_size=(1920, 1080),
            rect=(100, 100, 1280, 720),
            style=0x10000000,
        )
        self.hud = HudWindow("Gesture Control", backend=self.backend)

    def test_available_and_active_properties(self):
        self.assertTrue(self.hud.available)
        self.assertFalse(self.hud.active)

        # When window title does not exist
        missing_hud = HudWindow("NonExistentWindow", backend=self.backend)
        self.assertFalse(missing_hud.available)

        # When backend is None
        none_hud = HudWindow("Gesture Control", backend=None)
        self.assertFalse(none_hud.available)

    def test_enter_and_leave_cycle(self):
        orig_rect = self.backend.get_rect(999)
        orig_style = self.backend.get_style(999)

        # Enter HUD (320x180, bottom-right, margin 16)
        ok = self.hud.enter(size=(320, 180), corner="bottom-right", margin=16)
        self.assertTrue(ok)
        self.assertTrue(self.hud.active)

        # Verify new geometry: x = 1920 - 320 - 16 = 1584, y = 1080 - 180 - 16 = 884
        hud_rect = self.backend.get_rect(999)
        self.assertEqual(hud_rect, (1584, 884, 320, 180))

        # Verify extended style added WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        hud_style = self.backend.get_style(999)
        self.assertTrue(bool(hud_style & WS_EX_NOACTIVATE))
        self.assertTrue(bool(hud_style & WS_EX_TOOLWINDOW))

        # Leave HUD restores original geometry and style
        self.hud.leave()
        self.assertFalse(self.hud.active)
        self.assertEqual(self.backend.get_rect(999), orig_rect)
        self.assertEqual(self.backend.get_style(999), orig_style)

        # Second leave is harmless and idempotent
        self.hud.leave()
        self.assertFalse(self.hud.active)

    def test_enter_corners(self):
        for corner, expected in [
            ("bottom-right", (1584, 884, 320, 180)),
            ("bottom-left", (16, 884, 320, 180)),
            ("top-right", (1584, 16, 320, 180)),
            ("top-left", (16, 16, 320, 180)),
        ]:
            self.hud.enter(size=(320, 180), corner=corner, margin=16)
            self.assertEqual(self.backend.get_rect(999), expected)
            self.hud.leave()


class ForegroundDetectionTests(unittest.TestCase):
    def setUp(self):
        self.backend = FakeForeground(
            title="My Presentation - Google Slides",
            cursor=(800, 600),
        )

    def test_foreground_title_and_cursor(self):
        self.assertEqual(
            foreground_window_title(self.backend),
            "My Presentation - Google Slides",
        )
        self.assertEqual(cursor_pos(self.backend), (800, 600))

    def test_panic_key_detection(self):
        self.assertFalse(key_is_down(PANIC_VK, self.backend))
        self.backend.pressed_vks.add(PANIC_VK)
        self.assertTrue(key_is_down(PANIC_VK, self.backend))

    def test_graceful_fallback_on_error(self):
        class BrokenBackend:
            def get_foreground_title(self):
                raise RuntimeError("Win32 error")

            def get_cursor_pos(self):
                raise RuntimeError("Win32 error")

            def key_is_down(self, vk):
                raise RuntimeError("Win32 error")

        broken = BrokenBackend()
        self.assertEqual(foreground_window_title(broken), "")
        self.assertEqual(cursor_pos(broken), (0, 0))
        self.assertFalse(key_is_down(PANIC_VK, broken))


if __name__ == "__main__":
    unittest.main()
