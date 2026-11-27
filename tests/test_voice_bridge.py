"""Tests for Voice-Gesture Bridge grammar, validation, and lifecycle."""

import os
import sys
import unittest
from typing import Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voice.voice_bridge import (
    BRIDGE_TOOL_SPECS,
    AppCommand,
    VoiceBridge,
    normalize_text,
    parse_command,
    parse_number,
    validate_bridge_command,
)
from voice.voice_tools import TOOL_SPECS


class FakeRecognizer:
    def __init__(self, result: Optional[str] = "undo", status: str = "success", delay: float = 0.0):
        self.result = result
        self.status = status
        self.delay = delay
        self.calls = 0

    def recognize_speech(self) -> Tuple[Optional[str], str]:
        import time
        self.calls += 1
        if self.delay > 0:
            time.sleep(self.delay)
        return self.result, self.status


class VoiceBridgeGrammarTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize_text("  Hey Jarvis, please UNDO!  "), "undo")
        self.assertEqual(normalize_text("could you change color to blue?"), "change color to blue")
        self.assertEqual(normalize_text(""), "")
        self.assertEqual(normalize_text(None), "")

    def test_parse_number(self):
        self.assertEqual(parse_number("5"), 5)
        self.assertEqual(parse_number("five"), 5)
        self.assertEqual(parse_number("twenty five"), 25)
        self.assertEqual(parse_number("fifty"), 50)
        self.assertIsNone(parse_number("51"))
        self.assertIsNone(parse_number("banana"))

    def test_navigation_commands(self):
        cmd = parse_command("help")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.name, "help")

        cmd = parse_command("back")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.name, "back")

        cmd = parse_command("go to canvas")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.name, "go_to")
        self.assertEqual(cmd.args.get("mode"), "canvas")

        cmd = parse_command("open camera")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.name, "go_to")
        self.assertEqual(cmd.args.get("mode"), "camera")

        cmd = parse_command("switch to media")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.name, "go_to")
        self.assertEqual(cmd.args.get("mode"), "media")

        cmd = parse_command("menu")
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.name, "go_to")
        self.assertEqual(cmd.args.get("mode"), "menu")

    def test_canvas_commands(self):
        self.assertEqual(parse_command("undo").name, "canvas_undo")
        self.assertEqual(parse_command("redo").name, "canvas_redo")
        self.assertEqual(parse_command("clear canvas").name, "canvas_clear")
        self.assertEqual(parse_command("save drawing").name, "canvas_save")
        self.assertEqual(parse_command("identify").name, "canvas_identify")

        cmd_col = parse_command("color blue")
        self.assertIsNotNone(cmd_col)
        self.assertEqual(cmd_col.name, "canvas_color")
        self.assertEqual(cmd_col.args.get("color"), "blue")

        cmd_red = parse_command("red")
        self.assertIsNotNone(cmd_red)
        self.assertEqual(cmd_red.name, "canvas_color")
        self.assertEqual(cmd_red.args.get("color"), "red")

        cmd_bigger = parse_command("bigger")
        self.assertEqual(cmd_bigger.name, "canvas_size")
        self.assertEqual(cmd_bigger.args.get("delta"), 3)

        cmd_smaller = parse_command("smaller")
        self.assertEqual(cmd_smaller.name, "canvas_size")
        self.assertEqual(cmd_smaller.args.get("delta"), -3)

        cmd_size = parse_command("pen size 12")
        self.assertEqual(cmd_size.name, "canvas_size")
        self.assertEqual(cmd_size.args.get("size"), 12)

        cmd_size_word = parse_command("pen size five")
        self.assertEqual(cmd_size_word.name, "canvas_size")
        self.assertEqual(cmd_size_word.args.get("size"), 5)

    def test_camera_commands(self):
        self.assertEqual(parse_command("take a photo").name, "camera_capture")
        self.assertEqual(parse_command("capture").name, "camera_capture")
        self.assertEqual(parse_command("continuous on").name, "camera_continuous")
        self.assertEqual(parse_command("continuous on").args.get("state"), "on")
        self.assertEqual(parse_command("continuous off").args.get("state"), "off")

    def test_media_commands(self):
        self.assertEqual(parse_command("next track").name, "media_next")
        self.assertEqual(parse_command("previous").name, "media_prev")
        self.assertEqual(parse_command("play").name, "media_play_pause")
        self.assertEqual(parse_command("volume up").name, "media_vol_up")
        self.assertEqual(parse_command("volume down").name, "media_vol_down")
        self.assertEqual(parse_command("mute").name, "media_mute")

    def test_unknown_command(self):
        self.assertIsNone(parse_command("what is the weather in Paris"))
        self.assertIsNone(parse_command("open calculator"))


class VoiceBridgeValidationTests(unittest.TestCase):
    def test_tool_specs_disjoint(self):
        bridge_names = {t["name"] for t in BRIDGE_TOOL_SPECS}
        sys_names = {t["name"] for t in TOOL_SPECS}
        # The bridge tools MUST be isolated and never share names with OS-controlling tools
        self.assertTrue(bridge_names.isdisjoint(sys_names))

    def test_validate_bridge_command_valid(self):
        cmd = validate_bridge_command({"command": "canvas_undo"})
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.name, "canvas_undo")

        cmd = validate_bridge_command({"command": "canvas_color", "color": "green"})
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.name, "canvas_color")
        self.assertEqual(cmd.args.get("color"), "green")

        cmd = validate_bridge_command({"command": "canvas_size", "size": 60})
        self.assertIsNotNone(cmd)
        self.assertEqual(cmd.args.get("size"), 50)  # clamped

    def test_validate_bridge_command_invalid(self):
        self.assertIsNone(validate_bridge_command(None))
        self.assertIsNone(validate_bridge_command({}))
        self.assertIsNone(validate_bridge_command({"command": "open_application"}))
        self.assertIsNone(validate_bridge_command({"command": "canvas_color", "color": "purple"}))


class VoiceBridgeLifecycleTests(unittest.TestCase):
    def test_lazy_initialization(self):
        factory_calls = 0

        def factory():
            nonlocal factory_calls
            factory_calls += 1
            return FakeRecognizer()

        bridge = VoiceBridge(recognizer_factory=factory)
        # Recognizer must NOT be instantiated during __init__
        self.assertEqual(factory_calls, 0)
        self.assertTrue(bridge.available)

        # Triggered on first start_listening
        bridge.start_listening(100.0, "canvas")
        self.assertEqual(factory_calls, 1)
        bridge.cancel()

    def test_voice_screen_owns_microphone(self):
        bridge = VoiceBridge(recognizer_factory=lambda: FakeRecognizer())
        ok, reason = bridge.start_listening(100.0, "voice")
        self.assertFalse(ok)
        self.assertIn("Voice screen owns the microphone", reason)

    def test_successful_listen_and_poll(self):
        import time
        bridge = VoiceBridge(recognizer_factory=lambda: FakeRecognizer(result="take a photo"))
        ok, _ = bridge.start_listening(100.0, "camera")
        self.assertTrue(ok)
        self.assertTrue(bridge.listening)

        # Poll until result available
        for _ in range(50):
            res = bridge.poll(100.5)
            if res is not None:
                break
            time.sleep(0.01)

        self.assertIsNotNone(res)
        text, status = res
        self.assertEqual(text, "take a photo")
        self.assertEqual(status, "success")
        self.assertFalse(bridge.listening)

        # Subsequent poll returns None
        self.assertIsNone(bridge.poll(101.0))

    def test_cancel_discards_late_result(self):
        import time
        bridge = VoiceBridge(recognizer_factory=lambda: FakeRecognizer(result="clear", delay=0.05))
        ok, _ = bridge.start_listening(100.0, "canvas")
        self.assertTrue(ok)

        # Cancel immediately
        bridge.cancel()
        self.assertFalse(bridge.listening)

        # Wait for thread to finish
        time.sleep(0.08)

        # Poll should return None because session was cancelled
        self.assertIsNone(bridge.poll(100.2))


if __name__ == "__main__":
    unittest.main()
