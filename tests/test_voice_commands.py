"""CommandProcessor tests. Heavy hardware/audio modules are stubbed, so these
run anywhere with no webcam, microphone or Windows APIs."""

import importlib
import os
import sys
import time
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_voice_module():
    sys.path.insert(0, ROOT)
    names = [
        "cv2", "speech_recognition", "numpy", "gtts", "pygame",
        "system_controller", "llm_service", "utils",
    ]
    stubs = {n: mock.MagicMock() for n in names}
    stubs["utils"] = types.SimpleNamespace(
        load_icon=None, overlay_image=None, is_point_in_rect=None
    )
    stubs["core.system_controller"] = types.SimpleNamespace(SystemController=object)
    stubs["voice.llm_service"] = types.SimpleNamespace(LLMService=object)
    with mock.patch.dict(sys.modules, stubs):
        sys.modules.pop("voice.voice_assistant", None)
        return importlib.import_module("voice.voice_assistant")


voice = _load_voice_module()


class CommandProcessorTests(unittest.TestCase):
    def setUp(self):
        self.system = mock.MagicMock()
        self.cp = voice.CommandProcessor(self.system)

    def test_exact_word_matching(self):
        # "reopen"/"display" contain "open"/"play" but are not those commands
        self.assertIsNone(self.cp.handle_system_command("reopen notepad"))
        self.assertIsNone(self.cp.handle_system_command("display the weather"))
        self.assertIsNone(self.cp.handle_system_command("play me a song"))
        self.system.open_application.assert_not_called()

    def test_open_runs_immediately(self):
        self.cp.handle_system_command("open notepad")
        self.system.open_application.assert_called_once_with("notepad")

    def test_previously_broken_phrases_now_work(self):
        self.cp.handle_system_command("take screenshot")
        self.system.take_screenshot.assert_called_once()
        self.cp.handle_system_command("set volume to 40%")
        self.system.set_volume.assert_called_once_with(40)
        self.cp.handle_system_command("right click")
        self.system.click.assert_called_once_with("right")

    def test_close_needs_confirmation(self):
        reply = self.cp.handle_system_command("close chrome.exe")
        self.assertIn("confirm", reply.lower())
        self.system.close_application.assert_not_called()
        self.cp.handle_system_command("confirm")
        self.system.close_application.assert_called_once_with("chrome.exe")

    def test_cancel_and_unrelated_speech_drop_pending(self):
        self.cp.handle_system_command("lock pc")
        self.assertEqual(self.cp.handle_system_command("cancel"), "Cancelled")
        self.cp.handle_system_command("confirm")
        self.system.lock_pc.assert_not_called()

        self.cp.handle_system_command("type hello")
        self.assertIsNone(self.cp.handle_system_command("what time is it"))
        self.cp.handle_system_command("confirm")
        self.system.type_text.assert_not_called()

    def test_confirmation_expires(self):
        self.cp.confirmation_timeout = 0.01
        self.cp.handle_system_command("lock pc")
        time.sleep(0.05)
        self.assertIsNone(self.cp.handle_system_command("confirm"))
        self.system.lock_pc.assert_not_called()

    def test_bare_confirm_without_pending_goes_to_llm(self):
        self.assertIsNone(self.cp.handle_system_command("yes"))


if __name__ == "__main__":
    unittest.main()
