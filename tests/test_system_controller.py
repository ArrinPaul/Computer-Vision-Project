"""The volume interface must be found with both the current and the older pycaw."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from core.system_controller import SystemController
except Exception as e:  # pycaw/pyautogui are Windows-only dependencies
    SystemController = None
    SKIP_REASON = str(e)


class NewPycawDevice:
    """What current pycaw returns: no .Activate, but .EndpointVolume."""

    def __init__(self):
        self.EndpointVolume = object()


class OldPycawDevice:
    """What older pycaw returned: a COM device with .Activate."""

    def Activate(self, iid, context, params):
        raise RuntimeError("the old route was used")


@unittest.skipIf(SystemController is None, "system_controller needs pycaw and pyautogui")
class VolumeInterfaceTests(unittest.TestCase):
    def test_current_pycaw_wrapper_is_used_through_endpointvolume(self):
        device = NewPycawDevice()
        self.assertIs(SystemController.endpoint_volume_from(device), device.EndpointVolume)

    def test_older_com_device_falls_back_to_activate(self):
        with self.assertRaisesRegex(RuntimeError, "old route"):
            SystemController.endpoint_volume_from(OldPycawDevice())

    def test_setup_returns_none_instead_of_raising_when_audio_is_missing(self):
        ctl = SystemController.__new__(SystemController)  # skip __init__ (no audio needed)
        from core import system_controller

        original = system_controller.AudioUtilities
        try:
            class Broken:
                @staticmethod
                def GetSpeakers():
                    raise OSError("no audio device")

            system_controller.AudioUtilities = Broken
            self.assertIsNone(ctl.setup_volume_control())
        finally:
            system_controller.AudioUtilities = original


if __name__ == "__main__":
    unittest.main()
