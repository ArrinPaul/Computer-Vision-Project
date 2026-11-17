"""Screens registry for GestureApp."""

from typing import TYPE_CHECKING, Dict, Type

from screens.base import (
    CALIBRATE,
    CAMERA,
    CANVAS,
    GESTURES,
    MEDIA,
    MENU,
    VOICE,
    FrameContext,
    Screen,
)
from screens.calibrate import CalibrateScreen
from screens.camera import CameraScreen
from screens.canvas import CanvasScreen
from screens.gestures import GesturesScreen
from screens.media import MediaScreen
from screens.menu import MenuScreen
from screens.voice import VoiceScreen

if TYPE_CHECKING:
    from gesture_app import GestureApp

SCREEN_CLASSES: Dict[str, Type[Screen]] = {
    MENU: MenuScreen,
    CANVAS: CanvasScreen,
    CAMERA: CameraScreen,
    MEDIA: MediaScreen,
    GESTURES: GesturesScreen,
    CALIBRATE: CalibrateScreen,
    VOICE: VoiceScreen,
}


def create_screens(app: "GestureApp") -> Dict[str, Screen]:
    """Instantiate all registered screens for a GestureApp."""
    return {mode: cls(app) for mode, cls in SCREEN_CLASSES.items()}


__all__ = [
    "Screen",
    "FrameContext",
    "MENU",
    "CANVAS",
    "CAMERA",
    "VOICE",
    "CALIBRATE",
    "MEDIA",
    "GESTURES",
    "MenuScreen",
    "CanvasScreen",
    "CameraScreen",
    "MediaScreen",
    "GesturesScreen",
    "CalibrateScreen",
    "VoiceScreen",
    "SCREEN_CLASSES",
    "create_screens",
]
