"""Screens registry for GestureApp."""

from typing import TYPE_CHECKING, Dict, Type

from screens.base import (
    CALIBRATE,
    CAMERA,
    CANVAS,
    GAME,
    GESTURES,
    MEDIA,
    MENU,
    SETTINGS,
    VOICE,
    FrameContext,
    Screen,
)
from screens.calibrate import CalibrateScreen
from screens.camera import CameraScreen
from screens.canvas import CanvasScreen
from screens.game import GameScreen
from screens.gestures import GesturesScreen
from screens.media import MediaScreen
from screens.menu import MenuScreen
from screens.settings import SettingsScreen
from screens.voice import VoiceScreen

if TYPE_CHECKING:
    from core.gesture_app import GestureApp

SCREEN_CLASSES: Dict[str, Type[Screen]] = {
    MENU: MenuScreen,
    CANVAS: CanvasScreen,
    CAMERA: CameraScreen,
    MEDIA: MediaScreen,
    GESTURES: GesturesScreen,
    CALIBRATE: CalibrateScreen,
    VOICE: VoiceScreen,
    GAME: GameScreen,
    SETTINGS: SettingsScreen,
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
    "GAME",
    "SETTINGS",
    "MenuScreen",
    "CanvasScreen",
    "CameraScreen",
    "MediaScreen",
    "GesturesScreen",
    "CalibrateScreen",
    "VoiceScreen",
    "GameScreen",
    "SettingsScreen",
    "SCREEN_CLASSES",
    "create_screens",
]
