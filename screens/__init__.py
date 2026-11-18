"""Screens registry for GestureApp."""

from typing import TYPE_CHECKING, Dict, Type

from screens.base import (
    AIR_MOUSE,
    CALIBRATE,
    CAMERA,
    CANVAS,
    GAME,
    GESTURES,
    MEDIA,
    MENU,
    PRESENTER,
    VOICE,
    FrameContext,
    Screen,
)
from screens.air_mouse import AirMouseScreen
from screens.calibrate import CalibrateScreen
from screens.camera import CameraScreen
from screens.canvas import CanvasScreen
from screens.game import GameScreen
from screens.gestures import GesturesScreen
from screens.media import MediaScreen
from screens.menu import MenuScreen
from screens.presenter import PresenterScreen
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
    AIR_MOUSE: AirMouseScreen,
    PRESENTER: PresenterScreen,
    GAME: GameScreen,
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
    "AIR_MOUSE",
    "PRESENTER",
    "GAME",
    "MenuScreen",
    "CanvasScreen",
    "CameraScreen",
    "MediaScreen",
    "GesturesScreen",
    "CalibrateScreen",
    "VoiceScreen",
    "AirMouseScreen",
    "PresenterScreen",
    "GameScreen",
    "SCREEN_CLASSES",
    "create_screens",
]
