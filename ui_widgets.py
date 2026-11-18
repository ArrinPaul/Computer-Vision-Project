"""Shared UI widgets and drawing functions for GestureApp screens."""

import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from interaction import Button, SelectorResult

# Color palette (BGR)
ACCENT = (245, 135, 66)
TEXT = (235, 235, 235)
MUTED = (160, 160, 160)
PANEL = (48, 48, 48)

APP_TITLE = "AI Gesture Control System"
SWATCHES = ["red", "green", "blue", "yellow", "white"]

HERE = os.path.dirname(os.path.abspath(__file__))
_ICON_CACHE: Dict[Tuple[str, int], np.ndarray] = {}


def blit(frame: np.ndarray, icon: Optional[np.ndarray], x: int, y: int) -> None:
    """Alpha-blend an RGBA icon onto a BGR frame in-place."""
    if icon is None:
        return
    h, w = icon.shape[:2]
    if x < 0 or y < 0 or y + h > frame.shape[0] or x + w > frame.shape[1]:
        return
    alpha = icon[:, :, 3:4].astype(np.float32) / 255.0
    region = frame[y : y + h, x : x + w].astype(np.float32)
    frame[y : y + h, x : x + w] = (alpha * icon[:, :, :3] + (1 - alpha) * region).astype(np.uint8)


def make_media_icon(size: int) -> np.ndarray:
    """A play-and-pause glyph, drawn dynamically because there is no asset file for it."""
    icon = np.zeros((size, size, 4), np.uint8)
    s = size / 110.0
    tri = np.array([[22, 25], [22, 85], [66, 55]], np.float32) * s
    cv2.fillPoly(icon, [tri.astype(np.int32)], (255, 255, 255, 255), cv2.LINE_AA)
    for x in (74, 90):
        cv2.rectangle(
            icon,
            (int(x * s), int(28 * s)),
            (int((x + 8) * s), int(82 * s)),
            (255, 255, 255, 255),
            -1,
        )
    return icon


def make_mouse_icon(size: int) -> np.ndarray:
    """A computer mouse glyph, drawn dynamically."""
    icon = np.zeros((size, size, 4), np.uint8)
    s = size / 110.0
    # Rounded mouse body
    cx, cy = int(55 * s), int(60 * s)
    rx, ry = int(28 * s), int(42 * s)
    cv2.ellipse(icon, (cx, cy), (rx, ry), 0, 0, 360, (255, 255, 255, 255), 3, cv2.LINE_AA)
    # Scroll wheel / divider line
    top_y = cy - ry
    cv2.line(icon, (cx, top_y), (cx, cy - int(10 * s)), (255, 255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(
        icon,
        (cx - int(3 * s), cy - int(24 * s)),
        (cx + int(3 * s), cy - int(10 * s)),
        (255, 255, 255, 255),
        -1,
    )
    return icon


def make_presenter_icon(size: int) -> np.ndarray:
    """A slide projector screen glyph, drawn dynamically."""
    icon = np.zeros((size, size, 4), np.uint8)
    s = size / 110.0
    # Slide screen frame
    x1, y1 = int(18 * s), int(22 * s)
    x2, y2 = int(92 * s), int(72 * s)
    cv2.rectangle(icon, (x1, y1), (x2, y2), (255, 255, 255, 255), 3, cv2.LINE_AA)
    # Tripod stand
    cx = int(55 * s)
    cv2.line(icon, (cx, y2), (cx, int(90 * s)), (255, 255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(icon, (cx, int(90 * s)), (int(35 * s), int(102 * s)), (255, 255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(icon, (cx, int(90 * s)), (int(75 * s), int(102 * s)), (255, 255, 255, 255), 3, cv2.LINE_AA)
    # Slide chart line inside
    cv2.line(icon, (int(30 * s), int(52 * s)), (int(50 * s), int(38 * s)), (255, 255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(icon, (int(50 * s), int(38 * s)), (int(80 * s), int(58 * s)), (255, 255, 255, 255), 2, cv2.LINE_AA)
    return icon


def make_game_icon(size: int) -> np.ndarray:
    """A game controller glyph, drawn dynamically."""
    icon = np.zeros((size, size, 4), np.uint8)
    s = size / 110.0
    cx, cy = int(55 * s), int(55 * s)
    cv2.ellipse(icon, (cx, cy), (int(42 * s), int(26 * s)), 0, 0, 360, (255, 255, 255, 255), 3, cv2.LINE_AA)
    dx, dy = int(36 * s), cy
    cv2.line(icon, (dx - int(8 * s), dy), (dx + int(8 * s), dy), (255, 255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(icon, (dx, dy - int(8 * s)), (dx, dy + int(8 * s)), (255, 255, 255, 255), 3, cv2.LINE_AA)
    bx = int(74 * s)
    cv2.circle(icon, (bx, cy - int(6 * s)), int(3 * s), (255, 255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(icon, (bx, cy + int(6 * s)), int(3 * s), (255, 255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(icon, (bx - int(6 * s), cy), int(3 * s), (255, 255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(icon, (bx + int(6 * s), cy), int(3 * s), (255, 255, 255, 255), -1, cv2.LINE_AA)
    return icon


def get_icon(name: str, size: int = 110, cache: Optional[dict] = None) -> Optional[np.ndarray]:
    """Load or generate an RGBA icon, resizing to size x size."""
    storage = cache if cache is not None else _ICON_CACHE
    key = (name, size)
    if key in storage:
        return storage[key]

    icon = cv2.imread(os.path.join(HERE, "assets", name), cv2.IMREAD_UNCHANGED)
    if icon is not None:
        icon = cv2.resize(icon, (size, size))
        if icon.ndim == 3 and icon.shape[2] == 3:
            icon = cv2.cvtColor(icon, cv2.COLOR_BGR2BGRA)
    if icon is None and name == "media_icon.png":
        icon = make_media_icon(size)
    elif icon is None and name == "mouse_icon.png":
        icon = make_mouse_icon(size)
    elif icon is None and name == "presenter_icon.png":
        icon = make_presenter_icon(size)
    elif icon is None and name == "game_icon.png":
        icon = make_game_icon(size)
    storage[key] = icon
    return icon


def draw_button(
    frame: np.ndarray,
    b: Button,
    result: SelectorResult,
    icon: Optional[np.ndarray] = None,
    canvas=None,
) -> None:
    """Draw a standard or color swatch button with dwell progress."""
    x, y, w, h = b.rect
    hovered = result.hovered == b.id
    is_swatch = b.id.startswith("color:")
    if is_swatch and canvas is not None:
        color = canvas.color_picker.PALETTE[b.label]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
        selected = canvas.current_tool.color == color
        border = (255, 255, 255) if selected else (90, 90, 90)
        cv2.rectangle(frame, (x, y), (x + w, y + h), border, 3 if selected else 1)
    else:
        cv2.rectangle(frame, (x, y), (x + w, y + h), PANEL, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), ACCENT if hovered else (100, 100, 100), 2)
        if icon is not None:
            blit(frame, icon, x + (w - icon.shape[1]) // 2, y + 20)
            ty = y + h - 22
        else:
            ty = y + h // 2 + 8
        size = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
        cv2.putText(
            frame,
            b.label,
            (x + (w - size[0]) // 2, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            TEXT,
            2,
            cv2.LINE_AA,
        )
    if hovered and result.progress > 0:  # hold-to-select progress bar
        cv2.rectangle(frame, (x, y + h - 6), (x + int(w * result.progress), y + h), ACCENT, -1)


def draw_hint(frame: np.ndarray, text: str, height: int) -> None:
    """Draw a bottom-docked hint line."""
    cv2.putText(
        frame,
        text,
        (14, height - 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        MUTED,
        1,
        cv2.LINE_AA,
    )


def draw_toast(frame: np.ndarray, toast: Tuple[str, float], now: float, width: int) -> None:
    """Draw a centered toast popup message if currently active."""
    text, until = toast
    if text and now < until:
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        x = (width - size[0]) // 2
        cv2.rectangle(frame, (x - 14, 90), (x + size[0] + 14, 90 + size[1] + 24), PANEL, -1)
        cv2.putText(
            frame,
            text,
            (x, 90 + size[1] + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            TEXT,
            2,
            cv2.LINE_AA,
        )


def draw_progress_bar(frame: np.ndarray, progress: float, width: int, height: int) -> None:
    """Draw the activation progress bar on the menu screen."""
    bw, bh = 300, 20
    bx, by = (width - bw) // 2, height - 80
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (60, 60, 60), -1)
    fill = int(bw * progress)
    if fill > 0:
        t = np.linspace(0.0, 1.0, fill)
        bar = np.zeros((bh, fill, 3), dtype=np.uint8)
        bar[:, :, 0] = (100 * t).astype(np.uint8)
        bar[:, :, 1] = 255
        bar[:, :, 2] = (50 * t).astype(np.uint8)
        frame[by : by + bh, bx : bx + fill] = bar
    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (120, 120, 120), 2)
    text = f"Activating... {int(progress * 100)}%"
    ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
    cv2.putText(
        frame,
        text,
        ((width - ts[0]) // 2, by - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
