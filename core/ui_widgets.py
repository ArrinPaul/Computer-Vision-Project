"""Shared design system and drawing primitives for GestureApp screens.

Colors are BGR (OpenCV convention). The palette is a dark, slightly cool
neutral with a single periwinkle accent, designed to sit on top of a live
camera feed without fighting it for attention.
"""

import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from core.interaction import Button, SelectorResult

# --- Palette ---------------------------------------------------------------
SURFACE = (38, 31, 30)        # card / panel fill
SURFACE_HOVER = (53, 40, 38)  # card fill while hovered
BORDER = (74, 61, 58)         # resting border / divider
ACCENT = (255, 140, 108)      # primary accent (periwinkle)
ACCENT_DIM = (170, 95, 74)    # accent at rest (e.g. unfilled track)
SUCCESS = (138, 210, 53)      # confirmation / positive state
TEXT = (245, 243, 242)        # primary text
MUTED = (174, 160, 154)       # secondary / caption text
SHADOW = (8, 7, 7)            # drop-shadow fill

# Backwards-compatible alias: several screens import PANEL for card fill.
PANEL = SURFACE

SWATCHES = ["red", "green", "blue", "yellow", "white"]

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ICON_CACHE: Dict[Tuple[str, int], np.ndarray] = {}

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_TITLE = cv2.FONT_HERSHEY_DUPLEX


# --- Low-level primitives ---------------------------------------------------

def rounded_rect(
    frame: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color,
    thickness: int = -1,
    radius: int = 14,
) -> None:
    """Draw a filled or outlined rectangle with rounded corners."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(frame, (x1 + r, y1), (x2 - r, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(frame, (x1, y1 + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(frame, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(frame, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(frame, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(frame, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(frame, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(frame, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(frame, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def draw_panel(
    frame: np.ndarray,
    rect: Tuple[int, int, int, int],
    radius: int = 18,
    fill: Tuple[int, int, int] = SURFACE,
    border: Tuple[int, int, int] = BORDER,
    alpha: float = 0.88,
    shadow: bool = True,
) -> None:
    """Translucent rounded card with an optional soft drop shadow and a hairline border.

    Only touches the panel's own bounding box (plus shadow offset), not the
    whole frame, and skips the translucency blend entirely when alpha is
    effectively opaque, so repeated per-frame calls (toolbar buttons) stay
    cheap while occasional large overlays (help, toasts) can still be soft.
    """
    x, y, w, h = rect
    h_frame, w_frame = frame.shape[:2]
    pad = 8 if shadow else 0
    rx0, ry0 = max(0, x - pad), max(0, y - pad)
    rx1, ry1 = min(w_frame, x + w + pad), min(h_frame, y + h + pad)
    if rx1 <= rx0 or ry1 <= ry0 or w <= 0 or h <= 0:
        return
    roi = frame[ry0:ry1, rx0:rx1]
    lx0, ly0, lx1, ly1 = x - rx0, y - ry0, x + w - rx0, y + h - ry0

    if shadow:
        overlay = roi.copy()
        rounded_rect(overlay, (lx0 + 4, ly0 + 6), (lx1 + 4, ly1 + 6), SHADOW, -1, radius)
        cv2.addWeighted(overlay, 0.35, roi, 0.65, 0, roi)

    if alpha >= 0.995:
        rounded_rect(roi, (lx0, ly0), (lx1, ly1), fill, -1, radius)
    else:
        overlay = roi.copy()
        rounded_rect(overlay, (lx0, ly0), (lx1, ly1), fill, -1, radius)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    if border is not None:
        rounded_rect(roi, (lx0, ly0), (lx1, ly1), border, 1, radius)


def draw_text(
    frame: np.ndarray,
    text: str,
    org: Tuple[int, int],
    scale: float = 0.6,
    color: Tuple[int, int, int] = TEXT,
    thickness: int = 1,
    font: int = FONT,
    shadow: bool = True,
    align: str = "left",
) -> Tuple[int, int]:
    """Draw legible text over a busy video background. Returns (w, h) of the text."""
    size, _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = org
    if align == "center":
        x -= size[0] // 2
    elif align == "right":
        x -= size[0]
    if shadow:
        cv2.putText(frame, text, (x + 1, y + 1), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
    return size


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


# --- Icons -------------------------------------------------------------------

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
    cx, cy = int(55 * s), int(60 * s)
    rx, ry = int(28 * s), int(42 * s)
    cv2.ellipse(icon, (cx, cy), (rx, ry), 0, 0, 360, (255, 255, 255, 255), 3, cv2.LINE_AA)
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
    x1, y1 = int(18 * s), int(22 * s)
    x2, y2 = int(92 * s), int(72 * s)
    cv2.rectangle(icon, (x1, y1), (x2, y2), (255, 255, 255, 255), 3, cv2.LINE_AA)
    cx = int(55 * s)
    cv2.line(icon, (cx, y2), (cx, int(90 * s)), (255, 255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(icon, (cx, int(90 * s)), (int(35 * s), int(102 * s)), (255, 255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(icon, (cx, int(90 * s)), (int(75 * s), int(102 * s)), (255, 255, 255, 255), 3, cv2.LINE_AA)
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


def make_camera_icon(size: int) -> np.ndarray:
    """A camera glyph, drawn dynamically to match the flat line-art icon set."""
    icon = np.zeros((size, size, 4), np.uint8)
    s = size / 110.0
    rounded_rect(icon, (int(18 * s), int(36 * s)), (int(92 * s), int(84 * s)),
                 (255, 255, 255, 255), 3, radius=int(10 * s))
    cv2.rectangle(icon, (int(38 * s), int(26 * s)), (int(60 * s), int(36 * s)),
                  (255, 255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(icon, (int(55 * s), int(60 * s)), int(17 * s), (255, 255, 255, 255), 3, cv2.LINE_AA)
    cv2.circle(icon, (int(55 * s), int(60 * s)), int(4 * s), (255, 255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(icon, (int(80 * s), int(46 * s)), int(2 * s), (255, 255, 255, 255), -1, cv2.LINE_AA)
    return icon


def make_mic_icon(size: int) -> np.ndarray:
    """A microphone glyph, drawn dynamically to match the flat line-art icon set."""
    icon = np.zeros((size, size, 4), np.uint8)
    s = size / 110.0
    rounded_rect(icon, (int(42 * s), int(16 * s)), (int(68 * s), int(62 * s)),
                 (255, 255, 255, 255), 3, radius=int(13 * s))
    cv2.ellipse(icon, (int(55 * s), int(58 * s)), (int(20 * s), int(16 * s)), 0, 20, 160,
                (255, 255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(icon, (int(55 * s), int(74 * s)), (int(55 * s), int(90 * s)),
             (255, 255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(icon, (int(38 * s), int(90 * s)), (int(72 * s), int(90 * s)),
             (255, 255, 255, 255), 3, cv2.LINE_AA)
    return icon


def make_paint_icon(size: int) -> np.ndarray:
    """A paintbrush glyph, drawn dynamically to match the flat line-art icon set."""
    icon = np.zeros((size, size, 4), np.uint8)
    s = size / 110.0
    cv2.line(icon, (int(55 * s), int(14 * s)), (int(55 * s), int(52 * s)),
             (255, 255, 255, 255), int(5 * s), cv2.LINE_AA)
    cv2.rectangle(icon, (int(47 * s), int(52 * s)), (int(63 * s), int(62 * s)),
                  (255, 255, 255, 255), 3, cv2.LINE_AA)
    tip = np.array([[44, 62], [66, 62], [55, 92]], np.float32) * s
    cv2.fillPoly(icon, [tip.astype(np.int32)], (255, 255, 255, 255), cv2.LINE_AA)
    return icon


_VECTOR_ICONS = {
    "media_icon.png": make_media_icon,
    "mouse_icon.png": make_mouse_icon,
    "presenter_icon.png": make_presenter_icon,
    "game_icon.png": make_game_icon,
    "camera_icon.png": make_camera_icon,
    "mic_icon.png": make_mic_icon,
    "paint_icon.png": make_paint_icon,
}


def get_icon(name: str, size: int = 110, cache: Optional[dict] = None) -> Optional[np.ndarray]:
    """Load or generate an RGBA icon, resizing to size x size.

    Menu icons are drawn as flat line-art glyphs (see _VECTOR_ICONS) so they match
    the rest of the dark, single-accent UI instead of clashing full-color art.
    """
    storage = cache if cache is not None else _ICON_CACHE
    key = (name, size)
    if key in storage:
        return storage[key]

    maker = _VECTOR_ICONS.get(name)
    if maker is not None:
        icon = maker(size)
    else:
        icon = cv2.imread(os.path.join(HERE, "assets", name), cv2.IMREAD_UNCHANGED)
        if icon is not None:
            icon = cv2.resize(icon, (size, size))
            if icon.ndim == 3 and icon.shape[2] == 3:
                icon = cv2.cvtColor(icon, cv2.COLOR_BGR2BGRA)
    storage[key] = icon
    return icon


# --- Composite widgets -------------------------------------------------------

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
        rounded_rect(frame, (x, y), (x + w, y + h), color, -1, radius=10)
        selected = canvas.current_tool.color == color
        border = (255, 255, 255) if selected else BORDER
        rounded_rect(frame, (x, y), (x + w, y + h), border, 3 if selected else 1, radius=10)
    else:
        if hovered:
            rounded_rect(frame, (x - 3, y - 3), (x + w + 3, y + h + 3), ACCENT_DIM, -1, radius=16)
        draw_panel(frame, (x, y, w, h), radius=14, fill=SURFACE_HOVER if hovered else SURFACE,
                   border=ACCENT if hovered else BORDER, alpha=1.0, shadow=False)
        if icon is not None:
            blit(frame, icon, x + (w - icon.shape[1]) // 2, y + 20)
            ty = y + h - 22
        else:
            ty = y + h // 2 + 8
        draw_text(frame, b.label, (x + w // 2, ty), 0.8, TEXT, 2, align="center", shadow=False)
    if hovered and result.progress > 0:  # hold-to-select progress track
        track_y = y + h - 8
        rounded_rect(frame, (x + 6, track_y), (x + w - 6, track_y + 5), ACCENT_DIM, -1, radius=3)
        fill_w = int((w - 12) * result.progress)
        if fill_w > 2:
            rounded_rect(frame, (x + 6, track_y), (x + 6 + fill_w, track_y + 5), ACCENT, -1, radius=3)


def draw_hint(frame: np.ndarray, text: str, height: int) -> None:
    """Draw a bottom-docked hint chip."""
    size, _ = cv2.getTextSize(text, FONT, 0.55, 1)
    pad_x, pad_y = 14, 8
    x0, y0 = 14, height - 70 - size[1] - pad_y
    draw_panel(frame, (x0 - pad_x, y0 - pad_y, size[0] + pad_x * 2, size[1] + pad_y * 2),
               radius=12, fill=SURFACE, border=BORDER, alpha=0.75, shadow=False)
    draw_text(frame, text, (x0, y0 + size[1]), 0.55, MUTED, 1, shadow=False)


def draw_toast(frame: np.ndarray, toast: Tuple[str, float], now: float, width: int) -> None:
    """Draw a centered, fading toast popup message if currently active."""
    text, until = toast
    if not text or now >= until:
        return
    remaining = until - now
    fade = min(1.0, remaining / 0.4) if remaining < 0.4 else 1.0
    size = cv2.getTextSize(text, FONT, 0.8, 2)[0]
    x = (width - size[0]) // 2
    draw_panel(frame, (x - 20, 86, size[0] + 40, size[1] + 32), radius=16,
               fill=SURFACE, border=ACCENT, alpha=0.9 * fade, shadow=True)
    draw_text(frame, text, (x, 86 + size[1] + 12), 0.8, TEXT, 2)


def draw_progress_bar(frame: np.ndarray, progress: float, width: int, height: int) -> None:
    """Draw the activation (dwell-select) progress track near the bottom of the screen."""
    bw, bh = 320, 10
    bx, by = (width - bw) // 2, height - 76
    rounded_rect(frame, (bx, by), (bx + bw, by + bh), ACCENT_DIM, -1, radius=bh // 2)
    fill = int(bw * max(0.0, min(1.0, progress)))
    if fill > bh:
        rounded_rect(frame, (bx, by), (bx + fill, by + bh), ACCENT, -1, radius=bh // 2)
    text = f"Activating… {int(progress * 100)}%"
    draw_text(frame, text, (bx + bw // 2, by - 12), 0.55, TEXT, 1, align="center")
