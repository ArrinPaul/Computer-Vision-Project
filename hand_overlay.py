"""Drawing helpers for the hand skeleton, the cursor and the info panel.
Landmarks are normalized (0-1) [x, y, z] lists, as produced by HandTrackerEnhanced.
"""

from typing import Optional, Sequence, Tuple

import cv2

# Landmark pairs that make up the hand "pipelines": thumb, four fingers, palm.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm edge
]

THUMB_TIP, INDEX_TIP = 4, 8
FINGERTIPS = (12, 16, 20)

LINE_COLOR = (0, 255, 0)
INDEX_COLOR = (0, 0, 255)      # BGR red
THUMB_COLOR = (255, 0, 0)      # BGR blue
TIP_COLOR = (0, 255, 255)      # yellow
DOT_COLOR = (255, 255, 255)


def draw_hand_skeleton(frame, landmarks: Sequence[Sequence[float]]) -> None:
    """Draw the connecting lines and landmark dots of one hand on `frame`."""
    if not landmarks or len(landmarks) < 21:
        return
    h, w = frame.shape[:2]
    pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], LINE_COLOR, 2, cv2.LINE_AA)

    for i, p in enumerate(pts):
        if i == INDEX_TIP:
            color, radius = INDEX_COLOR, 8
        elif i == THUMB_TIP:
            color, radius = THUMB_COLOR, 8
        elif i in FINGERTIPS:
            color, radius = TIP_COLOR, 6
        else:
            color, radius = DOT_COLOR, 4
        cv2.circle(frame, p, radius + 2, (0, 0, 0), 2, cv2.LINE_AA)  # outline
        cv2.circle(frame, p, radius, color, -1, cv2.LINE_AA)


def draw_cursor(
    frame,
    pos: Tuple[int, int],
    confidence: float,
    pinching: bool,
    drawing: bool = False,
    hold_progress: float = 0.0,
) -> None:
    """Round cursor coloured by tracking confidence, with a PINCH tag and a
    ring that fills while the cursor is held on a button."""
    x, y = pos
    if confidence > 0.8:
        color = (0, 255, 0)
    elif confidence > 0.5:
        color = (0, 255, 255)
    else:
        color = (0, 0, 255)

    cv2.circle(frame, (x, y), 17, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 12, color, 3, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 7, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)

    if pinching:
        cv2.circle(frame, (x, y), 27, (255, 0, 255), 2, cv2.LINE_AA)
        if not drawing:
            cv2.putText(frame, "PINCH", (x - 30, y - 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 0, 255), 2, cv2.LINE_AA)
    if hold_progress > 0:
        cv2.ellipse(frame, (x, y), (34, 34), -90, 0, int(360 * hold_progress),
                    (245, 135, 66), 4, cv2.LINE_AA)


def draw_info_panel(
    frame,
    gesture: str,
    confidence: float,
    handedness: Optional[str],
    origin: Optional[Tuple[int, int]] = None,
) -> None:
    """Small 'Hand Tracking Info' box (bottom-left by default)."""
    h = frame.shape[0]
    w_panel, h_panel = 250, 110
    x, y = origin or (10, h - h_panel - 10)
    cv2.rectangle(frame, (x, y), (x + w_panel, y + h_panel), (30, 30, 30), -1)
    cv2.rectangle(frame, (x, y), (x + w_panel, y + h_panel), (100, 100, 100), 2)
    cv2.putText(frame, "Hand Tracking Info", (x + 10, y + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    lines = [f"Gesture: {gesture}", f"Confidence: {confidence:.2f}"]
    if handedness:
        lines.append(f"Hand: {handedness}")
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (x + 10, y + 52 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
