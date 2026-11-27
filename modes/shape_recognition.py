"""Offline shape guess for a drawing, using OpenCV contours only (no model,
no network). Ported from the original canvas module."""

from typing import Tuple

import cv2
import numpy as np

# Below this contour area (pixels) the drawing is too small to classify.
MIN_AREA = 500


def detect_shape(canvas_bgr: np.ndarray) -> Tuple[str, float]:
    """Return (shape_name, confidence 0-1) for the largest shape on a canvas
    whose background is black. Names: empty, small_shape, circle, triangle,
    square, rectangle, star, complex_shape, polygon."""
    if canvas_bgr is None or canvas_bgr.size == 0:
        return "empty", 0.0

    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)
    # A hand-drawn loop never closes exactly. Bridge small gaps (about 2% of the
    # canvas width) so a nearly closed circle is measured as a ring, not as a
    # thin open curve.
    k = max(9, int(0.02 * max(gray.shape)) | 1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "empty", 0.0

    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    if area < MIN_AREA:
        return "small_shape", 0.5

    perimeter = cv2.arcLength(contour, True)
    vertices = len(cv2.approxPolyDP(contour, 0.02 * perimeter, True))
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / hull_area if hull_area > 0 else 0
    _, _, w, h = cv2.boundingRect(contour)
    aspect_ratio = w / h if h > 0 else 1
    circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0

    # Corners are decided first: a square's circularity (0.785) is high enough
    # to be mistaken for a circle if circularity were checked before corners.
    if vertices == 3:
        return "triangle", 0.8
    if vertices == 4:
        if 0.8 <= aspect_ratio <= 1.2:
            return "square", 0.85
        return "rectangle", 0.8
    if circularity > 0.7:
        return "circle", min(0.9, circularity)
    if vertices > 6 and circularity > 0.5:
        return "star", 0.7
    if solidity < 0.8:
        return "complex_shape", 0.6
    return "polygon", 0.5
