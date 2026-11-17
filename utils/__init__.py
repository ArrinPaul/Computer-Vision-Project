"""
Utility module initialization
"""

import cv2
import numpy as np
import os
import urllib.request

from .coordinate_utils import *
from .gesture_utils import *


def download_assets():
    """Download UI asset icons"""
    assets = {
        "mic_icon.png": "https://github.com/microsoft/fluentui-emoji/raw/main/assets/Microphone/3D/microphone_3d.png",
        "camera_icon.png": "https://github.com/microsoft/fluentui-emoji/raw/main/assets/Camera/3D/camera_3d.png",
        "paint_icon.png": "https://github.com/microsoft/fluentui-emoji/raw/main/assets/Paintbrush/3D/paintbrush_3d.png",
        "return_icon.png": "https://github.com/microsoft/fluentui-emoji/raw/main/assets/Back%20arrow/3D/back_arrow_3d.png"
    }
    
    if not os.path.exists("assets"):
        os.makedirs("assets")
    
    for filename, url in assets.items():
        if not os.path.exists(f"assets/{filename}"):
            try:
                urllib.request.urlretrieve(url, f"assets/{filename}")
            except:
                pass


def load_icon(name, size=(120, 120)):
    """Load icon from assets or create fallback"""
    download_assets()
    try:
        img = cv2.imread(f"assets/{name}", cv2.IMREAD_UNCHANGED)
        if img is None:
            return create_fallback_icon(name, size)
        
        # Resize and convert to BGRA
        img = cv2.resize(img, size)
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        return img
    except:
        return create_fallback_icon(name, size)


def create_fallback_icon(name, size):
    """Create a simple fallback icon"""
    icon = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    icon[:, :, 3] = 255  # Alpha channel
    
    if "mic" in name:
        cv2.circle(icon, (size[0]//2, size[1]//2), 40, (255, 255, 255, 255), 2)
        cv2.line(icon, (size[0]//2, 20), (size[0]//2, 40), (255, 255, 255, 255), 2)
    elif "camera" in name:
        cv2.rectangle(icon, (20, 20), (size[0]-20, size[1]-20), (255, 255, 255, 255), 2)
        cv2.circle(icon, (size[0]-30, 30), 10, (255, 255, 255, 255), -1)
    elif "paint" in name:
        cv2.line(icon, (30, size[1]-30), (size[0]-30, 30), (255, 255, 255, 255), 5)
    elif "return" in name:
        cv2.arrowedLine(icon, (size[0]-20, size[1]//2), (20, size[1]//2), (255, 255, 255, 255), 5)
    
    return icon


def overlay_image(background, overlay, x, y):
    """Overlay an image with alpha channel on a background"""
    if overlay is None or background is None:
        return background
    
    h, w = overlay.shape[:2]
    if y + h > background.shape[0] or x + w > background.shape[1]:
        return background
    
    if len(overlay.shape) == 3 and overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0
        overlay_bgr = overlay[:, :, :3]
        
        for c in range(0, 3):
            background[y:y+h, x:x+w, c] = (
                (1 - alpha) * background[y:y+h, x:x+w, c] + 
                alpha * overlay_bgr[:, :, c]
            )
    else:
        background[y:y+h, x:x+w] = overlay
    
    return background


def is_point_in_rect(x, y, rect):
    """Check if point (x, y) is inside rect (x1, y1, x2, y2)"""
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


__all__ = [
    'normalize_point',
    'denormalize_point',
    'calculate_distance',
    'calculate_angle',
    'smooth_point',
    'moving_average_smooth',
    'interpolate_points',
    'clamp_point',
    'point_in_rect',
    'scale_coordinates',
    'is_gesture_stable',
    'calculate_gesture_confidence',
    'detect_gesture_transition',
    'filter_noise_gestures',
    'calculate_velocity_magnitude',
    'classify_velocity_direction',
    'is_two_hand_gesture_possible',
    'load_icon',
    'overlay_image',
    'is_point_in_rect',
    'create_fallback_icon',
    'download_assets'
]
