"""
Coordinate Utilities for Hand Gesture System
"""

import numpy as np
import math
from typing import Tuple, List, Optional


def normalize_point(x: int, y: int, width: int, height: int) -> Tuple[float, float]:
    """
    Normalize pixel coordinates to 0-1 range
    
    Args:
        x, y: Pixel coordinates
        width, height: Image dimensions
        
    Returns:
        Normalized (x, y) in range 0-1
    """
    norm_x = x / width if width > 0 else 0.0
    norm_y = y / height if height > 0 else 0.0
    return (norm_x, norm_y)


def denormalize_point(norm_x: float, norm_y: float, width: int, height: int) -> Tuple[int, int]:
    """
    Convert normalized coordinates to pixel coordinates
    
    Args:
        norm_x, norm_y: Normalized coordinates (0-1)
        width, height: Target dimensions
        
    Returns:
        Pixel coordinates (x, y)
    """
    x = int(norm_x * width)
    y = int(norm_y * height)
    return (x, y)


def calculate_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calculate Euclidean distance between two points"""
    return math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)


def calculate_angle(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Calculate angle in degrees between two points
    
    Returns:
        Angle in degrees (-180 to 180)
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return math.degrees(math.atan2(dy, dx))


def smooth_point(
    current: Tuple[float, float],
    history: List[Tuple[float, float]],
    alpha: float = 0.3
) -> Tuple[float, float]:
    """
    Exponential moving average smoothing
    
    Args:
        current: Current point
        history: List of previous points
        alpha: Smoothing factor (0-1, lower = smoother)
        
    Returns:
        Smoothed point
    """
    if not history:
        return current
    
    prev = history[-1]
    smooth_x = alpha * current[0] + (1 - alpha) * prev[0]
    smooth_y = alpha * current[1] + (1 - alpha) * prev[1]
    
    return (smooth_x, smooth_y)


def moving_average_smooth(
    points: List[Tuple[float, float]],
    window_size: int = 3
) -> Tuple[float, float]:
    """
    Moving average smoothing over recent points
    
    Args:
        points: List of recent points
        window_size: Number of points to average
        
    Returns:
        Averaged point
    """
    if not points:
        return (0.5, 0.5)
    
    recent = points[-window_size:]
    avg_x = sum(p[0] for p in recent) / len(recent)
    avg_y = sum(p[1] for p in recent) / len(recent)
    
    return (avg_x, avg_y)


def interpolate_points(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    t: float
) -> Tuple[float, float]:
    """
    Linear interpolation between two points
    
    Args:
        p1, p2: Start and end points
        t: Interpolation factor (0-1)
        
    Returns:
        Interpolated point
    """
    x = p1[0] + t * (p2[0] - p1[0])
    y = p1[1] + t * (p2[1] - p1[1])
    return (x, y)


def clamp_point(
    point: Tuple[float, float],
    min_val: float = 0.0,
    max_val: float = 1.0
) -> Tuple[float, float]:
    """Clamp point coordinates to range"""
    x = max(min_val, min(max_val, point[0]))
    y = max(min_val, min(max_val, point[1]))
    return (x, y)


def point_in_rect(
    point: Tuple[float, float],
    rect: Tuple[float, float, float, float]
) -> bool:
    """
    Check if point is inside rectangle
    
    Args:
        point: (x, y) coordinates
        rect: (x, y, width, height) rectangle
        
    Returns:
        True if point is inside rectangle
    """
    x, y = point
    rx, ry, rw, rh = rect
    return rx <= x <= rx + rw and ry <= y <= ry + rh


def scale_coordinates(
    point: Tuple[float, float],
    source_size: Tuple[int, int],
    target_size: Tuple[int, int]
) -> Tuple[float, float]:
    """
    Scale coordinates from source to target size
    
    Args:
        point: Normalized point (0-1)
        source_size: (width, height) of source
        target_size: (width, height) of target
        
    Returns:
        Scaled normalized coordinates
    """
    # Convert to pixels in source
    px_x = point[0] * source_size[0]
    px_y = point[1] * source_size[1]
    
    # Normalize to target
    norm_x = px_x / target_size[0] if target_size[0] > 0 else 0.0
    norm_y = px_y / target_size[1] if target_size[1] > 0 else 0.0
    
    return (norm_x, norm_y)
