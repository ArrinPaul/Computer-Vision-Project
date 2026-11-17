"""
Gesture Utility Functions
"""

from typing import List, Tuple, Optional
from collections import deque
import math


def is_gesture_stable(
    gesture_history: deque,
    gesture_type: str,
    required_frames: int = 3
) -> bool:
    """
    Check if gesture has been stable for required number of frames
    
    Args:
        gesture_history: Deque of recent gesture types
        gesture_type: Target gesture to check
        required_frames: Number of consecutive frames required
        
    Returns:
        True if gesture is stable
    """
    if len(gesture_history) < required_frames:
        return False
    
    recent = list(gesture_history)[-required_frames:]
    return all(g == gesture_type for g in recent)


def calculate_gesture_confidence(
    gesture_history: deque,
    gesture_type: str,
    window_size: int = 5
) -> float:
    """
    Calculate confidence based on gesture consistency
    
    Args:
        gesture_history: Recent gesture history
        gesture_type: Target gesture
        window_size: Number of frames to check
        
    Returns:
        Confidence score (0-1)
    """
    if not gesture_history:
        return 0.0
    
    recent = list(gesture_history)[-window_size:]
    matches = sum(1 for g in recent if g == gesture_type)
    
    return matches / len(recent)


def detect_gesture_transition(
    gesture_history: deque,
    from_gesture: str,
    to_gesture: str
) -> bool:
    """
    Detect a specific gesture transition
    
    Args:
        gesture_history: Recent gesture history
        from_gesture: Previous gesture
        to_gesture: Current gesture
        
    Returns:
        True if transition detected
    """
    if len(gesture_history) < 2:
        return False
    
    recent = list(gesture_history)[-2:]
    return recent[0] == from_gesture and recent[1] == to_gesture


def filter_noise_gestures(
    gesture_history: deque,
    min_duration: int = 2
) -> List[str]:
    """
    Filter out noise/brief gestures from history
    
    Args:
        gesture_history: Gesture history
        min_duration: Minimum frames for valid gesture
        
    Returns:
        Filtered gesture list
    """
    if not gesture_history:
        return []
    
    filtered = []
    current_gesture = None
    gesture_count = 0
    
    for gesture in gesture_history:
        if gesture == current_gesture:
            gesture_count += 1
        else:
            if gesture_count >= min_duration and current_gesture is not None:
                filtered.append(current_gesture)
            current_gesture = gesture
            gesture_count = 1
    
    # Add last gesture if valid
    if gesture_count >= min_duration and current_gesture is not None:
        filtered.append(current_gesture)
    
    return filtered


def calculate_velocity_magnitude(velocity: Tuple[float, float]) -> float:
    """Calculate magnitude of velocity vector"""
    return math.sqrt(velocity[0] ** 2 + velocity[1] ** 2)


def classify_velocity_direction(velocity: Tuple[float, float]) -> str:
    """
    Classify velocity direction
    
    Returns:
        Direction string: 'up', 'down', 'left', 'right', or 'stationary'
    """
    vx, vy = velocity
    magnitude = calculate_velocity_magnitude(velocity)
    
    if magnitude < 0.1:
        return 'stationary'
    
    angle = math.degrees(math.atan2(vy, vx))
    
    if -45 <= angle < 45:
        return 'right'
    elif 45 <= angle < 135:
        return 'down'
    elif -135 <= angle < -45:
        return 'up'
    else:
        return 'left'


def is_two_hand_gesture_possible(hand_count: int, gesture_type: str) -> bool:
    """Check if two-hand gesture is possible with current hand count"""
    two_hand_gestures = {'two_hand_pinch', 'two_hand_spread', 'clap'}
    
    if gesture_type in two_hand_gestures:
        return hand_count >= 2
    
    return True
