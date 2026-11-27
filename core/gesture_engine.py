"""
Advanced Gesture Recognition Engine
Phase 1.2 Implementation
"""

import math
import time
import numpy as np
from typing import List, Tuple, Optional, Dict
from collections import deque
from dataclasses import dataclass
from enum import Enum

from core.hand_tracker_enhanced import HandState, HandPose


class GestureType(Enum):
    """Comprehensive gesture library"""
    # Basic gestures
    NONE = "none"
    POINT = "point"
    PINCH = "pinch"
    OPEN_PALM = "open_palm"
    CLOSED_FIST = "closed_fist"
    PEACE = "peace"
    THUMBS_UP = "thumbs_up"
    OK_SIGN = "ok_sign"
    
    # Advanced gestures
    SWIPE_LEFT = "swipe_left"
    SWIPE_RIGHT = "swipe_right"
    SWIPE_UP = "swipe_up"
    SWIPE_DOWN = "swipe_down"
    ROTATE_CW = "rotate_cw"
    ROTATE_CCW = "rotate_ccw"
    GRAB = "grab"
    RELEASE = "release"
    WAVE = "wave"
    
    # Two-hand gestures
    TWO_HAND_PINCH = "two_hand_pinch"
    TWO_HAND_SPREAD = "two_hand_spread"
    CLAP = "clap"
    
    # Continuous gestures
    HOLD = "hold"
    DRAG = "drag"


@dataclass
class GestureEvent:
    """Represents a detected gesture event"""
    gesture_type: GestureType
    confidence: float
    timestamp: float
    hand_ids: List[int]
    parameters: Dict  # Additional gesture-specific parameters
    is_continuous: bool = False
    duration: float = 0.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'gesture': self.gesture_type.value,
            'confidence': self.confidence,
            'timestamp': self.timestamp,
            'hand_ids': self.hand_ids,
            'parameters': self.parameters,
            'is_continuous': self.is_continuous,
            'duration': self.duration
        }


class GestureEngine:
    """
    Advanced Gesture Recognition Engine with support for:
    - 15+ gestures (basic, advanced, two-hand)
    - Confidence thresholds and validation
    - Gesture transitions and combinations
    - Velocity-based gesture detection
    - Continuous vs discrete events
    """
    
    def __init__(
        self,
        min_confidence: float = 0.7,
        swipe_velocity_threshold: float = 1.5,
        swipe_min_distance: float = 0.15,
        hold_duration: float = 0.5,
        gesture_cooldown: float = 0.3
    ):
        """
        Initialize Gesture Engine
        
        Args:
            min_confidence: Minimum confidence for gesture recognition
            swipe_velocity_threshold: Minimum velocity for swipe detection
            swipe_min_distance: Minimum distance for swipe gesture
            hold_duration: Duration to classify as hold gesture
            gesture_cooldown: Cooldown between discrete gestures
        """
        self.min_confidence = min_confidence
        self.swipe_velocity_threshold = swipe_velocity_threshold
        self.swipe_min_distance = swipe_min_distance
        self.hold_duration = hold_duration
        self.gesture_cooldown = gesture_cooldown
        
        # Gesture history and state
        self.gesture_history: deque = deque(maxlen=30)
        self.last_gesture_time: Dict[GestureType, float] = {}
        self.continuous_gestures: Dict[int, Dict] = {}  # hand_id -> gesture state
        
        # Hand state tracking
        self.hand_positions: Dict[int, deque] = {}  # hand_id -> position history
        self.hand_start_positions: Dict[int, Tuple[float, float]] = {}
        self.hand_start_times: Dict[int, float] = {}
        
        # Statistics
        self.total_gestures_detected = 0
        self.gesture_counts: Dict[GestureType, int] = {}
    
    def detect_gestures(self, hand_states: List[HandState]) -> List[GestureEvent]:
        """
        Detect all gestures from current hand states
        
        Args:
            hand_states: List of current hand states
            
        Returns:
            List of detected gesture events
        """
        current_time = time.time()
        detected_gestures = []
        
        if not hand_states:
            self._cleanup_lost_hands(set())
            return detected_gestures
        
        active_hand_ids = {hand.hand_id for hand in hand_states}
        self._cleanup_lost_hands(active_hand_ids)
        
        # Update position history
        for hand in hand_states:
            if hand.hand_id not in self.hand_positions:
                self.hand_positions[hand.hand_id] = deque(maxlen=10)
                self.hand_start_positions[hand.hand_id] = hand.center
                self.hand_start_times[hand.hand_id] = current_time
            
            self.hand_positions[hand.hand_id].append(hand.center)
        
        # Detect single-hand gestures
        for hand in hand_states:
            # Static pose-based gestures
            pose_gesture = self._detect_pose_gesture(hand, current_time)
            if pose_gesture:
                detected_gestures.append(pose_gesture)
            
            # Velocity-based gestures (swipes)
            swipe_gesture = self._detect_swipe_gesture(hand, current_time)
            if swipe_gesture:
                detected_gestures.append(swipe_gesture)
            
            # Rotation gesture
            rotation_gesture = self._detect_rotation_gesture(hand, current_time)
            if rotation_gesture:
                detected_gestures.append(rotation_gesture)
            
            # Wave gesture
            wave_gesture = self._detect_wave_gesture(hand, current_time)
            if wave_gesture:
                detected_gestures.append(wave_gesture)
            
            # Continuous gestures (hold, drag)
            continuous_gesture = self._detect_continuous_gesture(hand, current_time)
            if continuous_gesture:
                detected_gestures.append(continuous_gesture)
        
        # Detect two-hand gestures
        if len(hand_states) >= 2:
            two_hand_gestures = self._detect_two_hand_gestures(hand_states, current_time)
            detected_gestures.extend(two_hand_gestures)
        
        # Update history and statistics
        for gesture in detected_gestures:
            self._add_to_history(gesture)
            self.total_gestures_detected += 1
            self.gesture_counts[gesture.gesture_type] = \
                self.gesture_counts.get(gesture.gesture_type, 0) + 1
        
        return detected_gestures
    
    def _detect_pose_gesture(self, hand: HandState, current_time: float) -> Optional[GestureEvent]:
        """Detect static pose-based gestures"""
        # Map hand pose to gesture type
        pose_to_gesture = {
            HandPose.PINCH: GestureType.PINCH,
            HandPose.POINT: GestureType.POINT,
            HandPose.OPEN_PALM: GestureType.OPEN_PALM,
            HandPose.CLOSED_FIST: GestureType.CLOSED_FIST,
            HandPose.PEACE: GestureType.PEACE,
            HandPose.THUMBS_UP: GestureType.THUMBS_UP,
            HandPose.OK_SIGN: GestureType.OK_SIGN,
            HandPose.GRAB: GestureType.GRAB,
        }
        
        if hand.pose in pose_to_gesture:
            gesture_type = pose_to_gesture[hand.pose]
            
            # Check cooldown for discrete gestures
            if not self._check_cooldown(gesture_type, current_time):
                return None
            
            # Check confidence
            if hand.pose_confidence < self.min_confidence:
                return None
            
            return GestureEvent(
                gesture_type=gesture_type,
                confidence=hand.pose_confidence,
                timestamp=current_time,
                hand_ids=[hand.hand_id],
                parameters={
                    'handedness': hand.handedness,
                    'position': hand.center,
                    'hand_size': hand.hand_size
                },
                is_continuous=False
            )
        
        return None
    
    def _detect_swipe_gesture(self, hand: HandState, current_time: float) -> Optional[GestureEvent]:
        """Detect swipe gestures based on velocity and trajectory"""
        if hand.hand_id not in self.hand_positions:
            return None
        
        positions = list(self.hand_positions[hand.hand_id])
        if len(positions) < 5:
            return None
        
        # Calculate trajectory
        start_pos = positions[0]
        end_pos = positions[-1]
        
        dx = end_pos[0] - start_pos[0]
        dy = end_pos[1] - start_pos[1]
        distance = math.sqrt(dx ** 2 + dy ** 2)
        
        # Check if distance threshold is met
        if distance < self.swipe_min_distance:
            return None
        
        # Calculate velocity magnitude
        velocity_mag = math.sqrt(hand.velocity[0] ** 2 + hand.velocity[1] ** 2)
        
        # Check velocity threshold
        if velocity_mag < self.swipe_velocity_threshold:
            return None
        
        # Determine swipe direction
        angle = math.atan2(dy, dx)
        angle_deg = math.degrees(angle)
        
        # Classify direction (with some tolerance)
        gesture_type = None
        if -45 <= angle_deg < 45:
            gesture_type = GestureType.SWIPE_RIGHT
        elif 45 <= angle_deg < 135:
            gesture_type = GestureType.SWIPE_DOWN
        elif -135 <= angle_deg < -45:
            gesture_type = GestureType.SWIPE_UP
        else:
            gesture_type = GestureType.SWIPE_LEFT
        
        # Check cooldown
        if not self._check_cooldown(gesture_type, current_time):
            return None
        
        # Calculate confidence based on velocity and trajectory straightness
        trajectory_straightness = distance / max(len(positions) * 0.05, 0.01)  # Higher is straighter
        confidence = min(1.0, velocity_mag / 3.0 * 0.7 + trajectory_straightness * 0.3)
        
        if confidence < self.min_confidence:
            return None
        
        # Clear position history after detecting swipe
        self.hand_positions[hand.hand_id].clear()
        self.hand_start_positions[hand.hand_id] = hand.center
        self.hand_start_times[hand.hand_id] = current_time
        
        return GestureEvent(
            gesture_type=gesture_type,
            confidence=confidence,
            timestamp=current_time,
            hand_ids=[hand.hand_id],
            parameters={
                'direction': angle_deg,
                'distance': distance,
                'velocity': velocity_mag,
                'start_pos': start_pos,
                'end_pos': end_pos
            },
            is_continuous=False
        )
    
    def _detect_rotation_gesture(self, hand: HandState, current_time: float) -> Optional[GestureEvent]:
        """Detect rotation gestures"""
        if hand.hand_id not in self.hand_positions:
            return None
        
        positions = list(self.hand_positions[hand.hand_id])
        if len(positions) < 8:
            return None
        
        # Calculate rotation using cross product of consecutive vectors
        angles = []
        for i in range(len(positions) - 2):
            v1 = (positions[i+1][0] - positions[i][0], positions[i+1][1] - positions[i][1])
            v2 = (positions[i+2][0] - positions[i+1][0], positions[i+2][1] - positions[i+1][1])
            
            # Cross product gives rotation direction
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            angles.append(cross)
        
        # Sum angles to get total rotation
        total_rotation = sum(angles)
        
        # Check for significant rotation
        rotation_threshold = 0.05
        if abs(total_rotation) < rotation_threshold:
            return None
        
        # Determine rotation direction
        if total_rotation > 0:
            gesture_type = GestureType.ROTATE_CCW
        else:
            gesture_type = GestureType.ROTATE_CW
        
        # Check cooldown
        if not self._check_cooldown(gesture_type, current_time):
            return None
        
        confidence = min(1.0, abs(total_rotation) / 0.1)
        
        if confidence < self.min_confidence:
            return None
        
        return GestureEvent(
            gesture_type=gesture_type,
            confidence=confidence,
            timestamp=current_time,
            hand_ids=[hand.hand_id],
            parameters={
                'rotation': total_rotation,
                'direction': 'ccw' if total_rotation > 0 else 'cw'
            },
            is_continuous=False
        )
    
    def _detect_wave_gesture(self, hand: HandState, current_time: float) -> Optional[GestureEvent]:
        """Detect wave gesture (oscillating hand motion)"""
        if hand.hand_id not in self.hand_positions:
            return None
        
        positions = list(self.hand_positions[hand.hand_id])
        if len(positions) < 10:
            return None
        
        # Check if hand is open
        if hand.pose != HandPose.OPEN_PALM:
            return None
        
        # Look for oscillation in x-direction
        x_positions = [p[0] for p in positions]
        
        # Count direction changes
        direction_changes = 0
        for i in range(1, len(x_positions) - 1):
            if (x_positions[i] - x_positions[i-1]) * (x_positions[i+1] - x_positions[i]) < 0:
                direction_changes += 1
        
        # Wave should have multiple direction changes
        if direction_changes < 3:
            return None
        
        # Check cooldown
        if not self._check_cooldown(GestureType.WAVE, current_time):
            return None
        
        confidence = min(1.0, direction_changes / 5.0)
        
        if confidence < self.min_confidence:
            return None
        
        return GestureEvent(
            gesture_type=GestureType.WAVE,
            confidence=confidence,
            timestamp=current_time,
            hand_ids=[hand.hand_id],
            parameters={
                'oscillations': direction_changes,
                'handedness': hand.handedness
            },
            is_continuous=False
        )
    
    def _detect_continuous_gesture(self, hand: HandState, current_time: float) -> Optional[GestureEvent]:
        """Detect continuous gestures like hold and drag"""
        start_time = self.hand_start_times.get(hand.hand_id, current_time)
        duration = current_time - start_time
        
        # Hold gesture: stationary hand for some duration
        if duration > self.hold_duration:
            start_pos = self.hand_start_positions.get(hand.hand_id, hand.center)
            distance = math.sqrt(
                (hand.center[0] - start_pos[0]) ** 2 +
                (hand.center[1] - start_pos[1]) ** 2
            )
            
            # If hand hasn't moved much, it's a hold
            if distance < 0.05:  # 5% of frame
                return GestureEvent(
                    gesture_type=GestureType.HOLD,
                    confidence=0.9,
                    timestamp=current_time,
                    hand_ids=[hand.hand_id],
                    parameters={
                        'duration': duration,
                        'position': hand.center,
                        'pose': hand.pose.value
                    },
                    is_continuous=True,
                    duration=duration
                )
        
        # Drag gesture: pinch + movement
        if hand.pose == HandPose.PINCH:
            velocity_mag = math.sqrt(hand.velocity[0] ** 2 + hand.velocity[1] ** 2)
            if velocity_mag > 0.3:  # Moving while pinching
                return GestureEvent(
                    gesture_type=GestureType.DRAG,
                    confidence=0.9,
                    timestamp=current_time,
                    hand_ids=[hand.hand_id],
                    parameters={
                        'velocity': velocity_mag,
                        'position': hand.center,
                        'direction': (hand.velocity[0], hand.velocity[1])
                    },
                    is_continuous=True
                )
        
        return None
    
    def _detect_two_hand_gestures(self, hand_states: List[HandState], current_time: float) -> List[GestureEvent]:
        """Detect two-hand gestures"""
        if len(hand_states) < 2:
            return []
        
        gestures = []
        hand1, hand2 = hand_states[0], hand_states[1]
        
        # Calculate distance between hands
        distance = math.sqrt(
            (hand1.center[0] - hand2.center[0]) ** 2 +
            (hand1.center[1] - hand2.center[1]) ** 2
        )
        
        # Two-hand pinch: both hands pinching close together
        if hand1.pose == HandPose.PINCH and hand2.pose == HandPose.PINCH:
            if distance < 0.2:  # Close together
                if self._check_cooldown(GestureType.TWO_HAND_PINCH, current_time):
                    gestures.append(GestureEvent(
                        gesture_type=GestureType.TWO_HAND_PINCH,
                        confidence=min(hand1.pose_confidence, hand2.pose_confidence),
                        timestamp=current_time,
                        hand_ids=[hand1.hand_id, hand2.hand_id],
                        parameters={'distance': distance},
                        is_continuous=False
                    ))
        
        # Two-hand spread: both hands open, moving apart
        if hand1.pose == HandPose.OPEN_PALM and hand2.pose == HandPose.OPEN_PALM:
            # Check if hands are moving apart
            vel1_mag = math.sqrt(hand1.velocity[0] ** 2 + hand1.velocity[1] ** 2)
            vel2_mag = math.sqrt(hand2.velocity[0] ** 2 + hand2.velocity[1] ** 2)
            
            # Calculate if velocities are pointing away from each other
            center_to_h1 = (hand1.center[0] - hand2.center[0], hand1.center[1] - hand2.center[1])
            dot_product = hand1.velocity[0] * center_to_h1[0] + hand1.velocity[1] * center_to_h1[1]
            
            if dot_product > 0 and vel1_mag > 0.5 and vel2_mag > 0.5:
                if self._check_cooldown(GestureType.TWO_HAND_SPREAD, current_time):
                    gestures.append(GestureEvent(
                        gesture_type=GestureType.TWO_HAND_SPREAD,
                        confidence=0.85,
                        timestamp=current_time,
                        hand_ids=[hand1.hand_id, hand2.hand_id],
                        parameters={
                            'distance': distance,
                            'velocity': (vel1_mag + vel2_mag) / 2
                        },
                        is_continuous=False
                    ))
        
        # Clap: both hands moving toward each other quickly
        if distance < 0.15:  # Very close
            vel1_mag = math.sqrt(hand1.velocity[0] ** 2 + hand1.velocity[1] ** 2)
            vel2_mag = math.sqrt(hand2.velocity[0] ** 2 + hand2.velocity[1] ** 2)
            
            if vel1_mag > 1.0 and vel2_mag > 1.0:
                if self._check_cooldown(GestureType.CLAP, current_time):
                    gestures.append(GestureEvent(
                        gesture_type=GestureType.CLAP,
                        confidence=0.9,
                        timestamp=current_time,
                        hand_ids=[hand1.hand_id, hand2.hand_id],
                        parameters={
                            'impact_velocity': (vel1_mag + vel2_mag) / 2
                        },
                        is_continuous=False
                    ))
        
        return gestures
    
    def _check_cooldown(self, gesture_type: GestureType, current_time: float) -> bool:
        """Check if gesture is within cooldown period"""
        if gesture_type in self.last_gesture_time:
            time_since_last = current_time - self.last_gesture_time[gesture_type]
            if time_since_last < self.gesture_cooldown:
                return False
        
        self.last_gesture_time[gesture_type] = current_time
        return True
    
    def _cleanup_lost_hands(self, active_hand_ids: set):
        """Remove tracking data for hands that are no longer active"""
        all_hand_ids = set(self.hand_positions.keys())
        lost_hand_ids = all_hand_ids - active_hand_ids
        
        for hand_id in lost_hand_ids:
            if hand_id in self.hand_positions:
                del self.hand_positions[hand_id]
            if hand_id in self.hand_start_positions:
                del self.hand_start_positions[hand_id]
            if hand_id in self.hand_start_times:
                del self.hand_start_times[hand_id]
            if hand_id in self.continuous_gestures:
                del self.continuous_gestures[hand_id]
    
    def _add_to_history(self, gesture: GestureEvent):
        """Add gesture to history"""
        self.gesture_history.append(gesture)
    
    def get_recent_gestures(self, time_window: float = 2.0) -> List[GestureEvent]:
        """Get gestures within time window"""
        current_time = time.time()
        return [g for g in self.gesture_history if current_time - g.timestamp <= time_window]
    
    def get_gesture_sequence(self, num_gestures: int = 5) -> List[GestureType]:
        """Get most recent gesture sequence"""
        recent = list(self.gesture_history)[-num_gestures:]
        return [g.gesture_type for g in recent]
    
    def get_statistics(self) -> Dict:
        """Get gesture recognition statistics"""
        return {
            'total_gestures': self.total_gestures_detected,
            'gesture_counts': {k.value: v for k, v in self.gesture_counts.items()},
            'history_size': len(self.gesture_history),
            'active_hands': len(self.hand_positions)
        }
    
    def reset(self):
        """Reset engine state"""
        self.gesture_history.clear()
        self.last_gesture_time.clear()
        self.continuous_gestures.clear()
        self.hand_positions.clear()
        self.hand_start_positions.clear()
        self.hand_start_times.clear()
        self.total_gestures_detected = 0
        self.gesture_counts.clear()
