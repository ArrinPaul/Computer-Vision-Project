"""
Enhanced Hand Tracker with Multi-Hand Support and Advanced Features
Phase 1.1 Implementation
"""

import os
import cv2
import mediapipe as mp
import math
import time
import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
from enum import Enum

# Resolve relative to this file so the app starts from any working directory.
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hand_landmarker.task"
)


class HandPose(Enum):
    """Enumeration of recognizable hand poses"""
    UNKNOWN = "unknown"
    OPEN_PALM = "open_palm"
    CLOSED_FIST = "closed_fist"
    PINCH = "pinch"
    POINT = "point"
    PEACE = "peace"
    THUMBS_UP = "thumbs_up"
    OK_SIGN = "ok_sign"
    ROCK = "rock"
    GRAB = "grab"


@dataclass
class HandState:
    """Represents the state of a single detected hand"""
    hand_id: int
    landmarks: List[List[float]]  # [[x, y, z], ...]
    handedness: str  # 'Left' or 'Right'
    confidence: float
    pose: HandPose
    pose_confidence: float
    center: Tuple[float, float]
    hand_size: float
    velocity: Tuple[float, float] = (0.0, 0.0)
    last_update: float = field(default_factory=time.time)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary format"""
        return {
            'hand_id': self.hand_id,
            'landmarks': self.landmarks,
            'handedness': self.handedness,
            'confidence': self.confidence,
            'pose': self.pose.value,
            'pose_confidence': self.pose_confidence,
            'center': self.center,
            'hand_size': self.hand_size,
            'velocity': self.velocity,
            'last_update': self.last_update
        }


class KalmanFilter:
    """Simple Kalman filter for hand position prediction"""
    
    def __init__(self, process_variance=1e-3, measurement_variance=1e-1):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.posteri_estimate = 0.0
        self.posteri_error_estimate = 1.0
    
    def update(self, measurement: float) -> float:
        """Update filter with new measurement and return filtered value"""
        # Prediction
        priori_estimate = self.posteri_estimate
        priori_error_estimate = self.posteri_error_estimate + self.process_variance
        
        # Update
        kalman_gain = priori_error_estimate / (priori_error_estimate + self.measurement_variance)
        self.posteri_estimate = priori_estimate + kalman_gain * (measurement - priori_estimate)
        self.posteri_error_estimate = (1 - kalman_gain) * priori_error_estimate
        
        return self.posteri_estimate
    
    def reset(self):
        """Reset filter state"""
        self.posteri_estimate = 0.0
        self.posteri_error_estimate = 1.0


class HandTrackerEnhanced:
    """
    Enhanced Hand Tracker with Multi-Hand Support, Pose Classification,
    Kalman Filtering, and Temporal Smoothing
    """
    
    # MediaPipe landmark indices
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20
    
    def __init__(
        self,
        max_hands: int = 2,
        detection_con: float = 0.7,
        track_con: float = 0.5,
        static_image_mode: bool = False,
        enable_kalman: bool = True,
        history_size: int = 10
    ):
        """
        Initialize Enhanced Hand Tracker
        
        Args:
            max_hands: Maximum number of hands to detect (1-2)
            detection_con: Detection confidence threshold (0.0-1.0)
            track_con: Tracking confidence threshold (0.0-1.0)
            static_image_mode: Whether to treat images as static
            enable_kalman: Enable Kalman filtering for position prediction
            history_size: Size of temporal history buffer (5-10 frames recommended)
        """
        # MediaPipe Tasks API setup (the legacy mp.solutions API was removed
        # from current MediaPipe releases)
        base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=min(max_hands, 2),  # MediaPipe supports up to 2
            min_hand_detection_confidence=detection_con,
            min_hand_presence_confidence=detection_con,
            min_tracking_confidence=track_con,
        )
        self.hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.mp_draw = mp.tasks.vision.drawing_utils
        self.mp_draw_styles = mp.tasks.vision.drawing_styles
        self._last_timestamp_ms = 0  # detect_for_video needs strictly increasing times

        # Configuration
        self.max_hands = min(max_hands, 2)
        self.enable_kalman = enable_kalman
        self.history_size = history_size
        
        # Hand tracking state
        self.hand_states: Dict[int, HandState] = {}  # hand_id -> HandState
        self.next_hand_id = 0
        
        # Temporal history for each hand
        self.hand_history: Dict[int, deque] = {}  # hand_id -> deque of HandState
        
        # Kalman filters for each hand (x, y positions)
        self.kalman_filters: Dict[int, Tuple[KalmanFilter, KalmanFilter]] = {}
        
        # Hand loss recovery
        self.hand_lost_threshold = 2.0  # seconds
        self.last_seen: Dict[int, float] = {}  # hand_id -> timestamp
        
        # Gesture thresholds (normalized 0-1 coordinates)
        self.PINCH_THRESHOLD = 0.05
        self.FIST_THRESHOLD = 0.15  # Max distance between fingertips
        self.PALM_OPEN_THRESHOLD = 0.20  # Min distance for open palm
        
        # Performance tracking
        self.fps_counter = deque(maxlen=30)
        self.last_time = time.time()
        self.frame_count = 0
        
        # Statistics
        self.total_detections = 0
        self.successful_tracks = 0
    
    def find_hands(self, img: np.ndarray, draw: bool = True) -> Tuple[np.ndarray, List[HandState]]:
        """
        Detect and track all hands in the image
        
        Args:
            img: Input image (BGR)
            draw: Whether to draw landmarks on the image
            
        Returns:
            img: Image with drawings (if draw=True)
            hand_states: List of HandState objects for detected hands
        """
        current_time = time.time()
        self.frame_count += 1
        
        # Convert BGR to RGB for MediaPipe
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        timestamp_ms = max(int(current_time * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        results = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)

        detected_hands = []

        for hand_landmarks, handedness_info in zip(
            results.hand_landmarks or [], results.handedness or []
        ):
            # Extract hand information
            landmarks = self._extract_landmarks(hand_landmarks)
            hand_label = handedness_info[0].category_name
            hand_confidence = handedness_info[0].score
            # Calculate hand metrics
            center = self._calculate_center(landmarks)
            hand_size = self._calculate_hand_size(landmarks)
            
            # Assign or match to existing hand ID
            hand_id = self._match_hand(center, hand_label)
            
            # Apply Kalman filtering
            if self.enable_kalman:
                center = self._apply_kalman_filter(hand_id, center)
            
            # Calculate velocity
            velocity = self._calculate_velocity(hand_id, center, current_time)
            
            # Classify hand pose
            pose, pose_confidence = self._classify_pose(landmarks, hand_label)
            
            # Create hand state
            hand_state = HandState(
                hand_id=hand_id,
                landmarks=landmarks,
                handedness=hand_label,
                confidence=hand_confidence,
                pose=pose,
                pose_confidence=pose_confidence,
                center=center,
                hand_size=hand_size,
                velocity=velocity,
                last_update=current_time
            )
            
            # Update tracking
            self.hand_states[hand_id] = hand_state
            self.last_seen[hand_id] = current_time
            
            # Update history
            if hand_id not in self.hand_history:
                self.hand_history[hand_id] = deque(maxlen=self.history_size)
            self.hand_history[hand_id].append(hand_state)
            
            detected_hands.append(hand_state)
            self.successful_tracks += 1
            
            # Draw landmarks
            if draw:
                self._draw_hand(img, hand_landmarks, hand_state)
    
        # Clean up lost hands
        self._cleanup_lost_hands(current_time)
        
        # Update statistics
        self.total_detections += len(detected_hands)
        self._update_fps()
        
        return img, detected_hands
    
    def get_hand_by_id(self, hand_id: int) -> Optional[HandState]:
        """Get hand state by ID"""
        return self.hand_states.get(hand_id)
    
    def get_primary_hand(self) -> Optional[HandState]:
        """Get the primary (most confident) hand"""
        if not self.hand_states:
            return None
        return max(self.hand_states.values(), key=lambda h: h.confidence)
    
    def get_hand_by_handedness(self, handedness: str) -> Optional[HandState]:
        """Get hand by handedness ('Left' or 'Right')"""
        for hand in self.hand_states.values():
            if hand.handedness == handedness:
                return hand
        return None
    
    def get_all_hands(self) -> List[HandState]:
        """Get all currently tracked hands"""
        return list(self.hand_states.values())
    
    def predict_hand_position(self, hand_id: int, dt: float = 0.033) -> Optional[Tuple[float, float]]:
        """
        Predict future hand position using velocity and Kalman filter
        
        Args:
            hand_id: Hand identifier
            dt: Time delta for prediction (default: 1 frame at 30fps)
            
        Returns:
            Predicted (x, y) position or None
        """
        hand = self.hand_states.get(hand_id)
        if not hand:
            return None
        
        # Linear prediction using velocity
        pred_x = hand.center[0] + hand.velocity[0] * dt
        pred_y = hand.center[1] + hand.velocity[1] * dt
        
        return (pred_x, pred_y)
    
    def get_gesture_confidence(self, hand_id: int, num_frames: int = 3) -> float:
        """
        Calculate gesture stability over recent frames
        
        Args:
            hand_id: Hand identifier
            num_frames: Number of recent frames to check
            
        Returns:
            Confidence score (0.0-1.0)
        """
        if hand_id not in self.hand_history:
            return 0.0
        
        history = list(self.hand_history[hand_id])
        if len(history) < num_frames:
            return 0.5  # Not enough history
        
        recent_states = history[-num_frames:]
        
        # Check pose consistency
        poses = [state.pose for state in recent_states]
        most_common_pose = max(set(poses), key=poses.count)
        consistency = poses.count(most_common_pose) / len(poses)
        
        # Average pose confidence
        avg_confidence = sum(state.pose_confidence for state in recent_states) / len(recent_states)
        
        # Combined confidence
        return (consistency * 0.6 + avg_confidence * 0.4)
    
    def _extract_landmarks(self, hand_landmarks) -> List[List[float]]:
        """Extract landmarks as list of [x, y, z]"""
        landmarks = []
        for lm in hand_landmarks:
            landmarks.append([lm.x, lm.y, lm.z])
        return landmarks
    
    def _calculate_center(self, landmarks: List[List[float]]) -> Tuple[float, float]:
        """Calculate center point of hand (palm center)"""
        if not landmarks:
            return (0.5, 0.5)
        
        # Use wrist and MCP joints for palm center
        palm_points = [
            landmarks[self.WRIST],
            landmarks[self.INDEX_MCP],
            landmarks[self.MIDDLE_MCP],
            landmarks[self.RING_MCP],
            landmarks[self.PINKY_MCP]
        ]
        
        center_x = sum(p[0] for p in palm_points) / len(palm_points)
        center_y = sum(p[1] for p in palm_points) / len(palm_points)
        
        return (center_x, center_y)
    
    def _calculate_hand_size(self, landmarks: List[List[float]]) -> float:
        """Calculate hand size from wrist to middle finger tip"""
        if len(landmarks) < 13:
            return 0.0
        
        wrist = landmarks[self.WRIST]
        middle_tip = landmarks[self.MIDDLE_TIP]
        
        distance = math.sqrt(
            (middle_tip[0] - wrist[0]) ** 2 + 
            (middle_tip[1] - wrist[1]) ** 2
        )
        
        return distance
    
    def _match_hand(self, center: Tuple[float, float], handedness: str) -> int:
        """Match detected hand to existing tracked hand or assign new ID"""
        # Try to match based on handedness first
        for hand_id, hand_state in self.hand_states.items():
            if hand_state.handedness == handedness:
                # Check if position is close
                distance = math.sqrt(
                    (center[0] - hand_state.center[0]) ** 2 +
                    (center[1] - hand_state.center[1]) ** 2
                )
                if distance < 0.15:  # Within 15% of frame
                    return hand_id
        
        # Assign new ID
        new_id = self.next_hand_id
        self.next_hand_id += 1
        return new_id
    
    def _apply_kalman_filter(self, hand_id: int, center: Tuple[float, float]) -> Tuple[float, float]:
        """Apply Kalman filtering to hand center position"""
        if hand_id not in self.kalman_filters:
            self.kalman_filters[hand_id] = (KalmanFilter(), KalmanFilter())
        
        kf_x, kf_y = self.kalman_filters[hand_id]
        
        filtered_x = kf_x.update(center[0])
        filtered_y = kf_y.update(center[1])
        
        return (filtered_x, filtered_y)
    
    def _calculate_velocity(self, hand_id: int, center: Tuple[float, float], current_time: float) -> Tuple[float, float]:
        """Calculate hand velocity"""
        if hand_id not in self.hand_states:
            return (0.0, 0.0)
        
        prev_state = self.hand_states[hand_id]
        dt = current_time - prev_state.last_update
        
        if dt < 0.001:  # Avoid division by zero
            return prev_state.velocity
        
        vx = (center[0] - prev_state.center[0]) / dt
        vy = (center[1] - prev_state.center[1]) / dt
        
        # Smooth velocity with previous
        alpha = 0.3
        vx = alpha * vx + (1 - alpha) * prev_state.velocity[0]
        vy = alpha * vy + (1 - alpha) * prev_state.velocity[1]
        
        return (vx, vy)
    
    def _classify_pose(self, landmarks: List[List[float]], handedness: str) -> Tuple[HandPose, float]:
        """
        Classify hand pose from landmarks
        
        Returns:
            (pose, confidence): HandPose enum and confidence score
        """
        fingers_up = self._get_fingers_up(landmarks, handedness)
        
        # Pinch detection (thumb and index close)
        if self._is_pinch(landmarks):
            return HandPose.PINCH, 0.9
        
        # Closed fist (all fingers down)
        if sum(fingers_up) == 0:
            return HandPose.CLOSED_FIST, 0.9
        
        # Open palm (all fingers up)
        if sum(fingers_up) == 5:
            return HandPose.OPEN_PALM, 0.9
        
        # Peace sign (index and middle up, others down)
        if fingers_up == [0, 1, 1, 0, 0]:
            return HandPose.PEACE, 0.85
        
        # Pointing (only index up)
        if fingers_up == [0, 1, 0, 0, 0] or fingers_up == [1, 1, 0, 0, 0]:
            return HandPose.POINT, 0.85
        
        # Thumbs up
        if fingers_up == [1, 0, 0, 0, 0]:
            return HandPose.THUMBS_UP, 0.85
        
        # OK sign (thumb and index forming circle)
        if self._is_ok_sign(landmarks):
            return HandPose.OK_SIGN, 0.85
        
        # Rock gesture (index and pinky up)
        if fingers_up == [0, 1, 0, 0, 1] or fingers_up == [1, 1, 0, 0, 1]:
            return HandPose.ROCK, 0.80
        
        # Grab (fingers slightly curled)
        if self._is_grab(landmarks):
            return HandPose.GRAB, 0.75
        
        return HandPose.UNKNOWN, 0.5
    
    def _get_fingers_up(self, landmarks: List[List[float]], handedness: str) -> List[int]:
        """
        Determine which fingers are extended
        
        Returns:
            List of 5 integers (0 or 1) for [thumb, index, middle, ring, pinky]
        """
        if not landmarks or len(landmarks) < 21:
            return [0, 0, 0, 0, 0]
        
        fingers = []
        
        # Thumb (compare tip with IP joint, considering handedness)
        thumb_tip = landmarks[self.THUMB_TIP]
        thumb_ip = landmarks[self.THUMB_IP]
        
        if handedness == 'Right':
            fingers.append(1 if thumb_tip[0] > thumb_ip[0] else 0)
        else:
            fingers.append(1 if thumb_tip[0] < thumb_ip[0] else 0)
        
        # Other fingers (compare tip with PIP joint)
        finger_tips = [self.INDEX_TIP, self.MIDDLE_TIP, self.RING_TIP, self.PINKY_TIP]
        finger_pips = [self.INDEX_PIP, self.MIDDLE_PIP, self.RING_PIP, self.PINKY_PIP]
        
        for tip_id, pip_id in zip(finger_tips, finger_pips):
            tip = landmarks[tip_id]
            pip = landmarks[pip_id]
            fingers.append(1 if tip[1] < pip[1] else 0)
        
        return fingers
    
    def _is_pinch(self, landmarks: List[List[float]]) -> bool:
        """Check if thumb and index finger are pinching"""
        thumb_tip = landmarks[self.THUMB_TIP]
        index_tip = landmarks[self.INDEX_TIP]
        
        distance = math.sqrt(
            (thumb_tip[0] - index_tip[0]) ** 2 +
            (thumb_tip[1] - index_tip[1]) ** 2
        )
        
        return distance < self.PINCH_THRESHOLD
    
    def _is_ok_sign(self, landmarks: List[List[float]]) -> bool:
        """Check for OK sign (thumb and index forming circle)"""
        thumb_tip = landmarks[self.THUMB_TIP]
        index_tip = landmarks[self.INDEX_TIP]
        
        distance = math.sqrt(
            (thumb_tip[0] - index_tip[0]) ** 2 +
            (thumb_tip[1] - index_tip[1]) ** 2
        )
        
        # Check if middle, ring, pinky are extended
        fingers_up = self._get_fingers_up(landmarks, "Right")  # Handedness doesn't matter for these
        middle_up = fingers_up[2] == 1
        ring_up = fingers_up[3] == 1
        pinky_up = fingers_up[4] == 1
        
        return distance < self.PINCH_THRESHOLD and middle_up and ring_up and pinky_up
    
    def _is_grab(self, landmarks: List[List[float]]) -> bool:
        """Check if hand is in grab position (fingers curled but not fully closed)"""
        # Calculate average distance from fingertips to palm center
        palm_center = self._calculate_center(landmarks)
        
        fingertips = [
            landmarks[self.THUMB_TIP],
            landmarks[self.INDEX_TIP],
            landmarks[self.MIDDLE_TIP],
            landmarks[self.RING_TIP],
            landmarks[self.PINKY_TIP]
        ]
        
        avg_distance = sum(
            math.sqrt((tip[0] - palm_center[0]) ** 2 + (tip[1] - palm_center[1]) ** 2)
            for tip in fingertips
        ) / len(fingertips)
        
        hand_size = self._calculate_hand_size(landmarks)
        
        # Grab is when fingers are at medium distance (not fully open, not fully closed)
        return 0.3 * hand_size < avg_distance < 0.7 * hand_size
    
    def _cleanup_lost_hands(self, current_time: float):
        """Remove hands that haven't been seen recently"""
        hands_to_remove = []
        
        for hand_id, last_time in self.last_seen.items():
            if current_time - last_time > self.hand_lost_threshold:
                hands_to_remove.append(hand_id)
        
        for hand_id in hands_to_remove:
            if hand_id in self.hand_states:
                del self.hand_states[hand_id]
            if hand_id in self.hand_history:
                del self.hand_history[hand_id]
            if hand_id in self.kalman_filters:
                del self.kalman_filters[hand_id]
            if hand_id in self.last_seen:
                del self.last_seen[hand_id]
    
    def _draw_hand(self, img: np.ndarray, hand_landmarks, hand_state: HandState):
        """Draw hand landmarks and information"""
        h, w, _ = img.shape
        
        # Draw landmarks and connections
        self.mp_draw.draw_landmarks(
            img,
            hand_landmarks,
            mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS,
            self.mp_draw_styles.get_default_hand_landmarks_style(),
            self.mp_draw_styles.get_default_hand_connections_style()
        )
        
        # Draw hand info
        center_px = (int(hand_state.center[0] * w), int(hand_state.center[1] * h))
        
        # Draw center circle
        color = (0, 255, 0) if hand_state.handedness == 'Right' else (255, 0, 0)
        cv2.circle(img, center_px, 10, color, -1)
        
        # Draw hand ID and pose
        text = f"ID:{hand_state.hand_id} {hand_state.handedness[0]}"
        cv2.putText(img, text, (center_px[0] - 40, center_px[1] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        pose_text = f"{hand_state.pose.value} ({hand_state.pose_confidence:.2f})"
        cv2.putText(img, pose_text, (center_px[0] - 40, center_px[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Draw velocity vector
        if abs(hand_state.velocity[0]) > 0.1 or abs(hand_state.velocity[1]) > 0.1:
            vel_scale = 100
            end_point = (
                int(center_px[0] + hand_state.velocity[0] * vel_scale),
                int(center_px[1] + hand_state.velocity[1] * vel_scale)
            )
            cv2.arrowedLine(img, center_px, end_point, color, 2, tipLength=0.3)
    
    def _update_fps(self):
        """Update FPS counter"""
        current_time = time.time()
        if self.last_time > 0:
            dt = current_time - self.last_time
            if dt > 0:  # the clock can return the same value twice
                self.fps_counter.append(1.0 / dt)
        self.last_time = current_time
    
    def get_fps(self) -> float:
        """Get current average FPS"""
        if len(self.fps_counter) == 0:
            return 0.0
        return sum(self.fps_counter) / len(self.fps_counter)
    
    def get_statistics(self) -> Dict:
        """Get tracking statistics"""
        return {
            'fps': self.get_fps(),
            'frame_count': self.frame_count,
            'total_detections': self.total_detections,
            'successful_tracks': self.successful_tracks,
            'active_hands': len(self.hand_states),
            'total_hands_tracked': self.next_hand_id,
            'detection_rate': self.total_detections / max(self.frame_count, 1)
        }
    
    def reset_tracking(self):
        """Reset all tracking state"""
        self.hand_states.clear()
        self.hand_history.clear()
        self.kalman_filters.clear()
        self.last_seen.clear()
        self.fps_counter.clear()
        self.next_hand_id = 0
        self.frame_count = 0
        self.total_detections = 0
        self.successful_tracks = 0
    
    def cleanup(self):
        """Cleanup resources"""
        self.hand_landmarker.close()
        self.reset_tracking()
