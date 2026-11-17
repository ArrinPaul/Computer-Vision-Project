import os
import cv2
import mediapipe as mp
import math
import time
from collections import deque
import numpy as np

# Resolve relative to this file so the app starts from any working directory.
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "hand_landmarker.task"
)


class HandTracker:
    def __init__(
        self,
        max_hands=1,
        detection_con=0.7,
        track_con=0.5,
        static_image_mode=False,
    ):
        # MediaPipe Tasks API setup
        base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con,
            min_tracking_confidence=track_con,
        )
        self.hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

        # Drawing utils from new API
        self.mp_draw = mp.tasks.vision.drawing_utils
        self.mp_draw_styles = mp.tasks.vision.drawing_styles

        # Tracking state
        self.current_landmarks = None
        self.current_handedness = None
        self.hand_detected = False
        self.detection_confidence = 0.0

        # Smoothing and history
        self.position_history = deque(maxlen=3)
        self.gesture_history = deque(maxlen=5)

        # Landmark indices
        self.WRIST = 0
        self.THUMB_TIP = 4
        self.THUMB_IP = 3
        self.INDEX_TIP = 8
        self.INDEX_PIP = 6
        self.INDEX_MCP = 5
        self.MIDDLE_TIP = 12
        self.MIDDLE_PIP = 10
        self.RING_TIP = 16
        self.PINKY_TIP = 20

        # Gesture thresholds (normalized coordinates 0-1)
        self.PINCH_THRESHOLD = 0.04
        self.POINT_THRESHOLD = 0.03
        self.HAND_SIZE_THRESHOLD = 0.02

        # Performance tracking
        self.fps_counter = deque(maxlen=30)
        self.last_time = time.time()
        self._frame_count = 0

    def find_hands(self, img, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

        self._frame_count += 1
        timestamp_ms = int(time.time() * 1000)

        results = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)

        self.current_landmarks = None
        self.current_handedness = None
        self.hand_detected = False
        self.detection_confidence = 0.0

        hand_info = {
            'detected': False,
            'handedness': 'Unknown',
            'confidence': 0.0,
            'landmarks_count': 0,
            'hand_size': 0.0,
            'center': (0.5, 0.5)
        }

        if results.hand_landmarks and len(results.hand_landmarks) > 0:
            hand_landmarks = results.hand_landmarks[0]

            landmarks = []
            for lm in hand_landmarks:
                landmarks.append([lm.x, lm.y, lm.z])

            # Get handedness
            if results.handedness and len(results.handedness) > 0:
                handedness_info = results.handedness[0]
                hand_label = handedness_info[0].category_name
                hand_confidence = handedness_info[0].score
            else:
                hand_label = 'Unknown'
                hand_confidence = 0.0

            self.current_landmarks = landmarks
            self.current_handedness = hand_label
            self.hand_detected = True
            self.detection_confidence = hand_confidence

            hand_size = self._calculate_hand_size(landmarks)
            center = self._calculate_center(landmarks)

            hand_info.update({
                'detected': True,
                'handedness': hand_label,
                'confidence': hand_confidence,
                'landmarks_count': len(landmarks),
                'hand_size': hand_size,
                'center': center
            })

            if draw:
                self._draw_landmarks(img, hand_landmarks)

        self._update_fps()
        return img, self.current_landmarks, hand_info

    def get_finger_position(self, landmark_id):
        if not self.hand_detected or not self.current_landmarks:
            return None
        if 0 <= landmark_id < len(self.current_landmarks):
            lm = self.current_landmarks[landmark_id]
            return (lm[0], lm[1])
        return None

    def get_index_finger_tip(self):
        return self.get_finger_position(self.INDEX_TIP)

    def get_thumb_tip(self):
        return self.get_finger_position(self.THUMB_TIP)

    def detect_pinch(self):
        if not self.hand_detected:
            return False, 1.0
        thumb_pos = self.get_thumb_tip()
        index_pos = self.get_index_finger_tip()
        if thumb_pos is None or index_pos is None:
            return False, 1.0
        distance = math.sqrt(
            (thumb_pos[0] - index_pos[0]) ** 2 +
            (thumb_pos[1] - index_pos[1]) ** 2
        )
        is_pinching = distance < self.PINCH_THRESHOLD
        return is_pinching, distance

    def detect_pointing(self):
        if not self.hand_detected:
            return False, 0.0
        fingers_up = self._get_fingers_up()
        if len(fingers_up) >= 5:
            index_up = fingers_up[1] == 1
            middle_down = fingers_up[2] == 0
            ring_down = fingers_up[3] == 0
            pinky_down = fingers_up[4] == 0
            if index_up and middle_down and ring_down and pinky_down:
                return True, 0.9
        return False, 0.0

    def get_gesture(self):
        if not self.hand_detected:
            return 'none', 0.0
        is_pinching, pinch_distance = self.detect_pinch()
        if is_pinching:
            confidence = max(0.5, 1.0 - (pinch_distance / self.PINCH_THRESHOLD))
            return 'pinch', min(1.0, confidence)
        is_pointing, point_confidence = self.detect_pointing()
        if is_pointing:
            return 'point', point_confidence
        return 'open', 0.5

    def _get_fingers_up(self):
        if not self.current_landmarks:
            return [0, 0, 0, 0, 0]
        fingers = []
        thumb_tip = self.current_landmarks[self.THUMB_TIP]
        thumb_ip = self.current_landmarks[self.THUMB_IP]
        if self.current_handedness == 'Right':
            fingers.append(1 if thumb_tip[0] > thumb_ip[0] else 0)
        else:
            fingers.append(1 if thumb_tip[0] < thumb_ip[0] else 0)
        finger_tips = [self.INDEX_TIP, self.MIDDLE_TIP, self.RING_TIP, self.PINKY_TIP]
        finger_pips = [self.INDEX_PIP, self.MIDDLE_PIP, 14, 18]
        for tip_id, pip_id in zip(finger_tips, finger_pips):
            tip = self.current_landmarks[tip_id]
            pip = self.current_landmarks[pip_id]
            fingers.append(1 if tip[1] < pip[1] else 0)
        return fingers

    def _calculate_hand_size(self, landmarks):
        if len(landmarks) < 13:
            return 0.0
        wrist = landmarks[self.WRIST]
        middle_tip = landmarks[self.MIDDLE_TIP]
        distance = math.sqrt(
            (middle_tip[0] - wrist[0]) ** 2 +
            (middle_tip[1] - wrist[1]) ** 2
        )
        return distance

    def _calculate_center(self, landmarks):
        if not landmarks:
            return (0.5, 0.5)
        x_coords = [lm[0] for lm in landmarks]
        y_coords = [lm[1] for lm in landmarks]
        center_x = sum(x_coords) / len(x_coords)
        center_y = sum(y_coords) / len(y_coords)
        return (center_x, center_y)

    def _draw_landmarks(self, img, hand_landmarks):
        h, w, _ = img.shape
        # Draw connections
        connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
        self.mp_draw.draw_landmarks(
            image=img,
            landmark_list=hand_landmarks,
            connections=connections,
            landmark_drawing_spec=self.mp_draw_styles.get_default_hand_landmarks_style(),
            connection_drawing_spec=self.mp_draw_styles.get_default_hand_connections_style()
        )
        # Highlight important points
        if len(hand_landmarks) > self.INDEX_TIP:
            lm = hand_landmarks[self.INDEX_TIP]
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(img, (cx, cy), 8, (0, 0, 255), -1)
        if len(hand_landmarks) > self.THUMB_TIP:
            lm = hand_landmarks[self.THUMB_TIP]
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(img, (cx, cy), 8, (255, 0, 0), -1)

    def _update_fps(self):
        current_time = time.time()
        if self.last_time > 0:
            dt = current_time - self.last_time
            if dt > 0:  # the clock can return the same value twice
                self.fps_counter.append(1.0 / dt)
        self.last_time = current_time

    def get_fps(self):
        if len(self.fps_counter) == 0:
            return 0
        return sum(self.fps_counter) / len(self.fps_counter)

    def reset_tracking(self):
        self.current_landmarks = None
        self.current_handedness = None
        self.hand_detected = False
        self.detection_confidence = 0.0
        self.position_history.clear()
        self.gesture_history.clear()
        self.fps_counter.clear()

    def cleanup(self):
        if hasattr(self, 'hand_landmarker') and self.hand_landmarker:
            self.hand_landmarker.close()

    def get_legacy_landmark_list(self):
        if not self.current_landmarks:
            return []
        legacy_list = []
        for i, lm in enumerate(self.current_landmarks):
            legacy_list.append([i, lm[0], lm[1]])
        return legacy_list
