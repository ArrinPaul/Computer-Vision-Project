"""
Phase 1 Integration Demo - Enhanced Hand Gesture System
Demonstrates all Phase 1 features:
- Multi-hand tracking with pose classification
- Advanced gesture recognition (20+ gestures)
- Coordinate calibration and transformation
"""

import cv2
import numpy as np
import time
import sys
from typing import List, Tuple

# Import Phase 1 components
from hand_tracker_enhanced import HandTrackerEnhanced, HandState
from gesture_engine import GestureEngine, GestureEvent, GestureType
from calibration_system import CalibrationSystem


class Phase1DemoApp:
    """Demonstration application for Phase 1 features"""
    
    def __init__(
        self,
        camera_id: int = 0,
        window_width: int = 1280,
        window_height: int = 720
    ):
        """Initialize Phase 1 Demo Application"""
        # Camera setup
        self.cap = cv2.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, window_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, window_height)
        
        self.window_width = window_width
        self.window_height = window_height
        
        # Initialize Phase 1 systems
        print("Initializing Phase 1 Systems...")
        
        self.hand_tracker = HandTrackerEnhanced(
            max_hands=2,
            detection_con=0.8,
            track_con=0.7,
            enable_kalman=True,
            history_size=10
        )
        print("✓ Hand Tracker initialized (Multi-hand, Pose Classification, Kalman Filter)")
        
        self.gesture_engine = GestureEngine(
            min_confidence=0.7,
            swipe_velocity_threshold=1.5,
            swipe_min_distance=0.15,
            hold_duration=0.5
        )
        print("✓ Gesture Engine initialized (20+ Gestures, Velocity Detection)")
        
        self.calibration_system = CalibrationSystem(
            camera_resolution=(window_width, window_height),
            screen_resolution=(1920, 1080)
        )
        print("✓ Calibration System initialized (Coordinate Transformation, Perspective Correction)")
        
        # UI state
        self.show_debug = True
        self.show_landmarks = True
        self.show_calibration = False
        self.calibration_mode = False
        self.recording_gestures = False
        
        # Statistics
        self.frame_count = 0
        self.gesture_log: List[GestureEvent] = []
        
        # Windows
        cv2.namedWindow("Phase 1 - Enhanced Hand Gesture System", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Phase 1 - Enhanced Hand Gesture System", window_width, window_height)
    
    def run(self) -> None:
        """Run the demo application"""
        print("\n" + "="*60)
        print("PHASE 1 - ENHANCED HAND GESTURE SYSTEM DEMO")
        print("="*60)
        print("\nControls:")
        print("  'q'     - Quit")
        print("  'd'     - Toggle debug info")
        print("  'l'     - Toggle landmarks")
        print("  'c'     - Toggle calibration view")
        print("  'k'     - Start calibration (4-point)")
        print("  'g'     - Toggle gesture logging")
        print("  'r'     - Reset tracking")
        print("  SPACE   - Calibration point (during calibration)")
        print("="*60 + "\n")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Error reading frame")
                break
            
            self.frame_count += 1
            
            # Flip frame for selfie view
            frame = cv2.flip(frame, 1)
            
            # Phase 1.1: Detect hands with enhanced tracking
            frame, hand_states = self.hand_tracker.find_hands(frame, draw=self.show_landmarks)
            
            # Phase 1.2: Detect gestures
            gestures = self.gesture_engine.detect_gestures(hand_states)
            
            # Phase 1.3: Transform coordinates using calibration
            transformed_positions = []
            for hand in hand_states:
                transformed = self.calibration_system.transform_point(hand.center[0], hand.center[1])
                transformed_positions.append(transformed)
            
            # Draw UI
            self._draw_ui(frame, hand_states, gestures, transformed_positions)
            
            # Handle calibration mode
            if self.calibration_mode:
                frame = self.calibration_system.visualize_calibration(frame)
            elif self.show_calibration:
                frame = self.calibration_system.visualize_calibration(frame)
            
            # Draw debug info
            if self.show_debug:
                self._draw_debug_info(frame, hand_states, gestures)
            
            # Display frame
            cv2.imshow("Phase 1 - Enhanced Hand Gesture System", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('d'):
                self.show_debug = not self.show_debug
                print(f"Debug: {'ON' if self.show_debug else 'OFF'}")
            elif key == ord('l'):
                self.show_landmarks = not self.show_landmarks
                print(f"Landmarks: {'ON' if self.show_landmarks else 'OFF'}")
            elif key == ord('c'):
                self.show_calibration = not self.show_calibration
                print(f"Calibration View: {'ON' if self.show_calibration else 'OFF'}")
            elif key == ord('k'):
                self._start_calibration()
            elif key == ord('g'):
                self.recording_gestures = not self.recording_gestures
                print(f"Gesture Logging: {'ON' if self.recording_gestures else 'OFF'}")
                if self.recording_gestures:
                    self.gesture_log.clear()
            elif key == ord('r'):
                self.hand_tracker.reset_tracking()
                self.gesture_engine.reset()
                print("Tracking and gestures reset")
            elif key == 32:  # Space
                if self.calibration_mode:
                    self._add_calibration_point()
        
        self.cleanup()
    
    def _start_calibration(self) -> None:
        """Start 4-point calibration mode"""
        self.calibration_mode = True
        self.calibration_system.start_calibration("four_point")
        print("\nCalibration Mode Started")
        print("Click on 4 corners of your working area in order:")
        print("1. Top-left, 2. Top-right, 3. Bottom-right, 4. Bottom-left")
        print("Press SPACE when ready for each point")
    
    def _add_calibration_point(self) -> None:
        """Add a calibration point (placeholder - needs mouse interaction)"""
        # In a real app, this would use mouse callback
        print("Calibration point added (placeholder)")
    
    def _draw_ui(
        self,
        frame: np.ndarray,
        hand_states: List[HandState],
        gestures: List[GestureEvent],
        transformed_positions: List[Tuple[float, float]]
    ) -> None:
        """Draw UI elements on frame"""
        h, w = frame.shape[:2]
        
        # Title
        cv2.putText(frame, "PHASE 1: Enhanced Hand Gesture System", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        # Hand count
        cv2.putText(frame, f"Hands: {len(hand_states)}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        
        # Draw hand information
        for i, (hand, trans_pos) in enumerate(zip(hand_states, transformed_positions)):
            y_offset = 110 + i * 80
            
            # Hand ID and handedness
            hand_info = f"Hand {hand.hand_id}: {hand.handedness[0]}"
            cv2.putText(frame, hand_info, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Pose
            pose_info = f"Pose: {hand.pose.value} ({hand.pose_confidence:.2f})"
            cv2.putText(frame, pose_info, (10, y_offset + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 128), 1)
            
            # Velocity
            vel_mag = (hand.velocity[0]**2 + hand.velocity[1]**2)**0.5
            vel_info = f"Velocity: {vel_mag:.2f}"
            cv2.putText(frame, vel_info, (10, y_offset + 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 128, 0), 1)
            
            # Transformed coordinates
            trans_x = int(trans_pos[0] * w)
            trans_y = int(trans_pos[1] * h)
            cv2.circle(frame, (trans_x, trans_y), 8, (0, 255, 0), -1)
        
        # Draw detected gestures
        if gestures:
            gesture_y = 50
            cv2.putText(frame, "Detected Gestures:", (w - 350, gesture_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            for i, gesture in enumerate(gestures[:5]):  # Show top 5
                gesture_text = f"{gesture.gesture_type.value}: {gesture.confidence:.2f}"
                cv2.putText(frame, gesture_text, (w - 350, gesture_y + 30 + i*25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)
                
                # Log if enabled
                if self.recording_gestures:
                    self.gesture_log.append(gesture)
    
    def _draw_debug_info(
        self,
        frame: np.ndarray,
        hand_states: List[HandState],
        gestures: List[GestureEvent]
    ) -> None:
        """Draw debug information"""
        h, w = frame.shape[:2]
        
        # FPS
        fps = self.hand_tracker.get_fps()
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 200, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Tracking statistics
        stats = self.hand_tracker.get_statistics()
        stats_text = f"Frames: {stats['frame_count']} | Detections: {stats['total_detections']}"
        cv2.putText(frame, stats_text, (10, h - 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        det_rate = stats['detection_rate']
        cv2.putText(frame, f"Detection Rate: {det_rate:.1%}", (10, h - 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Gesture statistics
        gesture_stats = self.gesture_engine.get_statistics()
        cv2.putText(frame, f"Total Gestures: {gesture_stats['total_gestures']}", (10, h - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Calibration info
        cal_info = self.calibration_system.get_calibration_info()
        cal_status = "✓ Calibrated" if cal_info['is_calibrated'] else "✗ Not Calibrated"
        cv2.putText(frame, f"Calibration: {cal_status}", (w - 350, h - 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    def cleanup(self) -> None:
        """Cleanup resources"""
        print("\nCleaning up...")
        
        # Print statistics
        print("\n" + "="*60)
        print("SESSION STATISTICS")
        print("="*60)
        
        tracker_stats = self.hand_tracker.get_statistics()
        print(f"\nHand Tracking:")
        print(f"  Total Frames: {tracker_stats['frame_count']}")
        print(f"  Total Detections: {tracker_stats['total_detections']}")
        print(f"  Average FPS: {tracker_stats['fps']:.1f}")
        print(f"  Detection Rate: {tracker_stats['detection_rate']:.1%}")
        
        gesture_stats = self.gesture_engine.get_statistics()
        print(f"\nGesture Recognition:")
        print(f"  Total Gestures Detected: {gesture_stats['total_gestures']}")
        print(f"  Gesture Types: {len(gesture_stats['gesture_counts'])}")
        for gesture, count in sorted(gesture_stats['gesture_counts'].items(), key=lambda x: x[1], reverse=True):
            print(f"    {gesture}: {count}")
        
        cal_info = self.calibration_system.get_calibration_info()
        print(f"\nCalibration:")
        print(f"  Status: {'Calibrated' if cal_info['is_calibrated'] else 'Not Calibrated'}")
        if cal_info['current_profile']:
            print(f"  Current Profile: {cal_info['current_profile']}")
        print(f"  Available Profiles: {cal_info['available_profiles']}")
        
        if self.recording_gestures and self.gesture_log:
            print(f"\nGesture Log: {len(self.gesture_log)} gestures recorded")
        
        print("="*60 + "\n")
        
        # Cleanup resources
        self.hand_tracker.cleanup()
        self.cap.release()
        cv2.destroyAllWindows()
        print("✓ Cleanup complete")


def main():
    """Main entry point"""
    try:
        app = Phase1DemoApp(
            camera_id=0,
            window_width=1280,
            window_height=720
        )
        app.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
