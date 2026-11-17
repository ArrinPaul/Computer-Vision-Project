"""
Interactive Hand Gesture Application - Real-time interaction with the system
Allows live camera input and gesture recognition
"""

import cv2
import numpy as np
from datetime import datetime
import threading
import time

print("\n" + "="*80)
print(" "*15 + "HAND GESTURE INTERACTION JARVIS - INTERACTIVE MODE")
print("="*80)

# Initialize modules
print("\n[LOADING MODULES]")
try:
    from hand_tracker_enhanced import HandTrackerEnhanced
    from gesture_engine import GestureEngine
    from calibration_system import CalibrationSystem
    from recording_system import SessionRecorder, GestureLog
    
    print("✓ All modules loaded successfully")
except Exception as e:
    print(f"✗ Failed to load modules: {e}")
    exit(1)

# Initialize systems
print("\n[INITIALIZING SYSTEMS]")
hand_tracker = HandTrackerEnhanced()
gesture_engine = GestureEngine()
calibration = CalibrationSystem()

session_id = datetime.now().strftime("%Y%m%d_%H%M%S_interactive")
recorder = SessionRecorder(session_id, fps=30)
recorder.start()

print(f"✓ Hand Tracker initialized")
print(f"✓ Gesture Engine initialized")
print(f"✓ Recording session: {session_id}")

# Open camera
print("\n[OPENING CAMERA]")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("✗ Camera not available")
    exit(1)

# Set camera properties
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

print("✓ Camera opened (1280x720 @ 30FPS)")

# Variables for tracking
frame_count = 0
gesture_count = 0
detected_gestures = {}
start_time = time.time()

print("\n" + "="*80)
print("INTERACTIVE MODE - Press 'q' to quit and save session")
print("="*80 + "\n")

try:
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("✗ Failed to read frame from camera")
            break
        
        frame_count += 1
        
        # Process frame for hand detection
        try:
            results = hand_tracker.process_image(frame)
            
            # Display frame info
            cv2.putText(frame, f"Frame: {frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Gestures: {gesture_count}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # If hands detected
            if results and results.multi_hand_landmarks:
                hand_count = len(results.multi_hand_landmarks)
                cv2.putText(frame, f"Hands Detected: {hand_count}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                # Try to recognize gesture
                try:
                    gesture_data = gesture_engine.recognize_gesture(results)
                    if gesture_data and gesture_data.get('gesture_type'):
                        gesture_type = gesture_data['gesture_type']
                        confidence = gesture_data.get('confidence', 0)
                        
                        # Display gesture
                        cv2.putText(frame, f"Gesture: {gesture_type.upper()}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        cv2.putText(frame, f"Confidence: {confidence:.2%}", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        
                        # Log gesture
                        if confidence > 0.5:
                            gesture_count += 1
                            gesture_log = GestureLog(
                                timestamp=time.time(),
                                gesture_type=gesture_type,
                                confidence=confidence,
                                hand_position=(0.5, 0.5)
                            )
                            recorder.log_gesture(gesture_log)
                            detected_gestures[gesture_type] = detected_gestures.get(gesture_type, 0) + 1
                            print(f"  → Detected: {gesture_type} ({confidence:.2%})")
                
                except Exception as e:
                    pass
                
                # Draw hand landmarks
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        for landmark in hand_landmarks.landmark:
                            x = int(landmark.x * frame.shape[1])
                            y = int(landmark.y * frame.shape[0])
                            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            else:
                cv2.putText(frame, "No hands detected", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2)
            
            # Record frame
            recorder.record_frame(frame)
            
            # Display frame
            cv2.imshow('Hand Gesture Recognition - Press Q to quit', frame)
            
        except Exception as e:
            print(f"✗ Error processing frame: {e}")
        
        # Check for quit key
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            print("\n[QUITTING]")
            break
        
        # Show stats every 30 frames
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            fps = frame_count / elapsed
            print(f"Frame {frame_count} | FPS: {fps:.1f} | Gestures: {gesture_count}")

except KeyboardInterrupt:
    print("\n[INTERRUPTED]")

finally:
    print("\n[CLOSING APPLICATION]")
    
    # Release camera
    cap.release()
    cv2.destroyAllWindows()
    print("✓ Camera released")
    
    # Save session
    recorder.stop()
    if recorder.save_session(description=f"Interactive session with {gesture_count} gestures detected"):
        print(f"✓ Session saved successfully")
    
    # Print statistics
    elapsed = time.time() - start_time
    fps = frame_count / elapsed if elapsed > 0 else 0
    
    print("\n" + "="*80)
    print("SESSION STATISTICS")
    print("="*80)
    print(f"Session ID: {session_id}")
    print(f"Total Frames: {frame_count}")
    print(f"Total Gestures: {gesture_count}")
    print(f"Duration: {elapsed:.1f}s")
    print(f"Average FPS: {fps:.1f}")
    print(f"\nGestures Detected:")
    for gesture_type, count in sorted(detected_gestures.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {gesture_type}: {count}")
    print(f"\nSession saved to: album/session_{session_id}/")
    print("="*80)
    print("✓ Application closed successfully!")
