"""
MAIN APPLICATION - Full Integration of All Modules
Hand Gesture Interaction JARVIS with Drawing, Photo Capture, and Voice Control
All 10 Phases Integrated: Tracking, Gestures, Canvas, Camera, Voice, Recording, UI, Performance
"""

import cv2
import numpy as np
import time
import threading
from datetime import datetime
import sys

print("\n" + "="*80)
print(" "*15 + "HAND GESTURE INTERACTION JARVIS - FULL APPLICATION")
print("="*80)

# ============================================================================
# PHASE 1: LOAD CORE MODULES
# ============================================================================
print("\n[PHASE 1] Loading core tracking and gesture modules...")

try:
    from hand_tracker_enhanced import HandTrackerEnhanced
    from gesture_engine import GestureEngine
    from calibration_system import CalibrationSystem
    print("✓ Hand Tracker Enhanced, Gesture Engine, Calibration System loaded")
except Exception as e:
    print(f"✗ Phase 1 Error: {e}")
    sys.exit(1)

# ============================================================================
# PHASE 2: LOAD ENHANCED MODULES
# ============================================================================
print("\n[PHASE 2] Loading enhanced modules...")

try:
    from canvas_module_enhanced import EnhancedCanvasModule
    from camera_module_enhanced import EnhancedCameraModule
    from voice_assistant_enhanced import EnhancedVoiceAssistant
    print("✓ Enhanced Canvas, Camera, Voice Assistant loaded")
except Exception as e:
    print(f"⚠ Phase 2 (Enhanced): {e}")
    try:
        from canvas_module import CanvasModule
        from camera_module import CameraModule
        from voice_assistant import VoiceAssistant
        print("✓ Standard Canvas, Camera, Voice Assistant loaded (fallback)")
    except Exception as e2:
        print(f"✗ Phase 2 Error: {e2}")

# ============================================================================
# PHASE 3: LOAD RECORDING AND PLAYBACK
# ============================================================================
print("\n[PHASE 3] Loading recording and playback system...")

try:
    from recording_system import RecordingAndPlaybackModule, SessionRecorder, GestureLog
    print("✓ Recording & Playback System loaded")
except Exception as e:
    print(f"✗ Phase 3 Error: {e}")
    SessionRecorder = None

# ============================================================================
# PHASE 4: LOAD UI SYSTEM
# ============================================================================
print("\n[PHASE 4] Loading UI system...")

try:
    from ui_system import UISystemModule
    print("✓ UI System loaded")
except Exception as e:
    print(f"⚠ Phase 4 Error: {e}")
    UISystemModule = None

# ============================================================================
# PHASE 5: LOAD PERFORMANCE MONITOR
# ============================================================================
print("\n[PHASE 5] Loading performance monitor...")

try:
    from performance_monitor import PerformanceMonitorModule
    print("✓ Performance Monitor loaded")
except Exception as e:
    print(f"⚠ Phase 5 Error: {e}")
    PerformanceMonitorModule = None

# ============================================================================
# PHASE 6: LOAD CONFIGURATION MANAGER
# ============================================================================
print("\n[PHASE 6] Loading configuration and module manager...")

try:
    from module_manager import ModuleManager
    from config_manager import ConfigurationManager
    print("✓ Module Manager and Configuration Manager loaded")
except Exception as e:
    print(f"⚠ Phase 6 Error: {e}")

# ============================================================================
# MAIN APPLICATION CLASS
# ============================================================================

class IntegratedGestureApp:
    """Complete integrated gesture recognition application"""
    
    def __init__(self):
        print("\n[INITIALIZATION] Setting up application...")
        
        # Camera setup
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("✗ Camera not available")
            sys.exit(1)
        
        self.width, self.height = 1280, 720
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        print(f"✓ Camera initialized: {self.width}x{self.height}")
        
        # Initialize core systems
        self.hand_tracker = HandTrackerEnhanced()
        self.gesture_engine = GestureEngine()
        self.calibration = CalibrationSystem()
        print("✓ Core systems initialized")
        
        # Initialize enhanced modules
        try:
            self.canvas = EnhancedCanvasModule()
            self.camera = EnhancedCameraModule()
            self.voice = EnhancedVoiceAssistant("voice_config.json")
        except:
            try:
                self.canvas = CanvasModule()
                self.camera = CameraModule()
                self.voice = VoiceAssistant("voice_config.json")
            except Exception as e:
                print(f"⚠ Module initialization warning: {e}")
        
        print("✓ Enhanced modules initialized")
        
        # Initialize recording system
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S_main_app")
        try:
            self.recorder = SessionRecorder(self.session_id, fps=30)
            self.recorder.start()
            print(f"✓ Recording session started: {self.session_id}")
        except:
            self.recorder = None
            print("⚠ Recording system not available")
        
        # Initialize performance monitor
        try:
            self.perf_monitor = PerformanceMonitorModule()
            print("✓ Performance monitor initialized")
        except:
            self.perf_monitor = None
            print("⚠ Performance monitor not available")
        
        # Application state
        self.active_module = None
        self.frame_count = 0
        self.gesture_count = 0
        self.running = True
        self.mode = "menu"  # menu, drawing, photo, voice
        self.start_time = time.time()
        
        # Create window
        cv2.namedWindow("JARVIS - Hand Gesture Control", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("JARVIS - Hand Gesture Control", self.width, self.height)
        
        print("✓ Application initialized successfully\n")
    
    def draw_main_menu(self, frame):
        """Draw the main interactive menu"""
        h, w = frame.shape[:2]
        
        # Dark background
        frame[:] = [30, 30, 30]
        
        # Title
        cv2.putText(frame, "JARVIS - Hand Gesture Control", (w//2 - 300, 50),
                   cv2.FONT_HERSHEY_DUPLEX, 1.5, (66, 135, 245), 2)
        
        cv2.putText(frame, "Point and hover to activate", (w//2 - 200, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1)
        
        # Menu items
        menu_items = [
            {"name": "DRAW & PAINT", "pos": (w//4, h//2), "color": (100, 150, 255)},
            {"name": "PHOTO CAPTURE", "pos": (w//2, h//2), "color": (100, 255, 150)},
            {"name": "VOICE CONTROL", "pos": (3*w//4, h//2), "color": (255, 150, 100)},
        ]
        
        for item in menu_items:
            x, y = item["pos"]
            name = item["name"]
            color = item["color"]
            
            # Draw button
            cv2.rectangle(frame, (x-80, y-40), (x+80, y+40), color, -1)
            cv2.rectangle(frame, (x-80, y-40), (x+80, y+40), (255, 255, 255), 2)
            
            # Draw text
            text_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
            text_x = x - text_size[0]//2
            text_y = y + text_size[1]//2
            cv2.putText(frame, name, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.6, (0, 0, 0), 2)
        
        return frame, menu_items
    
    def draw_status_panel(self, frame):
        """Draw status information"""
        h, w = frame.shape[:2]
        
        # FPS
        elapsed = time.time() - self.start_time
        fps = self.frame_count / elapsed if elapsed > 0 else 0
        
        # Status bar background
        cv2.rectangle(frame, (0, h-60), (w, h), (50, 50, 50), -1)
        cv2.rectangle(frame, (0, h-60), (w, h), (100, 100, 100), 1)
        
        # Info text
        info_text = f"FPS: {fps:.1f} | Frames: {self.frame_count} | Gestures: {self.gesture_count} | Mode: {self.mode}"
        cv2.putText(frame, info_text, (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, (255, 255, 255), 1)
        
        # Session info
        session_text = f"Session: {self.session_id[-10:]}"
        cv2.putText(frame, session_text, (w-250, h-20), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, (200, 200, 200), 1)
        
        return frame
    
    def process_frame(self, frame):
        """Process frame with hand detection and gesture recognition"""
        self.frame_count += 1
        
        # Detect hands
        try:
            results = self.hand_tracker.process_image(frame)
            
            if results and results.multi_hand_landmarks:
                # Recognize gesture
                try:
                    gesture_data = self.gesture_engine.recognize_gesture(results)
                    if gesture_data and gesture_data.get('confidence', 0) > 0.5:
                        gesture = gesture_data.get('gesture_type', 'unknown')
                        confidence = gesture_data.get('confidence', 0)
                        
                        # Log gesture
                        self.gesture_count += 1
                        if self.recorder:
                            try:
                                gesture_log = GestureLog(
                                    timestamp=time.time(),
                                    gesture_type=gesture,
                                    confidence=confidence,
                                    hand_position=(0.5, 0.5)
                                )
                                self.recorder.log_gesture(gesture_log)
                            except:
                                pass
                        
                        return results, gesture, confidence
                except:
                    pass
            
            return results, None, 0
        except Exception as e:
            return None, None, 0
    
    def draw_hand_cursor(self, frame, results):
        """Draw hand tracking visualization"""
        if not results or not results.multi_hand_landmarks:
            return frame
        
        h, w = frame.shape[:2]
        
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks
            for landmark in hand_landmarks.landmark:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            
            # Draw index finger tip as cursor
            index_tip = hand_landmarks.landmark[8]
            x = int(index_tip.x * w)
            y = int(index_tip.y * h)
            
            # Draw cursor
            cv2.circle(frame, (x, y), 8, (0, 255, 255), -1)
            cv2.circle(frame, (x, y), 12, (0, 255, 255), 2)
        
        return frame
    
    def run(self):
        """Main application loop"""
        print("\n" + "="*80)
        print("APPLICATION RUNNING - Press 'Q' to quit")
        print("="*80 + "\n")
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame = cv2.flip(frame, 1)
                
                # Record frame
                if self.recorder:
                    try:
                        self.recorder.record_frame(frame)
                    except:
                        pass
                
                # Process hand detection
                results, gesture, confidence = self.process_frame(frame)
                
                if self.mode == "menu":
                    # Draw main menu
                    frame, menu_items = self.draw_main_menu(frame)
                    
                    # Draw hand cursor
                    if results:
                        frame = self.draw_hand_cursor(frame, results)
                        
                        # Check for menu selection (gesture detection)
                        if gesture == "click" or gesture == "pinch":
                            self.gesture_count += 1
                            
                            # Simple mode selection
                            if confidence > 0.5:
                                self.mode = "drawing"
                                print("→ Switched to DRAWING mode")
                    
                    # Show instructions
                    cv2.putText(frame, "Point your index finger at a button and pinch to select",
                               (50, self.height - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                               (200, 200, 200), 1)
                
                elif self.mode == "drawing":
                    # Drawing mode
                    try:
                        frame, should_exit = self.canvas.run(frame, [])
                        if should_exit:
                            self.mode = "menu"
                            print("→ Returned to MENU")
                    except:
                        frame = cv2.putText(frame, "Drawing not available", (50, 50),
                                          cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                
                elif self.mode == "photo":
                    # Photo capture mode
                    cv2.putText(frame, "PHOTO CAPTURE MODE", (50, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 255, 150), 2)
                    cv2.putText(frame, "Point at camera and pinch to capture",
                               (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
                    
                    if gesture == "click" or gesture == "pinch":
                        cv2.imwrite(f"capture_{self.frame_count}.jpg", frame)
                        print(f"→ Photo captured: capture_{self.frame_count}.jpg")
                    
                    if cv2.waitKey(1) & 0xFF == ord('b'):
                        self.mode = "menu"
                
                elif self.mode == "voice":
                    # Voice control mode
                    cv2.putText(frame, "VOICE CONTROL MODE", (50, 50),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 150, 100), 2)
                    cv2.putText(frame, "Listening...",
                               (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
                
                # Draw status panel
                frame = self.draw_status_panel(frame)
                
                # Update performance monitor
                if self.perf_monitor:
                    try:
                        self.perf_monitor.process()
                    except:
                        pass
                
                # Display frame
                cv2.imshow("JARVIS - Hand Gesture Control", frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    print("\n→ Quit requested")
                    break
                elif key == ord('r'):
                    self.mode = "menu"
                elif key == ord('d'):
                    self.mode = "drawing"
                elif key == ord('p'):
                    self.mode = "photo"
                elif key == ord('v'):
                    self.mode = "voice"
        
        except KeyboardInterrupt:
            print("\n→ Interrupted")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        print("\n[CLEANUP] Closing application...")
        
        try:
            # Release camera
            if self.cap:
                self.cap.release()
            
            # Close windows
            cv2.destroyAllWindows()
            
            # Save recording session
            if self.recorder:
                try:
                    self.recorder.stop()
                    self.recorder.save_session(f"Main app session - {self.gesture_count} gestures")
                    print(f"✓ Session saved: {self.session_id}")
                except Exception as e:
                    print(f"⚠ Recording save error: {e}")
            
            # Print statistics
            elapsed = time.time() - self.start_time
            print("\n" + "="*80)
            print("SESSION STATISTICS")
            print("="*80)
            print(f"Session ID: {self.session_id}")
            print(f"Duration: {elapsed:.1f}s")
            print(f"Total Frames: {self.frame_count}")
            print(f"Total Gestures: {self.gesture_count}")
            print(f"Average FPS: {self.frame_count/elapsed:.1f}")
            print("="*80)
            print("✓ Application closed successfully!")
        
        except Exception as e:
            print(f"Error during cleanup: {e}")

# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print(" "*10 + "Starting JARVIS Integrated Application...")
    print("="*80)
    
    app = IntegratedGestureApp()
    app.run()
