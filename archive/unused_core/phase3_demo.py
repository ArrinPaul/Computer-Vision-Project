"""
Phase 3 Integration Demo - Recording & Playback System
Demonstrates complete session recording with gesture logging and playback
"""

import sys
import time
import numpy as np
from pathlib import Path
from datetime import datetime
import json

from recording_system import (
    RecordingAndPlaybackModule,
    SessionRecorder,
    PlaybackEngine,
    GestureLog,
    RecordingState,
    PlaybackMode
)


def demo_recording():
    """Demonstrate session recording"""
    print("\n" + "="*70)
    print("PHASE 3.1: SESSION RECORDING DEMO")
    print("="*70)
    
    # Create recorder
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    recorder = SessionRecorder(session_id, output_dir="album", fps=30.0)
    
    print(f"\n[OK] Created recorder for session: {session_id}")
    
    # Start recording
    recorder.start()
    print("[OK] Recording started")
    
    # Simulate recording frames
    print("\n[RECORDING] 150 frames...")
    for frame_num in range(150):
        # Create dummy frame
        frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        recorder.record_frame(frame)
        
        # Log some gestures periodically
        if frame_num % 15 == 0:
            gesture = GestureLog(
                timestamp=time.time(),
                gesture_type="swipe_right",
                confidence=0.95,
                hand_position=(np.random.rand(), np.random.rand()),
                hand_data={'velocity': 2.5}
            )
            recorder.log_gesture(gesture, frame_num)
        
        if frame_num % 30 == 0 and frame_num > 0:
            gesture = GestureLog(
                timestamp=time.time(),
                gesture_type="click",
                confidence=0.92,
                hand_position=(np.random.rand(), np.random.rand()),
                hand_data={'pressure': 1.0}
            )
            recorder.log_gesture(gesture, frame_num)
    
    print(f"[OK] Recording complete: {recorder.frame_count} frames, {recorder.gesture_count} gestures")
    
    # Stop and save
    recorder.stop()
    saved = recorder.save_session(
        description="Demo session with gesture logging",
        tags=["demo", "phase3", "testing"]
    )
    
    if saved:
        print("[OK] Session saved successfully")
        return session_id
    else:
        print("[ERROR] Failed to save session")
        return None


def demo_playback(session_id):
    """Demonstrate session playback"""
    print("\n" + "="*70)
    print("PHASE 3.2: SESSION PLAYBACK DEMO")
    print("="*70)
    
    session_dir = Path("album") / f"session_{session_id}"
    engine = PlaybackEngine(str(session_dir))
    
    print(f"\n[OK] Loaded session: {session_id}")
    print(f"     Total frames: {len(engine.frames)}")
    print(f"     Total gestures: {len(engine.gestures)}")
    
    if engine.metadata:
        print(f"     Duration: {engine.metadata.duration:.2f}s")
        print(f"     FPS: {engine.metadata.fps}")
        print(f"     Resolution: {engine.metadata.resolution}")
    
    # Show gesture timeline
    print("\n[STATS] Gesture Timeline:")
    timeline = engine.get_gesture_timeline()
    for gesture_type, count in timeline.items():
        print(f"     {gesture_type}: {count} occurrences")
    
    # Demonstrate playback
    print("\n[PLAYBACK] Sample:")
    engine.play()
    
    # Simulate playback
    frames_to_show = min(5, len(engine.frames))
    for i in range(frames_to_show):
        frame = engine.get_current_frame()
        progress = engine.get_progress()
        frame_num = engine.current_frame
        
        print(f"     Frame {frame_num}: Progress {progress*100:.1f}%")
        
        gestures = engine.get_frame_gestures(engine.current_frame)
        if gestures:
            for g in gestures:
                print(f"           {g.gesture_type} (confidence: {g.confidence:.2f})")
        
        engine.next_frame()
    
    print("\n[OK] Playback demonstration complete")


def demo_module_integration():
    """Demonstrate full module integration"""
    print("\n" + "="*70)
    print("PHASE 3: FULL MODULE INTEGRATION DEMO")
    print("="*70)
    
    # Initialize module
    module = RecordingAndPlaybackModule(output_dir="album")
    print(f"\n[OK] Initialized {module.info.name}")
    print(f"     Version: {module.info.version}")
    print(f"     Module ID: {module.module_id}")
    
    # Start recording
    print("\n[RECORDING] Starting recording through module...")
    success = module.start_recording(session_name=datetime.now().strftime("%Y%m%d_%H%M%S_module"))
    print(f"{'[OK]' if success else '[ERROR]'} Recording started")
    
    # Simulate processing
    print("\n[PROCESSING] Processing frames...")
    for i in range(100):
        frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
        module.process(frame)
        
        if i % 20 == 0 and i > 0:
            module.handle_gesture(
                gesture_type="open_hand",
                hand_position=(np.random.rand(), np.random.rand()),
                hand_data={'fingers': 5}
            )
    
    # Stop recording
    print("\n[STOPPING] Stopping recording...")
    stopped = module.stop_recording(
        description="Module integration test",
        tags=["integration", "test"]
    )
    print(f"{'[OK]' if stopped else '[ERROR]'} Recording stopped")
    
    # Get statistics
    print("\n[STATS] Module Statistics:")
    stats = module.get_statistics()
    for key, value in stats.items():
        if key != 'available_sessions':
            print(f"     {key}: {value}")
    
    # List available sessions
    print("\n[SESSIONS] Available Sessions:")
    sessions = module.get_sessions_list()
    for session in sessions[-3:]:  # Show last 3
        print(f"     {session['session_id']}")
        print(f"          Frames: {session['total_frames']}, Gestures: {session['gesture_count']}")
        print(f"          Duration: {session['duration']:.2f}s")


def demo_analysis():
    """Demonstrate gesture analysis"""
    print("\n" + "="*70)
    print("PHASE 3: GESTURE ANALYSIS DEMO")
    print("="*70)
    
    # Load a recent session
    album_dir = Path("album")
    sessions = sorted([d for d in album_dir.glob("session_*") if d.is_dir()])
    
    if not sessions:
        print("No sessions available for analysis")
        return
    
    latest_session = sessions[-1]
    session_id = latest_session.name.replace("session_", "")
    
    engine = PlaybackEngine(str(latest_session))
    
    print(f"\n[OK] Analyzing session: {session_id}")
    
    # Gesture statistics
    print("\n[STATS] Gesture Statistics:")
    gesture_counts = {}
    for gesture in engine.gestures:
        gesture_type = gesture.gesture_type
        gesture_counts[gesture_type] = gesture_counts.get(gesture_type, 0) + 1
    
    for gesture_type, count in sorted(gesture_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"     {gesture_type}: {count} times")
    
    # Confidence analysis
    if engine.gestures:
        confidences = [g.confidence for g in engine.gestures]
        print(f"\n[METRICS] Confidence Metrics:")
        print(f"     Average: {np.mean(confidences):.3f}")
        print(f"     Min: {np.min(confidences):.3f}")
        print(f"     Max: {np.max(confidences):.3f}")
    
    # Temporal analysis
    if engine.gestures:
        print(f"\n[TEMPORAL] Temporal Analysis:")
        timestamps = [g.timestamp for g in engine.gestures]
        if len(timestamps) > 1:
            intervals = np.diff(timestamps)
            print(f"     Average gesture interval: {np.mean(intervals):.3f}s")
            print(f"     Gestures per minute: {len(engine.gestures) / (max(timestamps) - min(timestamps)) * 60:.1f}")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("PHASE 3 RECORDING & PLAYBACK SYSTEM - COMPREHENSIVE DEMO")
    print("="*60)
    
    try:
        # Run demos
        session_id = demo_recording()
        
        if session_id:
            demo_playback(session_id)
            demo_module_integration()
            demo_analysis()
        
        print("\n" + "="*60)
        print("[SUCCESS] PHASE 3 DEMO COMPLETED SUCCESSFULLY")
        print("="*60)
        
    except Exception as e:
        print(f"\n[ERROR] Error during demo: {e}")
        import traceback
        traceback.print_exc()
