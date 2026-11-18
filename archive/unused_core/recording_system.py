"""
Recording & Playback System for Hand Gesture Control
Session recording, gesture logging, and playback capabilities

Phase 3.1 & 3.2 Implementation
"""

import cv2
import json
import time
import threading
from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime, timedelta
from collections import deque
import numpy as np

from module_manager import BaseModule, ModuleInfo, ModuleEvent


class RecordingState(Enum):
    """Recording states"""
    IDLE = "idle"
    RECORDING = "recording"
    PAUSED = "paused"
    PLAYBACK = "playback"
    STOPPED = "stopped"


class PlaybackMode(Enum):
    """Playback modes"""
    NORMAL = "normal"
    SLOWMO = "slowmo"
    FASTFORWARD = "fastforward"
    FRAME_BY_FRAME = "frame_by_frame"


@dataclass
class GestureLog:
    """Logged gesture event"""
    timestamp: float
    gesture_type: str
    confidence: float
    hand_position: Tuple[float, float]
    hand_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self):
        return {
            'timestamp': self.timestamp,
            'gesture_type': self.gesture_type,
            'confidence': self.confidence,
            'hand_position': self.hand_position,
            'hand_data': self.hand_data
        }


@dataclass
class FrameMetadata:
    """Metadata for recorded frame"""
    frame_number: int
    timestamp: float
    elapsed_time: float
    gestures: List[GestureLog] = field(default_factory=list)
    module_state: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self):
        return {
            'frame_number': self.frame_number,
            'timestamp': self.timestamp,
            'elapsed_time': self.elapsed_time,
            'gestures': [g.to_dict() for g in self.gestures],
            'module_state': self.module_state
        }


@dataclass
class SessionMetadata:
    """Session metadata"""
    session_id: str
    created_at: str
    total_frames: int = 0
    duration: float = 0.0
    fps: float = 30.0
    resolution: Tuple[int, int] = (1280, 720)
    gesture_count: int = 0
    description: str = ""
    tags: List[str] = field(default_factory=list)


class SessionRecorder:
    """Records session with frames, gestures, and metadata"""
    
    def __init__(self, session_id: str, output_dir: str = "album", fps: float = 30.0):
        self.session_id = session_id
        self.output_dir = Path(output_dir) / f"session_{session_id}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.fps = fps
        self.start_time = None
        self.is_recording = False
        self.frame_count = 0
        self.gesture_count = 0
        
        self.frames: List[np.ndarray] = []
        self.frame_metadata: List[FrameMetadata] = []
        self.all_gestures: List[GestureLog] = []
        self.module_states: List[Dict] = []
        
        self.lock = threading.Lock()
    
    def start(self) -> None:
        """Start recording"""
        self.is_recording = True
        self.start_time = time.time()
        self.frame_count = 0
        self.gesture_count = 0
    
    def stop(self) -> None:
        """Stop recording"""
        self.is_recording = False
    
    def record_frame(self, frame: np.ndarray, module_state: Optional[Dict] = None) -> None:
        """Record a frame"""
        if not self.is_recording or self.start_time is None:
            return
        
        with self.lock:
            elapsed = time.time() - self.start_time
            
            metadata = FrameMetadata(
                frame_number=self.frame_count,
                timestamp=time.time(),
                elapsed_time=elapsed,
                module_state=module_state or {}
            )
            
            self.frames.append(frame.copy())
            self.frame_metadata.append(metadata)
            self.frame_count += 1
    
    def log_gesture(self, gesture_log: GestureLog, frame_number: Optional[int] = None) -> None:
        """Log a gesture"""
        with self.lock:
            self.all_gestures.append(gesture_log)
            self.gesture_count += 1
            
            if frame_number is not None and frame_number < len(self.frame_metadata):
                self.frame_metadata[frame_number].gestures.append(gesture_log)
    
    def get_duration(self) -> float:
        """Get recording duration in seconds"""
        if self.start_time is None:
            return 0.0
        return time.time() - self.start_time
    
    def save_session(self, description: str = "", tags: List[str] = None) -> bool:
        """Save session to disk"""
        try:
            duration = self.get_duration()
            
            # Save metadata
            metadata = SessionMetadata(
                session_id=self.session_id,
                created_at=datetime.now().isoformat(),
                total_frames=self.frame_count,
                duration=duration,
                fps=self.fps,
                resolution=(0, 0),  # Will update when saving frames
                gesture_count=self.gesture_count,
                description=description,
                tags=tags or []
            )
            
            metadata_file = self.output_dir / "metadata.json"
            with open(metadata_file, 'w') as f:
                json.dump(asdict(metadata), f, indent=2)
            
            # Save frame metadata
            frame_meta_file = self.output_dir / "frames.json"
            frame_data = [fm.to_dict() for fm in self.frame_metadata]
            with open(frame_meta_file, 'w') as f:
                json.dump(frame_data, f, indent=2)
            
            # Save gestures
            gestures_file = self.output_dir / "gestures.json"
            gesture_data = [g.to_dict() for g in self.all_gestures]
            with open(gestures_file, 'w') as f:
                json.dump(gesture_data, f, indent=2)
            
            # Save frames as video
            if self.frames:
                height, width = self.frames[0].shape[:2]
                metadata.resolution = (width, height)
                
                video_file = self.output_dir / "video.mp4"
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                out = cv2.VideoWriter(str(video_file), fourcc, self.fps, (width, height))
                
                for frame in self.frames:
                    out.write(frame)
                out.release()
            
            return True
        except Exception as e:
            print(f"Error saving session: {e}")
            return False


class PlaybackEngine:
    """Plays back recorded sessions with gesture heatmaps"""
    
    def __init__(self, session_dir: str):
        self.session_dir = Path(session_dir)
        self.metadata: Optional[SessionMetadata] = None
        self.frame_metadata: List[FrameMetadata] = []
        self.gestures: List[GestureLog] = []
        self.frames: List[np.ndarray] = []
        
        self.current_frame = 0
        self.is_playing = False
        self.playback_speed = 1.0
        self.mode = PlaybackMode.NORMAL
        
        self._load_session()
    
    def _load_session(self) -> bool:
        """Load session from disk"""
        try:
            # Load metadata
            metadata_file = self.session_dir / "metadata.json"
            with open(metadata_file, 'r') as f:
                meta_dict = json.load(f)
                self.metadata = SessionMetadata(**meta_dict)
            
            # Load gestures first
            gestures_file = self.session_dir / "gestures.json"
            if gestures_file.exists():
                with open(gestures_file, 'r') as f:
                    gestures_data = json.load(f)
                    for g in gestures_data:
                        gesture_log = GestureLog(
                            timestamp=g['timestamp'],
                            gesture_type=g['gesture_type'],
                            confidence=g['confidence'],
                            hand_position=tuple(g['hand_position']),
                            hand_data=g.get('hand_data', {})
                        )
                        self.gestures.append(gesture_log)
            
            # Load frame metadata with gesture references
            frame_meta_file = self.session_dir / "frames.json"
            if frame_meta_file.exists():
                with open(frame_meta_file, 'r') as f:
                    frames_data = json.load(f)
                    for fm in frames_data:
                        # Reconstruct gestures for this frame
                        frame_gestures = []
                        if 'gestures' in fm:
                            for g in fm['gestures']:
                                gesture_log = GestureLog(
                                    timestamp=g['timestamp'],
                                    gesture_type=g['gesture_type'],
                                    confidence=g['confidence'],
                                    hand_position=tuple(g['hand_position']),
                                    hand_data=g.get('hand_data', {})
                                )
                                frame_gestures.append(gesture_log)
                        
                        metadata = FrameMetadata(
                            frame_number=fm['frame_number'],
                            timestamp=fm['timestamp'],
                            elapsed_time=fm['elapsed_time'],
                            gestures=frame_gestures,
                            module_state=fm.get('module_state', {})
                        )
                        self.frame_metadata.append(metadata)
            
            # Load video frames
            video_file = self.session_dir / "video.mp4"
            if video_file.exists():
                cap = cv2.VideoCapture(str(video_file))
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    self.frames.append(frame)
                cap.release()
            
            return True
        except Exception as e:
            print(f"Error loading session: {e}")
            return False
    
    def play(self) -> None:
        """Start playback"""
        self.is_playing = True
    
    def pause(self) -> None:
        """Pause playback"""
        self.is_playing = False
    
    def seek(self, frame_number: int) -> None:
        """Seek to frame"""
        self.current_frame = max(0, min(frame_number, len(self.frames) - 1))
    
    def next_frame(self) -> Optional[np.ndarray]:
        """Get next frame"""
        if self.current_frame >= len(self.frames):
            return None
        
        frame = self.frames[self.current_frame].copy()
        self.current_frame += 1
        
        return frame
    
    def get_current_frame(self) -> Optional[np.ndarray]:
        """Get current frame"""
        if self.current_frame >= len(self.frames):
            return None
        return self.frames[self.current_frame].copy()
    
    def get_frame_gestures(self, frame_number: int) -> List[GestureLog]:
        """Get gestures for frame"""
        if frame_number >= len(self.frame_metadata):
            return []
        return self.frame_metadata[frame_number].gestures
    
    def render_with_heatmap(self, frame_number: int, heatmap_size: int = 20) -> np.ndarray:
        """Render frame with gesture heatmap"""
        frame = self.frames[frame_number].copy() if frame_number < len(self.frames) else None
        if frame is None:
            return None
        
        h, w = frame.shape[:2]
        heatmap = np.zeros((h, w), dtype=np.float32)
        
        # Accumulate gestures
        for gesture in self.gestures:
            x, y = int(gesture.hand_position[0] * w), int(gesture.hand_position[1] * h)
            cv2.circle(heatmap, (x, y), heatmap_size, gesture.confidence, -1)
        
        # Normalize and colorize
        if heatmap.max() > 0:
            heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
            heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            frame = cv2.addWeighted(frame, 0.7, heatmap_color, 0.3, 0)
        
        return frame
    
    def get_gesture_timeline(self) -> Dict[str, int]:
        """Get gesture distribution over time"""
        timeline = {}
        for gesture in self.gestures:
            gesture_type = gesture.gesture_type
            timeline[gesture_type] = timeline.get(gesture_type, 0) + 1
        return timeline
    
    def get_progress(self) -> float:
        """Get playback progress (0.0-1.0)"""
        if not self.frames:
            return 0.0
        return min(1.0, self.current_frame / len(self.frames))


class RecordingAndPlaybackModule(BaseModule):
    """
    Recording & Playback Module
    
    Features:
    - Session recording with gesture logging
    - Multi-frame buffering
    - Gesture heatmap generation
    - Session playback with timeline
    - Performance analytics
    """
    
    def __init__(self, output_dir: str = "album"):
        module_info = ModuleInfo(
            module_id='recording',
            name='Recording & Playback Module',
            version='3.0',
            author='Gesture System',
            description='Session recording with gesture logging and playback',
            dependencies=['camera', 'gesture_engine'],
            config={}
        )
        super().__init__('recording', module_info)
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.current_session: Optional[SessionRecorder] = None
        self.playback_engine: Optional[PlaybackEngine] = None
        
        self.state = RecordingState.IDLE
        self.recording_stats = {
            'total_sessions': 0,
            'total_frames_recorded': 0,
            'total_gestures_logged': 0,
            'playback_sessions': 0
        }
    
    def initialize(self) -> bool:
        """Initialize module"""
        return True
    
    def process(self, frame: Any = None) -> Optional[np.ndarray]:
        """Main processing loop"""
        try:
            if self.state == RecordingState.RECORDING and self.current_session:
                if frame is not None:
                    self.current_session.record_frame(frame)
            
            elif self.state == RecordingState.PLAYBACK and self.playback_engine:
                if self.playback_engine.is_playing:
                    return self.playback_engine.next_frame()
            
            return None
        except Exception as e:
            print(f"Error in recording process: {e}")
            return None
    
    def handle_gesture(self, gesture_type: str, hand_position: Tuple[float, float],
                      hand_data: Optional[Dict] = None) -> None:
        """Log gesture during recording"""
        if self.state == RecordingState.RECORDING and self.current_session:
            gesture_log = GestureLog(
                timestamp=time.time(),
                gesture_type=gesture_type,
                confidence=1.0,
                hand_position=hand_position,
                hand_data=hand_data or {}
            )
            self.current_session.log_gesture(gesture_log)
            
            self.emit_event('gesture_logged', {
                'gesture_type': gesture_type,
                'timestamp': gesture_log.timestamp
            })
    
    def start_recording(self, session_name: Optional[str] = None) -> bool:
        """Start recording session"""
        try:
            if session_name is None:
                session_name = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            self.current_session = SessionRecorder(session_name, str(self.output_dir))
            self.current_session.start()
            self.state = RecordingState.RECORDING
            
            self.recording_stats['total_sessions'] += 1
            
            self.emit_event('recording_started', {
                'session_name': session_name,
                'timestamp': datetime.now().isoformat()
            })
            
            return True
        except Exception as e:
            print(f"Error starting recording: {e}")
            return False
    
    def stop_recording(self, description: str = "", tags: List[str] = None) -> bool:
        """Stop and save recording"""
        try:
            if not self.current_session:
                return False
            
            self.current_session.stop()
            success = self.current_session.save_session(description, tags)
            
            if success:
                self.recording_stats['total_frames_recorded'] += self.current_session.frame_count
                self.recording_stats['total_gestures_logged'] += self.current_session.gesture_count
                
                session_id = self.current_session.session_id
                self.current_session = None
                self.state = RecordingState.IDLE
                
                self.emit_event('recording_stopped', {
                    'session_id': session_id,
                    'frames': self.recording_stats['total_frames_recorded'],
                    'gestures': self.recording_stats['total_gestures_logged']
                })
                
                return True
            
            return False
        except Exception as e:
            print(f"Error stopping recording: {e}")
            return False
    
    def pause_recording(self) -> None:
        """Pause recording"""
        if self.current_session:
            self.current_session.stop()
            self.state = RecordingState.PAUSED
    
    def resume_recording(self) -> None:
        """Resume recording"""
        if self.current_session:
            self.current_session.start()
            self.state = RecordingState.RECORDING
    
    def start_playback(self, session_id: str) -> bool:
        """Start playback of session"""
        try:
            session_path = self.output_dir / f"session_{session_id}"
            if not session_path.exists():
                return False
            
            self.playback_engine = PlaybackEngine(str(session_path))
            self.playback_engine.play()
            self.state = RecordingState.PLAYBACK
            
            self.recording_stats['playback_sessions'] += 1
            
            self.emit_event('playback_started', {
                'session_id': session_id,
                'frames': len(self.playback_engine.frames),
                'duration': self.playback_engine.metadata.duration if self.playback_engine.metadata else 0
            })
            
            return True
        except Exception as e:
            print(f"Error starting playback: {e}")
            return False
    
    def stop_playback(self) -> None:
        """Stop playback"""
        if self.playback_engine:
            self.playback_engine.pause()
            self.state = RecordingState.IDLE
            self.playback_engine = None
    
    def get_sessions_list(self) -> List[Dict[str, Any]]:
        """Get list of available sessions"""
        sessions = []
        for session_dir in self.output_dir.glob("session_*"):
            if session_dir.is_dir():
                metadata_file = session_dir / "metadata.json"
                if metadata_file.exists():
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                    sessions.append(metadata)
        return sessions
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get module statistics"""
        stats = {
            'state': self.state.value,
            'total_sessions': self.recording_stats['total_sessions'],
            'total_frames_recorded': self.recording_stats['total_frames_recorded'],
            'total_gestures_logged': self.recording_stats['total_gestures_logged'],
            'playback_sessions': self.recording_stats['playback_sessions'],
            'available_sessions': len(self.get_sessions_list())
        }
        
        if self.current_session:
            stats['current_session_frames'] = self.current_session.frame_count
            stats['current_session_gestures'] = self.current_session.gesture_count
        
        if self.playback_engine:
            stats['playback_progress'] = self.playback_engine.get_progress()
            stats['current_frame'] = self.playback_engine.current_frame
        
        return stats
    
    def cleanup(self) -> None:
        """Clean up resources"""
        try:
            if self.state == RecordingState.RECORDING:
                self.stop_recording()
            
            if self.state == RecordingState.PLAYBACK:
                self.stop_playback()
        except Exception as e:
            print(f"Error during cleanup: {e}")
