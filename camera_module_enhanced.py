"""
Enhanced Camera Module for Gesture-based Photo/Video Capture
Supports multiple cameras, real-time filters, gesture control, and recording

Phase 2.3 Implementation
"""

import cv2
import numpy as np
import threading
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime
from collections import deque
import json

from module_manager import BaseModule, ModuleInfo, ModuleEvent


class FilterType(Enum):
    """Available image filters"""
    NONE = "none"
    GRAYSCALE = "grayscale"
    BLUR = "blur"
    GAUSSIAN_BLUR = "gaussian_blur"
    BILATERAL_BLUR = "bilateral_blur"
    EDGE_DETECTION = "edge_detection"
    CANNY_EDGE = "canny_edge"
    CARTOON = "cartoon"
    SEPIA = "sepia"
    NEGATIVE = "negative"
    THRESHOLD = "threshold"
    MORPHOLOGICAL = "morphological"
    BRIGHTNESS = "brightness"
    CONTRAST = "contrast"
    SATURATION = "saturation"


class CaptureMode(Enum):
    """Capture modes"""
    PREVIEW = "preview"
    PHOTO = "photo"
    VIDEO = "video"
    BURST = "burst"


@dataclass
class CameraInfo:
    """Camera information and capabilities"""
    camera_id: int
    name: str
    resolution: Tuple[int, int]
    fps: float
    is_available: bool = True
    supported_resolutions: List[Tuple[int, int]] = field(default_factory=list)
    supported_fps: List[float] = field(default_factory=list)


@dataclass
class FilterSettings:
    """Filter configuration"""
    filter_type: FilterType = FilterType.NONE
    intensity: float = 1.0  # 0.0 - 1.0
    kernel_size: int = 5
    threshold_value: int = 128
    brightness_value: float = 0.0  # -100 to 100
    contrast_value: float = 1.0  # 0.5 - 3.0
    saturation_value: float = 1.0  # 0.0 - 2.0


@dataclass
class CaptureSettings:
    """Capture and recording settings"""
    resolution: Tuple[int, int] = (1280, 720)
    fps: float = 30.0
    format: str = "mp4"  # 'mp4', 'avi', 'mov'
    quality: int = 85  # 1-100
    buffer_size: int = 100  # Frames to buffer for burst mode


@dataclass
class GestureControl:
    """Gesture-based camera control mappings"""
    capture_photo: str = "pinch"
    start_video: str = "point"
    stop_video: str = "peace"
    switch_camera: str = "swipe_right"
    previous_camera: str = "swipe_left"
    toggle_filter: str = "wave"
    increase_intensity: str = "swipe_up"
    decrease_intensity: str = "swipe_down"
    zoom_in: str = "hand_expand"
    zoom_out: str = "hand_pinch"
    rotate_view: str = "hand_rotate_cw"


class FrameBuffer:
    """Thread-safe circular buffer for frame storage"""
    
    def __init__(self, max_frames: int = 100):
        self.max_frames = max_frames
        self.buffer = deque(maxlen=max_frames)
        self.lock = threading.Lock()
    
    def add_frame(self, frame: np.ndarray) -> None:
        """Add frame to buffer"""
        with self.lock:
            self.buffer.append(frame.copy())
    
    def get_frames(self) -> List[np.ndarray]:
        """Get all frames from buffer"""
        with self.lock:
            return list(self.buffer)
    
    def clear(self) -> None:
        """Clear buffer"""
        with self.lock:
            self.buffer.clear()
    
    def get_size(self) -> int:
        """Get current buffer size"""
        with self.lock:
            return len(self.buffer)


class FilterEngine:
    """Advanced image filtering engine"""
    
    @staticmethod
    def apply_filter(frame: np.ndarray, settings: FilterSettings) -> np.ndarray:
        """Apply selected filter to frame"""
        filter_type = settings.filter_type
        
        if filter_type == FilterType.NONE:
            return frame
        elif filter_type == FilterType.GRAYSCALE:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif filter_type == FilterType.BLUR:
            return cv2.blur(frame, (settings.kernel_size, settings.kernel_size))
        elif filter_type == FilterType.GAUSSIAN_BLUR:
            return cv2.GaussianBlur(frame, (settings.kernel_size, settings.kernel_size), 0)
        elif filter_type == FilterType.BILATERAL_BLUR:
            return cv2.bilateralFilter(frame, 9, 75, 75)
        elif filter_type == FilterType.EDGE_DETECTION:
            return FilterEngine._edge_detection(frame, settings)
        elif filter_type == FilterType.CANNY_EDGE:
            return FilterEngine._canny_edge(frame, settings)
        elif filter_type == FilterType.CARTOON:
            return FilterEngine._cartoon_effect(frame, settings)
        elif filter_type == FilterType.SEPIA:
            return FilterEngine._sepia(frame, settings)
        elif filter_type == FilterType.NEGATIVE:
            return cv2.bitwise_not(frame)
        elif filter_type == FilterType.THRESHOLD:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, settings.threshold_value, 255, cv2.THRESH_BINARY)
            return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
        elif filter_type == FilterType.MORPHOLOGICAL:
            return FilterEngine._morphological(frame, settings)
        elif filter_type == FilterType.BRIGHTNESS:
            return FilterEngine._adjust_brightness(frame, settings)
        elif filter_type == FilterType.CONTRAST:
            return FilterEngine._adjust_contrast(frame, settings)
        elif filter_type == FilterType.SATURATION:
            return FilterEngine._adjust_saturation(frame, settings)
        else:
            return frame
    
    @staticmethod
    def _edge_detection(frame: np.ndarray, settings: FilterSettings) -> np.ndarray:
        """Sobel edge detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        edges = np.sqrt(sobelx**2 + sobely**2).astype(np.uint8)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    
    @staticmethod
    def _canny_edge(frame: np.ndarray, settings: FilterSettings) -> np.ndarray:
        """Canny edge detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        threshold1 = int(50 * settings.intensity)
        threshold2 = int(150 * settings.intensity)
        edges = cv2.Canny(gray, threshold1, threshold2)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    
    @staticmethod
    def _cartoon_effect(frame: np.ndarray, settings: FilterSettings) -> np.ndarray:
        """Cartoon effect using bilateral filter + edge detection"""
        # Simplify colors
        data = frame.reshape((-1, 3))
        data = np.float32(data)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, label, center = cv2.kmeans(data, 8, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        center = np.uint8(center)
        cartoon = center[label.flatten()]
        cartoon = cartoon.reshape(frame.shape)
        
        # Add edges
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        edges = cv2.bitwise_not(edges)
        
        return cv2.bitwise_and(cartoon, edges)
    
    @staticmethod
    def _sepia(frame: np.ndarray, settings: FilterSettings) -> np.ndarray:
        """Sepia tone effect"""
        sepia_kernel = np.array([[0.272, 0.534, 0.131],
                                [0.349, 0.686, 0.168],
                                [0.393, 0.769, 0.189]])
        return cv2.transform(frame, sepia_kernel)
    
    @staticmethod
    def _morphological(frame: np.ndarray, settings: FilterSettings) -> np.ndarray:
        """Morphological operations (opening and closing)"""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(frame, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        return closed
    
    @staticmethod
    def _adjust_brightness(frame: np.ndarray, settings: FilterSettings) -> np.ndarray:
        """Adjust brightness"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + settings.brightness_value * 2.55, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    @staticmethod
    def _adjust_contrast(frame: np.ndarray, settings: FilterSettings) -> np.ndarray:
        """Adjust contrast"""
        return cv2.convertScaleAbs(frame, alpha=settings.contrast_value, beta=0)
    
    @staticmethod
    def _adjust_saturation(frame: np.ndarray, settings: FilterSettings) -> np.ndarray:
        """Adjust saturation"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * settings.saturation_value, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


class CameraDevice:
    """Single camera device interface"""
    
    def __init__(self, camera_id: int, capture_settings: CaptureSettings):
        self.camera_id = camera_id
        self.capture = None
        self.settings = capture_settings
        self.is_open = False
        self.frame_count = 0
        self.last_frame_time = 0
        self.actual_fps = 0
        self.last_frame = None
        self.lock = threading.Lock()
    
    def open(self) -> bool:
        """Open camera device"""
        try:
            self.capture = cv2.VideoCapture(self.camera_id)
            
            # Set camera properties
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.resolution[0])
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.resolution[1])
            self.capture.set(cv2.CAP_PROP_FPS, self.settings.fps)
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
            
            # Verify camera is open
            ret, frame = self.capture.read()
            if ret:
                self.is_open = True
                self.last_frame = frame.copy()
                return True
            else:
                self.capture.release()
                return False
        except Exception as e:
            print(f"Error opening camera {self.camera_id}: {e}")
            return False
    
    def get_frame(self) -> Optional[np.ndarray]:
        """Get current frame from camera"""
        if not self.is_open or self.capture is None:
            return None
        
        try:
            ret, frame = self.capture.read()
            if ret:
                with self.lock:
                    self.last_frame = frame.copy()
                    self.frame_count += 1
                    
                    # Calculate FPS
                    current_time = time.time()
                    if self.last_frame_time > 0:
                        self.actual_fps = 1.0 / (current_time - self.last_frame_time)
                    self.last_frame_time = current_time
                
                return frame
        except Exception as e:
            print(f"Error reading frame from camera {self.camera_id}: {e}")
        
        return None
    
    def get_last_frame(self) -> Optional[np.ndarray]:
        """Get last captured frame without reading new one"""
        with self.lock:
            return self.last_frame.copy() if self.last_frame is not None else None
    
    def close(self) -> None:
        """Close camera device"""
        if self.capture is not None:
            self.capture.release()
        self.is_open = False
    
    def get_info(self) -> CameraInfo:
        """Get camera information"""
        if not self.is_open or self.capture is None:
            return CameraInfo(self.camera_id, f"Camera {self.camera_id}", (0, 0), 0, False)
        
        width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        
        return CameraInfo(
            self.camera_id,
            f"Camera {self.camera_id}",
            (width, height),
            fps,
            self.is_open
        )


class EnhancedCameraModule(BaseModule):
    """
    Enhanced Camera Module with multi-camera support, recording, and gesture control
    
    Features:
    - Multiple camera support with switching
    - Real-time filtering (15+ filter types)
    - Photo capture with timestamp
    - Video recording with codec selection
    - Burst mode for rapid captures
    - Gesture-based controls
    - Gallery/browser view
    - Recording statistics
    """
    
    def __init__(self, width: int = 1280, height: int = 720, output_dir: str = "album"):
        """Initialize enhanced camera module"""
        module_info = ModuleInfo(
            module_id='camera',
            name='Enhanced Camera Module',
            version='2.0',
            author='Gesture System',
            description='Multi-camera support with filters, recording, and gesture control',
            dependencies=['hand_tracker', 'gesture_engine'],
            config={}
        )
        super().__init__('camera', module_info)
        
        # Output settings
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Capture settings
        self.capture_settings = CaptureSettings(
            resolution=(width, height),
            fps=30.0,
            format='mp4'
        )
        
        # Filter settings
        self.filter_settings = FilterSettings()
        
        # Gesture controls
        self.gesture_controls = GestureControl()
        
        # Camera management
        self.cameras: Dict[int, CameraDevice] = {}
        self.current_camera_id = 0
        self.active_cameras_list = []
        
        # Capture state
        self.capture_mode = CaptureMode.PREVIEW
        self.is_recording = False
        self.video_writer = None
        self.recording_frames = 0
        self.recording_start_time = 0
        
        # Buffers
        self.frame_buffer = FrameBuffer(self.capture_settings.buffer_size)
        self.display_frame = None
        
        # Filter engine
        self.filter_engine = FilterEngine()
        
        # Statistics
        self.photo_count = 0
        self.video_count = 0
        self.burst_count = 0
        self.total_frames_processed = 0
        self.zoom_level = 1.0
        self.rotation_angle = 0
        
        # Gesture tracking
        self.last_gesture_time = 0
        self.gesture_cooldown = 0.5  # seconds
    
    def initialize(self) -> bool:
        """Initialize camera module"""
        try:
            # Detect available cameras
            self._detect_cameras()
            
            if not self.active_cameras_list:
                print("WARNING: No cameras detected!")
                return False
            
            # Open first available camera
            self.current_camera_id = self.active_cameras_list[0]
            success = self._open_camera(self.current_camera_id)
            
            if not success:
                print(f"Failed to open camera {self.current_camera_id}")
                return False
            
            return True
        except Exception as e:
            print(f"Error initializing camera module: {e}")
            return False
    
    def process(self, frame: np.ndarray = None) -> Optional[np.ndarray]:
        """Main processing loop for camera module"""
        try:
            # Get current frame from active camera
            current_frame = self._get_current_frame()
            if current_frame is None:
                return None
            
            # Apply transformations
            transformed_frame = self._apply_transformations(current_frame)
            
            # Apply filters
            filtered_frame = self.filter_engine.apply_filter(transformed_frame, self.filter_settings)
            
            # Handle video recording
            if self.is_recording and self.video_writer is not None:
                self._write_frame_to_video(filtered_frame)
            
            # Add to buffer for burst mode
            self.frame_buffer.add_frame(filtered_frame)
            
            # Draw UI overlay
            display_frame = self._draw_ui_overlay(filtered_frame.copy())
            
            self.display_frame = display_frame
            self.total_frames_processed += 1
            
            return display_frame
        except Exception as e:
            print(f"Error in camera process: {e}")
            return None
    
    def handle_gesture(self, gesture_type: str, hand_position: Tuple[float, float], 
                      hand_data: Optional[Dict] = None) -> None:
        """Handle gesture-based camera control"""
        # Implement cooldown to prevent spam
        current_time = time.time()
        if current_time - self.last_gesture_time < self.gesture_cooldown:
            return
        
        try:
            if gesture_type == self.gesture_controls.capture_photo:
                self.capture_photo()
            elif gesture_type == self.gesture_controls.start_video:
                self.start_recording()
            elif gesture_type == self.gesture_controls.stop_video:
                self.stop_recording()
            elif gesture_type == self.gesture_controls.switch_camera:
                self.switch_camera_next()
            elif gesture_type == self.gesture_controls.previous_camera:
                self.switch_camera_previous()
            elif gesture_type == self.gesture_controls.toggle_filter:
                self.toggle_filter()
            elif gesture_type == self.gesture_controls.increase_intensity:
                self.filter_settings.intensity = min(2.0, self.filter_settings.intensity + 0.1)
            elif gesture_type == self.gesture_controls.decrease_intensity:
                self.filter_settings.intensity = max(0.0, self.filter_settings.intensity - 0.1)
            elif gesture_type == self.gesture_controls.zoom_in:
                self.zoom_in()
            elif gesture_type == self.gesture_controls.zoom_out:
                self.zoom_out()
            elif gesture_type == self.gesture_controls.rotate_view:
                self.rotate_view(10)
            
            self.last_gesture_time = current_time
        except Exception as e:
            print(f"Error handling gesture {gesture_type}: {e}")
    
    def capture_photo(self) -> bool:
        """Capture a single photo"""
        try:
            frame = self.display_frame
            if frame is None:
                return False
            
            # Create timestamped filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = self.output_dir / f"photo_{timestamp}.jpg"
            
            # Save photo
            success = cv2.imwrite(str(filename), frame)
            if success:
                self.photo_count += 1
                self.emit_event('photo_captured', {
                    'filename': str(filename),
                    'timestamp': timestamp,
                    'filter': self.filter_settings.filter_type.value
                })
                return True
            return False
        except Exception as e:
            print(f"Error capturing photo: {e}")
            return False
    
    def capture_burst(self, count: int = 10) -> int:
        """Capture multiple photos in burst mode"""
        try:
            burst_frames = self.frame_buffer.get_frames()[-count:]
            captured = 0
            
            for idx, frame in enumerate(burst_frames):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = self.output_dir / f"burst_{timestamp}_{idx:02d}.jpg"
                
                if cv2.imwrite(str(filename), frame):
                    captured += 1
            
            self.burst_count += 1
            self.emit_event('burst_captured', {
                'count': captured,
                'timestamp': datetime.now().isoformat()
            })
            return captured
        except Exception as e:
            print(f"Error in burst capture: {e}")
            return 0
    
    def start_recording(self) -> bool:
        """Start video recording"""
        try:
            if self.is_recording:
                return False
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = self.output_dir / f"video_{timestamp}.{self.capture_settings.format}"
            
            # Get current frame dimensions
            frame = self._get_current_frame()
            if frame is None:
                return False
            
            height, width = frame.shape[:2]
            
            # Set up video codec
            if self.capture_settings.format == 'mp4':
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            elif self.capture_settings.format == 'avi':
                fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            else:
                fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            
            self.video_writer = cv2.VideoWriter(
                str(filename),
                fourcc,
                self.capture_settings.fps,
                (width, height)
            )
            
            if self.video_writer.isOpened():
                self.is_recording = True
                self.recording_frames = 0
                self.recording_start_time = time.time()
                self.video_count += 1
                
                self.emit_event('recording_started', {
                    'filename': str(filename),
                    'timestamp': timestamp,
                    'resolution': (width, height)
                })
                return True
            else:
                self.video_writer = None
                return False
        except Exception as e:
            print(f"Error starting recording: {e}")
            self.video_writer = None
            return False
    
    def stop_recording(self) -> bool:
        """Stop video recording"""
        try:
            if not self.is_recording or self.video_writer is None:
                return False
            
            self.video_writer.release()
            self.is_recording = False
            
            duration = time.time() - self.recording_start_time
            
            self.emit_event('recording_stopped', {
                'frames': self.recording_frames,
                'duration': duration,
                'timestamp': datetime.now().isoformat()
            })
            return True
        except Exception as e:
            print(f"Error stopping recording: {e}")
            return False
    
    def switch_camera(self, camera_id: int) -> bool:
        """Switch to specified camera"""
        try:
            if camera_id not in self.active_cameras_list:
                return False
            
            if camera_id == self.current_camera_id:
                return True  # Already on this camera
            
            # Close current camera
            if self.current_camera_id in self.cameras:
                self.cameras[self.current_camera_id].close()
            
            # Open new camera
            self.current_camera_id = camera_id
            success = self._open_camera(camera_id)
            
            if success:
                self.emit_event('camera_switched', {
                    'camera_id': camera_id,
                    'timestamp': datetime.now().isoformat()
                })
            
            return success
        except Exception as e:
            print(f"Error switching camera: {e}")
            return False
    
    def switch_camera_next(self) -> bool:
        """Switch to next available camera"""
        current_idx = self.active_cameras_list.index(self.current_camera_id)
        next_idx = (current_idx + 1) % len(self.active_cameras_list)
        return self.switch_camera(self.active_cameras_list[next_idx])
    
    def switch_camera_previous(self) -> bool:
        """Switch to previous available camera"""
        current_idx = self.active_cameras_list.index(self.current_camera_id)
        prev_idx = (current_idx - 1) % len(self.active_cameras_list)
        return self.switch_camera(self.active_cameras_list[prev_idx])
    
    def set_filter(self, filter_type: FilterType) -> None:
        """Set active filter"""
        self.filter_settings.filter_type = filter_type
        self.emit_event('filter_changed', {
            'filter': filter_type.value,
            'timestamp': datetime.now().isoformat()
        })
    
    def toggle_filter(self) -> None:
        """Cycle through filters"""
        filters = list(FilterType)
        current_idx = filters.index(self.filter_settings.filter_type)
        next_idx = (current_idx + 1) % len(filters)
        self.set_filter(filters[next_idx])
    
    def set_intensity(self, intensity: float) -> None:
        """Set filter intensity (0.0 - 2.0)"""
        self.filter_settings.intensity = max(0.0, min(2.0, intensity))
    
    def zoom_in(self, factor: float = 1.1) -> None:
        """Zoom in"""
        self.zoom_level *= factor
        self.emit_event('zoom_changed', {
            'level': self.zoom_level,
            'timestamp': datetime.now().isoformat()
        })
    
    def zoom_out(self, factor: float = 0.9) -> None:
        """Zoom out"""
        self.zoom_level *= factor
        self.emit_event('zoom_changed', {
            'level': self.zoom_level,
            'timestamp': datetime.now().isoformat()
        })
    
    def rotate_view(self, angle: float) -> None:
        """Rotate view by angle"""
        self.rotation_angle = (self.rotation_angle + angle) % 360
        self.emit_event('rotation_changed', {
            'angle': self.rotation_angle,
            'timestamp': datetime.now().isoformat()
        })
    
    def get_camera_list(self) -> List[CameraInfo]:
        """Get list of available cameras with info"""
        camera_infos = []
        for camera_id in self.active_cameras_list:
            if camera_id in self.cameras:
                camera_infos.append(self.cameras[camera_id].get_info())
        return camera_infos
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get module statistics"""
        stats = {
            'total_photos': self.photo_count,
            'total_videos': self.video_count,
            'total_bursts': self.burst_count,
            'frames_processed': self.total_frames_processed,
            'current_filter': self.filter_settings.filter_type.value,
            'filter_intensity': self.filter_settings.intensity,
            'zoom_level': self.zoom_level,
            'rotation_angle': self.rotation_angle,
            'is_recording': self.is_recording,
            'recording_frames': self.recording_frames,
            'active_cameras': len(self.active_cameras_list),
            'current_camera': self.current_camera_id
        }
        
        if self.current_camera_id in self.cameras:
            camera = self.cameras[self.current_camera_id]
            stats['current_fps'] = camera.actual_fps
        
        return stats
    
    def cleanup(self) -> None:
        """Clean up resources"""
        try:
            # Stop recording if active
            if self.is_recording:
                self.stop_recording()
            
            # Close all cameras
            for camera_id, camera in self.cameras.items():
                if camera.is_open:
                    camera.close()
            
            self.cameras.clear()
        except Exception as e:
            print(f"Error during cleanup: {e}")
    
    # Private methods
    
    def _detect_cameras(self) -> None:
        """Detect available cameras"""
        self.active_cameras_list = []
        
        # Check first 10 camera indices
        for i in range(10):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                self.active_cameras_list.append(i)
                cap.release()
            else:
                cap.release()
    
    def _open_camera(self, camera_id: int) -> bool:
        """Open and initialize camera device"""
        try:
            camera = CameraDevice(camera_id, self.capture_settings)
            if camera.open():
                self.cameras[camera_id] = camera
                return True
            return False
        except Exception as e:
            print(f"Error opening camera {camera_id}: {e}")
            return False
    
    def _get_current_frame(self) -> Optional[np.ndarray]:
        """Get frame from current camera"""
        if self.current_camera_id not in self.cameras:
            return None
        
        camera = self.cameras[self.current_camera_id]
        return camera.get_frame()
    
    def _apply_transformations(self, frame: np.ndarray) -> np.ndarray:
        """Apply zoom and rotation transformations"""
        transformed = frame
        
        # Apply rotation
        if self.rotation_angle != 0:
            h, w = frame.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, self.rotation_angle, 1.0)
            transformed = cv2.warpAffine(transformed, M, (w, h))
        
        # Apply zoom
        if self.zoom_level != 1.0:
            h, w = transformed.shape[:2]
            center_x, center_y = w // 2, h // 2
            
            # Zoom in
            if self.zoom_level > 1.0:
                new_w = int(w / self.zoom_level)
                new_h = int(h / self.zoom_level)
                x1 = center_x - new_w // 2
                y1 = center_y - new_h // 2
                x2 = x1 + new_w
                y2 = y1 + new_h
                
                crop = transformed[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                if crop.shape[0] > 0 and crop.shape[1] > 0:
                    transformed = cv2.resize(crop, (w, h))
        
        return transformed
    
    def _write_frame_to_video(self, frame: np.ndarray) -> None:
        """Write frame to video file"""
        try:
            if self.video_writer is not None:
                self.video_writer.write(frame)
                self.recording_frames += 1
        except Exception as e:
            print(f"Error writing frame to video: {e}")
    
    def _draw_ui_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw UI overlay on frame"""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        
        # Recording indicator
        if self.is_recording:
            cv2.circle(overlay, (30, 30), 15, (0, 0, 255), -1)
            cv2.putText(overlay, "REC", (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Filter name
        filter_text = f"Filter: {self.filter_settings.filter_type.value}"
        cv2.putText(overlay, filter_text, (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Intensity bar
        intensity_width = int(200 * self.filter_settings.intensity / 2.0)
        cv2.rectangle(overlay, (10, h - 25), (10 + 200, h - 15), (100, 100, 100), 1)
        cv2.rectangle(overlay, (10, h - 25), (10 + intensity_width, h - 15), (0, 255, 0), -1)
        cv2.putText(overlay, f"Intensity: {self.filter_settings.intensity:.1f}", 
                   (220, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        # Zoom level
        zoom_text = f"Zoom: {self.zoom_level:.1f}x"
        cv2.putText(overlay, zoom_text, (w - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Rotation angle
        if self.rotation_angle != 0:
            rotation_text = f"Rotation: {self.rotation_angle:.0f}°"
            cv2.putText(overlay, rotation_text, (w - 200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Statistics (bottom right)
        stats_text = f"Photos: {self.photo_count} | Videos: {self.video_count} | Frames: {self.total_frames_processed}"
        cv2.putText(overlay, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        # Current camera
        camera_text = f"Camera: {self.current_camera_id}/{len(self.active_cameras_list)-1}"
        cv2.putText(overlay, camera_text, (w - 250, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        return overlay
