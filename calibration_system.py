"""
Calibration System for Coordinate Transformation and Perspective Correction
Phase 1.3 Implementation
"""

import cv2
import numpy as np
import json
import os
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass, asdict


@dataclass
class CalibrationProfile:
    """Calibration profile for a specific setup"""
    name: str
    camera_resolution: Tuple[int, int]
    screen_resolution: Tuple[int, int]
    working_area: List[Tuple[float, float]]  # 4 corners in normalized coords
    transformation_matrix: Optional[np.ndarray] = None
    scale_factor: Tuple[float, float] = (1.0, 1.0)
    offset: Tuple[float, float] = (0.0, 0.0)
    aspect_ratio_correction: bool = True
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        data = asdict(self)
        if self.transformation_matrix is not None:
            data['transformation_matrix'] = self.transformation_matrix.tolist()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'CalibrationProfile':
        """Create from dictionary"""
        if 'transformation_matrix' in data and data['transformation_matrix'] is not None:
            data['transformation_matrix'] = np.array(data['transformation_matrix'])
        return cls(**data)


class CalibrationSystem:
    """
    Advanced Calibration System with:
    - Multi-resolution adaptive coordinate system
    - Automatic camera calibration
    - Coordinate transformation matrix
    - Perspective correction
    - Custom screen resolution and aspect ratio support
    """
    
    def __init__(
        self,
        camera_resolution: Tuple[int, int] = (1280, 720),
        screen_resolution: Optional[Tuple[int, int]] = None,
        config_path: str = "resources/config/calibration_profiles.json"
    ):
        """
        Initialize Calibration System
        
        Args:
            camera_resolution: Camera resolution (width, height)
            screen_resolution: Screen resolution (width, height), auto-detect if None
            config_path: Path to save/load calibration profiles
        """
        self.camera_resolution = camera_resolution
        self.screen_resolution = screen_resolution or self._detect_screen_resolution()
        self.config_path = config_path
        
        # Current calibration profile
        self.current_profile: Optional[CalibrationProfile] = None
        
        # Calibration state
        self.is_calibrated = False
        self.calibration_points: List[Tuple[float, float]] = []
        
        # Default working area (full frame)
        self.working_area = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        
        # Transformation matrix for perspective correction
        self.transformation_matrix: Optional[np.ndarray] = None
        
        # Coordinate scaling
        self.scale_factor = self._calculate_scale_factor()
        self.offset = (0.0, 0.0)
        
        # Aspect ratio correction
        self.aspect_ratio_correction = True
        
        # Load saved profiles
        self.profiles: Dict[str, CalibrationProfile] = {}
        self._load_profiles()
    
    def _detect_screen_resolution(self) -> Tuple[int, int]:
        """Detect screen resolution"""
        try:
            import tkinter as tk
            root = tk.Tk()
            root.withdraw()
            width = root.winfo_screenwidth()
            height = root.winfo_screenheight()
            root.destroy()
            return (width, height)
        except:
            # Default fallback
            return (1920, 1080)
    
    def _calculate_scale_factor(self) -> Tuple[float, float]:
        """Calculate scale factor from camera to screen resolution"""
        cam_w, cam_h = self.camera_resolution
        screen_w, screen_h = self.screen_resolution
        
        scale_x = screen_w / cam_w
        scale_y = screen_h / cam_h
        
        return (scale_x, scale_y)
    
    def start_calibration(self, mode: str = "four_point") -> None:
        """
        Start calibration process
        
        Args:
            mode: Calibration mode ('four_point', 'auto', 'manual')
        """
        self.calibration_points = []
        self.is_calibrated = False
        print(f"Starting {mode} calibration...")
        
        if mode == "auto":
            self._auto_calibrate()
        elif mode == "four_point":
            print("Please define 4 corner points of your working area")
            print("Points should be in order: top-left, top-right, bottom-right, bottom-left")
    
    def add_calibration_point(self, x: float, y: float) -> bool:
        """
        Add a calibration point (normalized coordinates)
        
        Args:
            x, y: Normalized coordinates (0-1)
            
        Returns:
            True if calibration is complete
        """
        self.calibration_points.append((x, y))
        print(f"Added calibration point {len(self.calibration_points)}: ({x:.3f}, {y:.3f})")
        
        if len(self.calibration_points) >= 4:
            return self._complete_calibration()
        
        return False
    
    def _complete_calibration(self) -> bool:
        """Complete calibration with collected points"""
        if len(self.calibration_points) < 4:
            print("Not enough calibration points")
            return False
        
        # Use first 4 points as working area corners
        self.working_area = self.calibration_points[:4]
        
        # Calculate perspective transformation matrix
        self.transformation_matrix = self._calculate_transformation_matrix()
        
        self.is_calibrated = True
        print("Calibration complete!")
        
        # Create and save profile
        self._save_current_as_profile("auto_calibrated")
        
        return True
    
    def _auto_calibrate(self) -> bool:
        """Automatic calibration using full frame"""
        # Use full frame as working area
        self.working_area = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        
        # No perspective correction needed for auto mode
        self.transformation_matrix = None
        
        self.is_calibrated = True
        print("Auto calibration complete (using full frame)")
        
        return True
    
    def _calculate_transformation_matrix(self) -> np.ndarray:
        """Calculate perspective transformation matrix from working area"""
        if len(self.working_area) < 4:
            return np.eye(3)  # Identity matrix
        
        # Source points (working area corners in normalized coordinates)
        src_points = np.float32(self.working_area)
        
        # Destination points (full frame corners)
        dst_points = np.float32([
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0]
        ])
        
        # Calculate perspective transformation matrix
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        
        return matrix
    
    def transform_point(self, x: float, y: float) -> Tuple[float, float]:
        """
        Transform a point from camera coordinates to screen coordinates
        
        Args:
            x, y: Normalized coordinates from camera (0-1)
            
        Returns:
            Transformed (x, y) in screen coordinates
        """
        # Apply perspective transformation if available
        if self.transformation_matrix is not None:
            point = np.array([[[x, y]]], dtype=np.float32)
            transformed = cv2.perspectiveTransform(point, self.transformation_matrix)
            x, y = transformed[0][0]
        
        # Apply aspect ratio correction
        if self.aspect_ratio_correction:
            cam_aspect = self.camera_resolution[0] / self.camera_resolution[1]
            screen_aspect = self.screen_resolution[0] / self.screen_resolution[1]
            
            if cam_aspect != screen_aspect:
                # Correct for aspect ratio difference
                if cam_aspect > screen_aspect:
                    # Camera is wider, adjust x
                    x = x * (screen_aspect / cam_aspect)
                else:
                    # Camera is taller, adjust y
                    y = y * (cam_aspect / screen_aspect)
        
        # Apply offset
        x = x + self.offset[0]
        y = y + self.offset[1]
        
        # Clamp to valid range
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        
        return (x, y)
    
    def transform_to_pixels(self, x: float, y: float) -> Tuple[int, int]:
        """
        Transform normalized coordinates to pixel coordinates
        
        Args:
            x, y: Normalized coordinates (0-1)
            
        Returns:
            Pixel coordinates (px_x, px_y)
        """
        # Transform point
        tx, ty = self.transform_point(x, y)
        
        # Scale to screen resolution
        px_x = int(tx * self.screen_resolution[0])
        px_y = int(ty * self.screen_resolution[1])
        
        # Clamp to screen bounds
        px_x = max(0, min(self.screen_resolution[0] - 1, px_x))
        px_y = max(0, min(self.screen_resolution[1] - 1, px_y))
        
        return (px_x, px_y)
    
    def transform_from_pixels(self, px_x: int, px_y: int) -> Tuple[float, float]:
        """
        Transform pixel coordinates to normalized coordinates
        
        Args:
            px_x, px_y: Pixel coordinates
            
        Returns:
            Normalized coordinates (x, y) in range 0-1
        """
        # Normalize to 0-1
        x = px_x / self.screen_resolution[0]
        y = px_y / self.screen_resolution[1]
        
        return (x, y)
    
    def is_point_in_working_area(self, x: float, y: float) -> bool:
        """Check if point is within calibrated working area"""
        if not self.is_calibrated or len(self.working_area) < 4:
            return True  # If not calibrated, all points are valid
        
        # Use ray casting algorithm for point-in-polygon test
        point = (x, y)
        polygon = self.working_area
        
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def set_working_area(self, corners: List[Tuple[float, float]]) -> None:
        """
        Manually set working area
        
        Args:
            corners: List of 4 corner points (normalized coordinates)
        """
        if len(corners) != 4:
            raise ValueError("Working area must have exactly 4 corners")
        
        self.working_area = corners
        self.transformation_matrix = self._calculate_transformation_matrix()
        self.is_calibrated = True
    
    def set_offset(self, offset_x: float, offset_y: float) -> None:
        """Set coordinate offset"""
        self.offset = (offset_x, offset_y)
    
    def set_aspect_ratio_correction(self, enabled: bool) -> None:
        """Enable/disable aspect ratio correction"""
        self.aspect_ratio_correction = enabled
    
    def save_profile(self, name: str) -> None:
        """Save current calibration as a named profile"""
        self._save_current_as_profile(name)
    
    def _save_current_as_profile(self, name: str) -> None:
        """Save current calibration settings as a profile"""
        profile = CalibrationProfile(
            name=name,
            camera_resolution=self.camera_resolution,
            screen_resolution=self.screen_resolution,
            working_area=self.working_area,
            transformation_matrix=self.transformation_matrix,
            scale_factor=self.scale_factor,
            offset=self.offset,
            aspect_ratio_correction=self.aspect_ratio_correction
        )
        
        self.profiles[name] = profile
        self.current_profile = profile
        self._save_profiles()
    
    def load_profile(self, name: str) -> bool:
        """Load a saved calibration profile"""
        if name not in self.profiles:
            print(f"Profile '{name}' not found")
            return False
        
        profile = self.profiles[name]
        
        self.camera_resolution = profile.camera_resolution
        self.screen_resolution = profile.screen_resolution
        self.working_area = profile.working_area
        self.transformation_matrix = profile.transformation_matrix
        self.scale_factor = profile.scale_factor
        self.offset = profile.offset
        self.aspect_ratio_correction = profile.aspect_ratio_correction
        self.is_calibrated = True
        self.current_profile = profile
        
        print(f"Loaded calibration profile: {name}")
        return True
    
    def _save_profiles(self) -> None:
        """Save all profiles to file"""
        try:
            os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
            
            profiles_data = {name: profile.to_dict() for name, profile in self.profiles.items()}
            
            with open(self.config_path, 'w') as f:
                json.dump(profiles_data, f, indent=2)
            
            print(f"Saved calibration profiles to {self.config_path}")
        except Exception as e:
            print(f"Error saving profiles: {e}")
    
    def _load_profiles(self) -> None:
        """Load profiles from file"""
        try:
            if not os.path.exists(self.config_path):
                return
            
            with open(self.config_path, 'r') as f:
                profiles_data = json.load(f)
            
            self.profiles = {
                name: CalibrationProfile.from_dict(data)
                for name, data in profiles_data.items()
            }
            
            print(f"Loaded {len(self.profiles)} calibration profile(s)")
        except Exception as e:
            print(f"Error loading profiles: {e}")
    
    def list_profiles(self) -> List[str]:
        """List all saved profile names"""
        return list(self.profiles.keys())
    
    def delete_profile(self, name: str) -> bool:
        """Delete a saved profile"""
        if name in self.profiles:
            del self.profiles[name]
            self._save_profiles()
            return True
        return False
    
    def get_calibration_info(self) -> Dict:
        """Get current calibration information"""
        return {
            'is_calibrated': self.is_calibrated,
            'camera_resolution': self.camera_resolution,
            'screen_resolution': self.screen_resolution,
            'working_area': self.working_area,
            'scale_factor': self.scale_factor,
            'offset': self.offset,
            'aspect_ratio_correction': self.aspect_ratio_correction,
            'current_profile': self.current_profile.name if self.current_profile else None,
            'available_profiles': self.list_profiles()
        }
    
    def visualize_calibration(self, img: np.ndarray) -> np.ndarray:
        """
        Draw calibration visualization on image
        
        Args:
            img: Input image
            
        Returns:
            Image with calibration overlay
        """
        h, w = img.shape[:2]
        
        # Draw working area boundary
        if len(self.working_area) >= 4:
            points = np.array([
                [int(p[0] * w), int(p[1] * h)]
                for p in self.working_area
            ], dtype=np.int32)
            
            cv2.polylines(img, [points], True, (0, 255, 0), 2)
            
            # Draw corner markers
            for i, point in enumerate(points):
                cv2.circle(img, tuple(point), 10, (0, 255, 0), -1)
                cv2.putText(img, str(i+1), (point[0] + 15, point[1]),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw calibration info
        info_text = f"Calibrated: {self.is_calibrated}"
        cv2.putText(img, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if self.current_profile:
            profile_text = f"Profile: {self.current_profile.name}"
            cv2.putText(img, profile_text, (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return img
    
    def reset_calibration(self) -> None:
        """Reset calibration to default state"""
        self.is_calibrated = False
        self.calibration_points = []
        self.working_area = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        self.transformation_matrix = None
        self.offset = (0.0, 0.0)
        self.current_profile = None
        print("Calibration reset to default")
