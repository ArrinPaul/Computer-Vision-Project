"""
Enhanced Canvas Module for Drawing and Sketch Recognition
Phase 2.2 Implementation
Integrates with Module Manager as a BaseModule
Features:
- Multiple drawing modes (pen, line, circle, rectangle, polygon, text, eraser)
- Color picker with gesture control
- Brush customization (size, opacity, texture)
- Undo/Redo functionality
- Layer support
- Drawing filters and effects
"""

import cv2
import numpy as np
import time
from typing import Tuple, Optional, List, Dict, Any
from enum import Enum
from collections import deque
from core.module_manager import BaseModule, ModuleInfo, ModuleState


class DrawingMode(Enum):
    """Available drawing modes"""
    PEN = "pen"
    LINE = "line"
    CIRCLE = "circle"
    RECTANGLE = "rectangle"
    POLYGON = "polygon"
    TEXT = "text"
    FILL = "fill"
    ERASER = "eraser"
    SELECTION = "selection"


class DrawingTool:
    """Tool for drawing operations"""
    
    def __init__(
        self,
        mode: DrawingMode,
        color: Tuple[int, int, int],
        size: int = 3,
        opacity: float = 1.0
    ):
        self.mode = mode
        self.color = color
        self.size = size
        self.opacity = opacity  # 0.0 to 1.0
        self.texture = "solid"  # solid, dotted, dashed


class Canvas:
    """Drawing canvas with layer support"""
    
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self.layers: Dict[int, np.ndarray] = {}
        self.active_layer = 0
        self.layer_count = 0
        self.layer_visibility: Dict[int, bool] = {}
        
        # Add default layer
        self._add_layer()
        
        # History for undo/redo
        self.history: deque = deque(maxlen=50)  # Store last 50 actions
        self.redo_history: deque = deque(maxlen=50)
        
        # Current drawing state
        self.is_drawing = False
        self.start_point: Optional[Tuple[int, int]] = None
    
    def _add_layer(self) -> int:
        """Add a new layer"""
        layer_id = self.layer_count
        self.layers[layer_id] = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.layer_visibility[layer_id] = True
        self.active_layer = layer_id
        self.layer_count += 1
        return layer_id
    
    def save_state(self) -> None:
        """Save current canvas state for undo"""
        state = {
            'layers': {
                lid: layer.copy()
                for lid, layer in self.layers.items()
            },
            'active_layer': self.active_layer,
            'timestamp': time.time()
        }
        self.history.append(state)
        self.redo_history.clear()
    
    def undo(self) -> bool:
        """Undo last action"""
        if not self.history:
            return False
        
        # Save current state to redo
        state = {
            'layers': {
                lid: layer.copy()
                for lid, layer in self.layers.items()
            },
            'active_layer': self.active_layer,
            'timestamp': time.time()
        }
        self.redo_history.append(state)
        
        # Restore previous state
        prev_state = self.history.pop()
        self.layers = {
            lid: layer.copy()
            for lid, layer in prev_state['layers'].items()
        }
        self.active_layer = prev_state['active_layer']
        return True
    
    def redo(self) -> bool:
        """Redo last undone action"""
        if not self.redo_history:
            return False
        
        # Save current to history
        state = {
            'layers': {
                lid: layer.copy()
                for lid, layer in self.layers.items()
            },
            'active_layer': self.active_layer,
            'timestamp': time.time()
        }
        self.history.append(state)
        
        # Restore next state
        next_state = self.redo_history.pop()
        self.layers = {
            lid: layer.copy()
            for lid, layer in next_state['layers'].items()
        }
        self.active_layer = next_state['active_layer']
        return True
    
    def clear(self) -> None:
        """Clear all layers"""
        self.save_state()
        for layer_id in self.layers:
            self.layers[layer_id].fill(0)
    
    def merge_layers(self) -> np.ndarray:
        """Merge all visible layers into one uint8 image (saturating add)."""
        visible = [
            self.layers[lid]
            for lid in sorted(self.layers.keys())
            if self.layer_visibility.get(lid, True)
        ]
        if not visible:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        result = visible[0].copy()
        for layer in visible[1:]:
            cv2.add(result, layer, dst=result)
        return result

    def get_active_layer(self) -> np.ndarray:
        """Get currently active layer"""
        return self.layers.get(self.active_layer)
    
    def draw_on_active(
        self,
        func,
        *args,
        **kwargs
    ) -> None:
        """Draw on active layer"""
        layer = self.get_active_layer()
        if layer is not None:
            func(layer, *args, **kwargs)


class ColorPicker:
    """Color picker for gesture-based color selection"""
    
    # Color palette (BGR)
    PALETTE = {
        'red': (0, 0, 255),
        'green': (0, 255, 0),
        'blue': (255, 0, 0),
        'yellow': (0, 255, 255),
        'cyan': (255, 255, 0),
        'magenta': (255, 0, 255),
        'white': (255, 255, 255),
        'black': (0, 0, 0),
        'gray': (128, 128, 128),
        'orange': (0, 165, 255),
    }
    
    def __init__(self):
        self.current_color = self.PALETTE['red']
        self.color_names = list(self.PALETTE.keys())
        self.current_index = 0
    
    def get_color(self) -> Tuple[int, int, int]:
        """Get current color"""
        return self.current_color
    
    def next_color(self) -> Tuple[int, int, int]:
        """Select next color in palette"""
        self.current_index = (self.current_index + 1) % len(self.color_names)
        color_name = self.color_names[self.current_index]
        self.current_color = self.PALETTE[color_name]
        return self.current_color
    
    def previous_color(self) -> Tuple[int, int, int]:
        """Select previous color in palette"""
        self.current_index = (self.current_index - 1) % len(self.color_names)
        color_name = self.color_names[self.current_index]
        self.current_color = self.PALETTE[color_name]
        return self.current_color
    
    def set_color(self, color_name: str) -> bool:
        """Set color by name"""
        if color_name in self.PALETTE:
            self.current_color = self.PALETTE[color_name]
            self.current_index = self.color_names.index(color_name)
            return True
        return False
    
    def set_color_rgb(self, b: int, g: int, r: int) -> None:
        """Set color directly (BGR)"""
        self.current_color = (b, g, r)
    
    def draw_palette(self, img: np.ndarray, x: int = 10, y: int = 10) -> None:
        """Draw color palette on image"""
        box_size = 30
        spacing = 5
        
        for i, color_name in enumerate(self.color_names[:5]):  # Show first 5
            color = self.PALETTE[color_name]
            px = x + i * (box_size + spacing)
            py = y
            
            # Draw color box
            cv2.rectangle(img, (px, py), (px + box_size, py + box_size), color, -1)
            
            # Highlight if selected
            if color_name == self.color_names[self.current_index]:
                cv2.rectangle(img, (px - 2, py - 2), (px + box_size + 2, py + box_size + 2),
                            (255, 255, 255), 2)


class EnhancedCanvasModule(BaseModule):
    """
    Enhanced Canvas Module integrating with Module Manager
    Provides drawing, sketching, and annotation capabilities
    """
    
    def __init__(self, width: int = 1280, height: int = 720):
        # Initialize BaseModule
        module_info = ModuleInfo(
            module_id='canvas',
            name='Enhanced Canvas Module',
            version='2.0',
            author='Gesture System',
            description='Drawing and annotation module with layer support',
            dependencies=['hand_tracker', 'gesture_engine']
        )
        super().__init__('canvas', module_info)
        
        # Canvas setup
        self.width = width
        self.height = height
        self.canvas = Canvas(width, height)
        self.color_picker = ColorPicker()
        
        # Drawing state
        self.current_tool = DrawingTool(
            mode=DrawingMode.PEN,
            color=self.color_picker.get_color(),
            size=3,
            opacity=1.0
        )
        
        self.is_drawing = False
        self.last_point: Optional[Tuple[int, int]] = None
        
        # Gesture-based interaction
        self.drawing_points: deque = deque(maxlen=100)
        self.pinch_active = False
        self.pinch_start_time: Optional[float] = None
        self.drag_start_point: Optional[Tuple[int, int]] = None
        
        # UI elements
        self.show_grid = False
        self.show_layers = True
        self.show_palette = True
        
        # Performance tracking
        self.render_time = 0.0
        self.view_scale = 1.0
    
    def initialize(self) -> bool:
        """Initialize canvas module resources"""
        try:
            self.canvas.clear()
            return True
        except Exception as e:
            self.error_message = f"Initialization error: {str(e)}"
            return False
    
    def process(self, frame: Any = None) -> np.ndarray:
        """
        Process and render canvas
        
        Args:
            frame: Input frame (unused for canvas, kept for compatibility)
            
        Returns:
            Rendered canvas image
        """
        start_time = time.time()
        
        # Get merged canvas
        canvas_display = self.canvas.merge_layers().copy()
        
        # Draw UI elements
        self._draw_ui_overlay(canvas_display)
        
        # Track render time
        self.render_time = time.time() - start_time
        self.frame_count += 1
        
        return canvas_display
    
    def handle_gesture(
        self,
        gesture_type: str,
        hand_position: Tuple[float, float],
        hand_data: Dict[str, Any] = None
    ) -> None:
        """
        Handle gesture input
        
        Args:
            gesture_type: Type of gesture
            hand_position: Normalized hand position (0-1)
            hand_data: Additional hand data
        """
        # Convert normalized to pixel coordinates
        px = int(hand_position[0] * self.width)
        py = int(hand_position[1] * self.height)
        point = (px, py)
        
        if gesture_type == 'pinch':
            self._handle_pinch(point)
        elif gesture_type == 'drag':
            self._handle_drag(point)
        elif gesture_type == 'swipe_left':
            self.cycle_color(-1)
        elif gesture_type == 'swipe_right':
            self.cycle_color(1)
    
    def _handle_pinch(self, point: Tuple[int, int]) -> None:
        """Handle pinch gesture for drawing"""
        if not self.is_drawing:
            self.canvas.save_state()
            self.is_drawing = True
            self.last_point = point
            self.drawing_points.clear()
            self.drawing_points.append(point)
            self.pinch_start_time = time.time()
        else:
            # Draw line from last point
            if self.last_point:
                self._draw_line(self.last_point, point)
            
            self.last_point = point
            self.drawing_points.append(point)
    
    def begin_erase(self) -> None:
        """Start an erase gesture: one undo step covers the whole sweep."""
        self.canvas.save_state()

    def erase(self, point: Tuple[int, int], radius: int) -> None:
        """Rub out a round patch of the active layer."""
        layer = self.canvas.get_active_layer()
        if layer is not None:
            cv2.circle(layer, point, radius, (0, 0, 0), -1)

    def end_stroke(self) -> None:
        """Finish the current stroke (call when the pinch is released) so the
        next pinch starts a new line instead of joining the last one."""
        self.is_drawing = False
        self.last_point = None
        self.drawing_points.clear()

    def set_color(self, color_name: str) -> bool:
        """Select a palette colour for both the picker and the pen."""
        if self.color_picker.set_color(color_name):
            self.current_tool.color = self.color_picker.get_color()
            return True
        return False

    def cycle_color(self, step: int = 1) -> None:
        """Next/previous palette colour. Black is skipped: strokes are drawn on
        a black layer, so black ink would be invisible."""
        for _ in range(len(self.color_picker.color_names)):
            if step >= 0:
                self.color_picker.next_color()
            else:
                self.color_picker.previous_color()
            if self.color_picker.get_color() != (0, 0, 0):
                break
        self.current_tool.color = self.color_picker.get_color()

    def _handle_drag(self, point: Tuple[int, int]) -> None:
        """Handle drag gesture"""
        if not self.is_drawing:
            self.is_drawing = False
            self.last_point = None
            self.drawing_points.clear()
    
    def _draw_line(
        self,
        pt1: Tuple[int, int],
        pt2: Tuple[int, int]
    ) -> None:
        """Draw line on canvas"""
        layer = self.canvas.get_active_layer()
        if layer is not None:
            color = self.current_tool.color
            scale = getattr(self, "view_scale", 1.0)
            thickness = max(1, round(self.current_tool.size / scale))
            cv2.line(layer, pt1, pt2, color, thickness)
    
    def _draw_ui_overlay(self, img: np.ndarray) -> None:
        """Draw UI elements on canvas"""
        h, w = img.shape[:2]
        
        # Draw grid if enabled
        if self.show_grid:
            self._draw_grid(img)
        
        # Draw color palette
        if self.show_palette:
            self.color_picker.draw_palette(img, 10, 10)
        
        # Draw mode and tool info
        mode_text = f"Mode: {self.current_tool.mode.value} | Size: {self.current_tool.size}"
        cv2.putText(img, mode_text, (10, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Draw undo/redo info
        undo_info = f"Undo: {len(self.canvas.history)} | Redo: {len(self.canvas.redo_history)}"
        cv2.putText(img, undo_info, (w - 250, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Draw layer info
        if self.show_layers:
            layer_info = f"Layers: {len(self.canvas.layers)} | Active: {self.canvas.active_layer}"
            cv2.putText(img, layer_info, (10, h - 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    def _draw_grid(self, img: np.ndarray, spacing: int = 50) -> None:
        """Draw grid on canvas"""
        h, w = img.shape[:2]
        color = (50, 50, 50)
        
        for x in range(0, w, spacing):
            cv2.line(img, (x, 0), (x, h), color, 1)
        
        for y in range(0, h, spacing):
            cv2.line(img, (0, y), (w, y), color, 1)
    
    def set_drawing_mode(self, mode: DrawingMode) -> None:
        """Set drawing mode"""
        self.current_tool.mode = mode
    
    def set_brush_size(self, size: int) -> None:
        """Set brush size"""
        self.current_tool.size = max(1, min(50, size))
    
    def set_brush_opacity(self, opacity: float) -> None:
        """Set brush opacity (0.0 to 1.0)"""
        self.current_tool.opacity = max(0.0, min(1.0, opacity))
    
    def undo(self) -> bool:
        """Undo last action"""
        return self.canvas.undo()
    
    def redo(self) -> bool:
        """Redo last undone action"""
        return self.canvas.redo()
    
    def clear_canvas(self) -> None:
        """Clear all drawings"""
        self.canvas.clear()
        self.is_drawing = False
        self.last_point = None
    
    def save_canvas(self, filepath: str) -> bool:
        """Save canvas to file"""
        try:
            merged = self.canvas.merge_layers()
            cv2.imwrite(filepath, merged)
            return True
        except Exception as e:
            self.error_message = f"Save error: {str(e)}"
            return False
    
    def load_canvas(self, filepath: str) -> bool:
        """Load canvas from file"""
        try:
            img = cv2.imread(filepath)
            if img is None:
                return False
            
            self.canvas.clear()
            layer = self.canvas.get_active_layer()
            if layer is not None:
                layer[:] = img
            return True
        except Exception as e:
            self.error_message = f"Load error: {str(e)}"
            return False
    
    def cleanup(self) -> None:
        """Cleanup resources"""
        self.canvas.layers.clear()
        self.drawing_points.clear()
