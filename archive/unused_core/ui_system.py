"""
Phase 4: UI & Visualization System
Dashboard, module grid, analytics, and interactive controls

Complete UI system with Pygame
"""

import pygame
import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable
from datetime import datetime
import json

from module_manager import BaseModule, ModuleInfo, ModuleEvent


class UIElementType(Enum):
    """UI element types"""
    PANEL = "panel"
    BUTTON = "button"
    TEXT = "text"
    GRAPH = "graph"
    GAUGE = "gauge"
    INDICATOR = "indicator"


@dataclass
class Color:
    """Color scheme"""
    primary: Tuple[int, int, int] = (66, 135, 245)
    secondary: Tuple[int, int, int] = (245, 66, 135)
    accent: Tuple[int, int, int] = (135, 245, 66)
    background: Tuple[int, int, int] = (30, 30, 30)
    text: Tuple[int, int, int] = (255, 255, 255)
    success: Tuple[int, int, int] = (76, 175, 80)
    warning: Tuple[int, int, int] = (255, 193, 7)
    error: Tuple[int, int, int] = (244, 67, 54)
    panel_bg: Tuple[int, int, int] = (50, 50, 50)
    panel_border: Tuple[int, int, int] = (100, 100, 100)


@dataclass
class UIRect:
    """UI rectangle with position and size"""
    x: int
    y: int
    width: int
    height: int
    
    def to_pygame(self) -> pygame.Rect:
        return pygame.Rect(self.x, self.y, self.width, self.height)
    
    def contains_point(self, x: int, y: int) -> bool:
        return (self.x <= x <= self.x + self.width and 
                self.y <= y <= self.y + self.height)


class UIPanel:
    """UI Panel for grouping elements"""
    
    def __init__(self, rect: UIRect, title: str = "", color: Color = None):
        self.rect = rect
        self.title = title
        self.color = color or Color()
        self.elements: List[Any] = []
        self.visible = True
    
    def add_element(self, element: Any) -> None:
        """Add element to panel"""
        self.elements.append(element)
    
    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        """Draw panel"""
        if not self.visible:
            return
        
        # Draw background
        pygame.draw.rect(surface, self.color.panel_bg, self.rect.to_pygame())
        
        # Draw border
        pygame.draw.rect(surface, self.color.panel_border, self.rect.to_pygame(), 2)
        
        # Draw title
        if self.title:
            title_surf = font.render(self.title, True, self.color.primary)
            surface.blit(title_surf, (self.rect.x + 10, self.rect.y + 8))


class UIButton:
    """Interactive button"""
    
    def __init__(self, rect: UIRect, label: str, callback: Optional[Callable] = None,
                 color: Color = None):
        self.rect = rect
        self.label = label
        self.callback = callback
        self.color = color or Color()
        self.hovered = False
    
    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        """Draw button"""
        bg_color = self.color.secondary if self.hovered else self.color.primary
        
        pygame.draw.rect(surface, bg_color, self.rect.to_pygame())
        pygame.draw.rect(surface, self.color.text, self.rect.to_pygame(), 2)
        
        label_surf = font.render(self.label, True, self.color.text)
        label_rect = label_surf.get_rect(center=self.rect.to_pygame().center)
        surface.blit(label_surf, label_rect)
    
    def on_click(self) -> None:
        """Handle click"""
        if self.callback:
            self.callback()


class ModuleStatusIndicator:
    """Shows module status visually"""
    
    def __init__(self, rect: UIRect, module_id: str, color: Color = None):
        self.rect = rect
        self.module_id = module_id
        self.color = color or Color()
        self.status = "IDLE"
        self.fps = 0
        self.cpu_usage = 0
        self.memory_usage = 0
    
    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        """Draw status indicator"""
        # Draw background
        pygame.draw.rect(surface, self.color.panel_bg, self.rect.to_pygame())
        pygame.draw.rect(surface, self.color.panel_border, self.rect.to_pygame(), 1)
        
        # Status color
        status_color = {
            "RUNNING": self.color.success,
            "IDLE": self.color.warning,
            "ERROR": self.color.error,
            "PAUSED": self.color.warning
        }.get(self.status, self.color.text)
        
        # Draw status circle
        center_x = self.rect.x + 15
        center_y = self.rect.y + 15
        pygame.draw.circle(surface, status_color, (center_x, center_y), 8)
        
        # Draw text
        text_y = self.rect.y + 10
        module_text = font.render(self.module_id, True, self.color.text)
        surface.blit(module_text, (self.rect.x + 30, text_y))
        
        status_text = font.render(self.status, True, status_color)
        surface.blit(status_text, (self.rect.x + 30, text_y + 20))


class PerformanceGraph:
    """Performance metrics graph"""
    
    def __init__(self, rect: UIRect, title: str = "", max_points: int = 60, color: Color = None):
        self.rect = rect
        self.title = title
        self.max_points = max_points
        self.color = color or Color()
        self.data: List[float] = []
        self.min_value = 0
        self.max_value = 100
    
    def add_point(self, value: float) -> None:
        """Add data point"""
        self.data.append(value)
        if len(self.data) > self.max_points:
            self.data.pop(0)
    
    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        """Draw graph"""
        # Draw background
        pygame.draw.rect(surface, self.color.panel_bg, self.rect.to_pygame())
        pygame.draw.rect(surface, self.color.panel_border, self.rect.to_pygame(), 1)
        
        # Draw title
        if self.title:
            title_surf = font.render(self.title, True, self.color.primary)
            surface.blit(title_surf, (self.rect.x + 5, self.rect.y + 5))
        
        # Draw graph
        if len(self.data) > 1:
            points = []
            for i, value in enumerate(self.data):
                x = self.rect.x + (i * self.rect.width / self.max_points)
                normalized = (value - self.min_value) / (self.max_value - self.min_value)
                y = self.rect.y + self.rect.height - (normalized * (self.rect.height - 30))
                points.append((x, y))
            
            if len(points) > 1:
                pygame.draw.lines(surface, self.color.accent, points, 2)


class GestureHeatmap:
    """Visual heatmap of hand positions"""
    
    def __init__(self, rect: UIRect, color: Color = None):
        self.rect = rect
        self.color = color or Color()
        self.heatmap = np.zeros((rect.height, rect.width), dtype=np.uint8)
    
    def add_position(self, x: float, y: float, intensity: float = 50) -> None:
        """Add hand position to heatmap"""
        # Normalize to heatmap coordinates
        hx = int(x * self.rect.width)
        hy = int(y * self.rect.height)
        
        # Add gaussian blob
        if 0 <= hx < self.rect.width and 0 <= hy < self.rect.height:
            self.heatmap[hy, hx] = min(255, self.heatmap[hy, hx] + intensity)
    
    def draw(self, surface: pygame.Surface) -> None:
        """Draw heatmap"""
        # Normalize heatmap
        if self.heatmap.max() > 0:
            normalized = (self.heatmap / self.heatmap.max() * 255).astype(np.uint8)
        else:
            normalized = self.heatmap
        
        # Apply colormap
        heatmap_3d = np.zeros((self.rect.height, self.rect.width, 3), dtype=np.uint8)
        for i in range(self.rect.height):
            for j in range(self.rect.width):
                val = normalized[i, j]
                if val > 0:
                    heatmap_3d[i, j] = [val, 255 - val, 100]
        
        # Convert to pygame surface
        surf = pygame.surfarray.make_surface(heatmap_3d.swapaxes(0, 1))
        surface.blit(surf, (self.rect.x, self.rect.y))


class Dashboard:
    """Main dashboard UI"""
    
    def __init__(self, width: int = 1600, height: int = 900):
        self.width = width
        self.height = height
        self.color = Color()
        
        pygame.init()
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Gesture Control - Dashboard")
        
        self.font_large = pygame.font.Font(None, 36)
        self.font_normal = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 18)
        
        self.clock = pygame.time.Clock()
        self.running = True
        
        self._setup_panels()
    
    def _setup_panels(self) -> None:
        """Setup UI panels"""
        # Main header
        self.header_panel = UIPanel(
            UIRect(0, 0, self.width, 60),
            "Hand Gesture Control - Dashboard"
        )
        
        # Module grid (left side)
        self.module_panel = UIPanel(
            UIRect(0, 60, 300, self.height - 60),
            "Modules"
        )
        self.module_indicators: Dict[str, ModuleStatusIndicator] = {}
        
        # Performance graphs (middle)
        self.perf_panel = UIPanel(
            UIRect(300, 60, 600, self.height - 60),
            "Performance"
        )
        self.fps_graph = PerformanceGraph(
            UIRect(310, 100, 290, 150),
            "FPS"
        )
        self.cpu_graph = PerformanceGraph(
            UIRect(310, 260, 290, 150),
            "CPU %"
        )
        self.mem_graph = PerformanceGraph(
            UIRect(310, 420, 290, 150),
            "Memory MB"
        )
        
        # Analytics (right side)
        self.analytics_panel = UIPanel(
            UIRect(900, 60, 700, self.height - 60),
            "Analytics"
        )
        self.gesture_heatmap = GestureHeatmap(
            UIRect(910, 100, 280, 280)
        )
        
        # Control buttons (bottom right)
        self.button_start = UIButton(
            UIRect(1200, 700, 120, 40),
            "Record",
            color=self.color
        )
        self.button_stop = UIButton(
            UIRect(1330, 700, 120, 40),
            "Stop",
            color=self.color
        )
        self.button_playback = UIButton(
            UIRect(1200, 750, 120, 40),
            "Playback",
            color=self.color
        )
    
    def add_module_indicator(self, module_id: str) -> None:
        """Add module status indicator"""
        y_offset = 100 + len(self.module_indicators) * 60
        indicator = ModuleStatusIndicator(
            UIRect(10, y_offset, 280, 50),
            module_id
        )
        self.module_indicators[module_id] = indicator
    
    def update_module_status(self, module_id: str, status: str, fps: float = 0) -> None:
        """Update module status"""
        if module_id in self.module_indicators:
            self.module_indicators[module_id].status = status
            self.module_indicators[module_id].fps = fps
    
    def add_performance_data(self, fps: float, cpu: float, memory: float) -> None:
        """Add performance data"""
        self.fps_graph.add_point(fps)
        self.cpu_graph.add_point(cpu)
        self.mem_graph.add_point(memory)
    
    def add_gesture_position(self, x: float, y: float) -> None:
        """Add gesture position to heatmap"""
        self.gesture_heatmap.add_position(x, y)
    
    def draw(self) -> None:
        """Draw all UI elements"""
        self.screen.fill(self.color.background)
        
        # Draw panels
        self.header_panel.draw(self.screen, self.font_large)
        self.module_panel.draw(self.screen, self.font_normal)
        self.perf_panel.draw(self.screen, self.font_normal)
        self.analytics_panel.draw(self.screen, self.font_normal)
        
        # Draw graphs
        self.fps_graph.draw(self.screen, self.font_small)
        self.cpu_graph.draw(self.screen, self.font_small)
        self.mem_graph.draw(self.screen, self.font_small)
        
        # Draw heatmap
        self.gesture_heatmap.draw(self.screen)
        
        # Draw module indicators
        for indicator in self.module_indicators.values():
            indicator.draw(self.screen, self.font_small)
        
        # Draw buttons
        self.button_start.draw(self.screen, self.font_normal)
        self.button_stop.draw(self.screen, self.font_normal)
        self.button_playback.draw(self.screen, self.font_normal)
        
        pygame.display.flip()
    
    def handle_events(self) -> bool:
        """Handle UI events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                x, y = pygame.mouse.get_pos()
                for button in [self.button_start, self.button_stop, self.button_playback]:
                    if button.rect.contains_point(x, y):
                        button.on_click()
            elif event.type == pygame.MOUSEMOTION:
                x, y = pygame.mouse.get_pos()
                for button in [self.button_start, self.button_stop, self.button_playback]:
                    button.hovered = button.rect.contains_point(x, y)
        
        return True
    
    def update(self) -> None:
        """Update display"""
        self.draw()
        self.clock.tick(60)


class UISystemModule(BaseModule):
    """UI System Module - Dashboard and visualization"""
    
    def __init__(self, width: int = 1600, height: int = 900):
        module_info = ModuleInfo(
            module_id='ui',
            name='UI System Module',
            version='4.0',
            author='Gesture System',
            description='Dashboard, module grid, analytics visualization',
            dependencies=['module_manager'],
            config={}
        )
        super().__init__('ui', module_info)
        
        self.dashboard = Dashboard(width, height)
        self.module_stats: Dict[str, Dict] = {}
        self.performance_data = {
            'fps': [],
            'cpu': [],
            'memory': []
        }
        
        # Initialize module indicators
        for module_id in ['hand_tracker', 'gesture_engine', 'calibration',
                          'canvas', 'camera', 'voice', 'recording']:
            self.dashboard.add_module_indicator(module_id)
    
    def initialize(self) -> bool:
        """Initialize UI module"""
        return True
    
    def process(self, frame: Any = None) -> Optional[np.ndarray]:
        """Main processing loop"""
        try:
            if not self.dashboard.handle_events():
                self.running = False
                return None
            
            self.dashboard.update()
            return None
        except Exception as e:
            print(f"Error in UI process: {e}")
            return None
    
    def update_module_status(self, module_id: str, status: str, fps: float = 0) -> None:
        """Update module status display"""
        self.dashboard.update_module_status(module_id, status, fps)
    
    def add_performance_metrics(self, fps: float, cpu: float, memory: float) -> None:
        """Add performance metrics"""
        self.dashboard.add_performance_data(fps, cpu, memory)
        
        self.performance_data['fps'].append(fps)
        self.performance_data['cpu'].append(cpu)
        self.performance_data['memory'].append(memory)
    
    def add_gesture_visualization(self, x: float, y: float) -> None:
        """Add gesture to heatmap visualization"""
        self.dashboard.add_gesture_position(x, y)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get UI statistics"""
        return {
            'modules_tracked': len(self.dashboard.module_indicators),
            'performance_samples': len(self.performance_data['fps']),
            'avg_fps': np.mean(self.performance_data['fps']) if self.performance_data['fps'] else 0,
            'avg_cpu': np.mean(self.performance_data['cpu']) if self.performance_data['cpu'] else 0,
            'avg_memory': np.mean(self.performance_data['memory']) if self.performance_data['memory'] else 0
        }
    
    def cleanup(self) -> None:
        """Clean up UI resources"""
        try:
            pygame.quit()
        except Exception as e:
            print(f"Error during UI cleanup: {e}")
