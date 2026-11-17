"""
Phase 5: Performance Profiling & Optimization System
Bottleneck detection, memory monitoring, CPU/GPU tracking

Complete performance analysis suite
"""

import time
import psutil
import threading
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
import json
from datetime import datetime

from module_manager import BaseModule, ModuleInfo


class PerformanceLevel(Enum):
    """Performance levels"""
    EXCELLENT = "excellent"  # >90 FPS
    GOOD = "good"            # 60-90 FPS
    FAIR = "fair"            # 30-60 FPS
    POOR = "poor"            # <30 FPS


@dataclass
class FrameMetrics:
    """Per-frame performance metrics"""
    timestamp: float
    frame_number: int
    fps: float
    cpu_percent: float
    memory_mb: float
    memory_percent: float
    module_times: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'timestamp': self.timestamp,
            'frame_number': self.frame_number,
            'fps': self.fps,
            'cpu_percent': self.cpu_percent,
            'memory_mb': self.memory_mb,
            'memory_percent': self.memory_percent,
            'module_times': self.module_times
        }


@dataclass
class ModuleMetrics:
    """Module-level performance metrics"""
    module_id: str
    total_time: float = 0
    call_count: int = 0
    avg_time: float = 0
    min_time: float = float('inf')
    max_time: float = 0
    last_called: float = 0
    
    def update(self, execution_time: float) -> None:
        """Update metrics"""
        self.total_time += execution_time
        self.call_count += 1
        self.avg_time = self.total_time / self.call_count
        self.min_time = min(self.min_time, execution_time)
        self.max_time = max(self.max_time, execution_time)
        self.last_called = time.time()
    
    def to_dict(self) -> Dict:
        return {
            'module_id': self.module_id,
            'total_time': self.total_time,
            'call_count': self.call_count,
            'avg_time': self.avg_time,
            'min_time': self.min_time,
            'max_time': self.max_time,
            'last_called': self.last_called
        }


class FrameProfiler:
    """Profiles individual frame execution"""
    
    def __init__(self, max_frames: int = 300):
        self.max_frames = max_frames
        self.frames: List[FrameMetrics] = deque(maxlen=max_frames)
        self.frame_count = 0
        self.start_time = None
        self.process = psutil.Process()
    
    def start_frame(self) -> None:
        """Mark frame start"""
        self.frame_count += 1
        if self.start_time is None:
            self.start_time = time.time()
    
    def end_frame(self, module_times: Dict[str, float] = None) -> FrameMetrics:
        """Mark frame end and collect metrics"""
        now = time.time()
        elapsed = now - self.start_time if self.start_time else 0
        fps = 1.0 / elapsed if elapsed > 0 else 0
        
        # System metrics
        cpu_percent = self.process.cpu_percent()
        memory_info = self.process.memory_info()
        memory_mb = memory_info.rss / (1024 * 1024)
        memory_percent = self.process.memory_percent()
        
        metrics = FrameMetrics(
            timestamp=now,
            frame_number=self.frame_count,
            fps=fps,
            cpu_percent=cpu_percent,
            memory_mb=memory_mb,
            memory_percent=memory_percent,
            module_times=module_times or {}
        )
        
        self.frames.append(metrics)
        return metrics
    
    def get_average_fps(self) -> float:
        """Get average FPS"""
        if not self.frames:
            return 0
        return sum(f.fps for f in self.frames) / len(self.frames)
    
    def get_average_cpu(self) -> float:
        """Get average CPU usage"""
        if not self.frames:
            return 0
        return sum(f.cpu_percent for f in self.frames) / len(self.frames)
    
    def get_average_memory(self) -> float:
        """Get average memory usage"""
        if not self.frames:
            return 0
        return sum(f.memory_mb for f in self.frames) / len(self.frames)
    
    def get_performance_level(self) -> PerformanceLevel:
        """Determine overall performance level"""
        avg_fps = self.get_average_fps()
        if avg_fps >= 90:
            return PerformanceLevel.EXCELLENT
        elif avg_fps >= 60:
            return PerformanceLevel.GOOD
        elif avg_fps >= 30:
            return PerformanceLevel.FAIR
        else:
            return PerformanceLevel.POOR
    
    def get_statistics(self) -> Dict:
        """Get statistics"""
        if not self.frames:
            return {}
        
        frames_list = list(self.frames)
        fps_values = [f.fps for f in frames_list]
        cpu_values = [f.cpu_percent for f in frames_list]
        memory_values = [f.memory_mb for f in frames_list]
        
        return {
            'total_frames': self.frame_count,
            'tracked_frames': len(frames_list),
            'avg_fps': sum(fps_values) / len(fps_values),
            'min_fps': min(fps_values),
            'max_fps': max(fps_values),
            'avg_cpu': sum(cpu_values) / len(cpu_values),
            'min_cpu': min(cpu_values),
            'max_cpu': max(cpu_values),
            'avg_memory_mb': sum(memory_values) / len(memory_values),
            'min_memory_mb': min(memory_values),
            'max_memory_mb': max(memory_values),
            'performance_level': self.get_performance_level().value
        }


class ModuleProfiler:
    """Profiles individual module execution"""
    
    def __init__(self):
        self.modules: Dict[str, ModuleMetrics] = {}
        self.current_module: Optional[str] = None
        self.module_start_time: Optional[float] = None
    
    def start_module(self, module_id: str) -> None:
        """Start timing module"""
        self.current_module = module_id
        self.module_start_time = time.time()
        
        if module_id not in self.modules:
            self.modules[module_id] = ModuleMetrics(module_id)
    
    def end_module(self) -> None:
        """End timing module"""
        if self.current_module and self.module_start_time:
            elapsed = time.time() - self.module_start_time
            self.modules[self.current_module].update(elapsed)
        
        self.current_module = None
        self.module_start_time = None
    
    def get_slowest_modules(self, count: int = 5) -> List[ModuleMetrics]:
        """Get slowest modules"""
        sorted_modules = sorted(
            self.modules.values(),
            key=lambda m: m.avg_time,
            reverse=True
        )
        return sorted_modules[:count]
    
    def get_statistics(self) -> Dict:
        """Get statistics"""
        return {
            module_id: metrics.to_dict()
            for module_id, metrics in self.modules.items()
        }


class MemoryMonitor:
    """Monitors memory usage and detects leaks"""
    
    def __init__(self, threshold_mb: float = 500):
        self.threshold_mb = threshold_mb
        self.process = psutil.Process()
        self.peak_memory = 0
        self.memory_history: List[Tuple[float, float]] = []
        self.warning_issued = False
    
    def check_memory(self) -> Dict:
        """Check memory usage"""
        memory_info = self.process.memory_info()
        memory_mb = memory_info.rss / (1024 * 1024)
        
        self.peak_memory = max(self.peak_memory, memory_mb)
        self.memory_history.append((time.time(), memory_mb))
        
        # Keep last 300 samples
        if len(self.memory_history) > 300:
            self.memory_history.pop(0)
        
        # Detect memory leak (steady increase)
        leak_detected = False
        if len(self.memory_history) > 100:
            old_avg = sum(m for _, m in self.memory_history[:50]) / 50
            new_avg = sum(m for _, m in self.memory_history[-50:]) / 50
            leak_detected = new_avg > old_avg * 1.1  # 10% increase
        
        return {
            'current_mb': memory_mb,
            'peak_mb': self.peak_memory,
            'percent': self.process.memory_percent(),
            'threshold_exceeded': memory_mb > self.threshold_mb,
            'leak_detected': leak_detected,
            'warning': memory_mb > self.threshold_mb
        }


class SystemProfiler:
    """System-wide performance profiler"""
    
    def __init__(self):
        self.frame_profiler = FrameProfiler()
        self.module_profiler = ModuleProfiler()
        self.memory_monitor = MemoryMonitor()
        self.enabled = True
        self.lock = threading.Lock()
    
    def start_frame(self) -> None:
        """Start frame profiling"""
        if self.enabled:
            self.frame_profiler.start_frame()
    
    def end_frame(self) -> None:
        """End frame profiling"""
        if self.enabled:
            module_times = {}
            for mod_id, metrics in self.module_profiler.modules.items():
                module_times[mod_id] = metrics.avg_time
            self.frame_profiler.end_frame(module_times)
    
    def start_module(self, module_id: str) -> None:
        """Start module profiling"""
        if self.enabled:
            with self.lock:
                self.module_profiler.start_module(module_id)
    
    def end_module(self) -> None:
        """End module profiling"""
        if self.enabled:
            with self.lock:
                self.module_profiler.end_module()
    
    def get_full_report(self) -> Dict:
        """Get comprehensive performance report"""
        memory_info = self.memory_monitor.check_memory()
        
        return {
            'timestamp': datetime.now().isoformat(),
            'frame_metrics': self.frame_profiler.get_statistics(),
            'module_metrics': self.module_profiler.get_statistics(),
            'slowest_modules': [m.to_dict() for m in self.module_profiler.get_slowest_modules()],
            'memory': memory_info,
            'performance_level': self.frame_profiler.get_performance_level().value
        }
    
    def save_report(self, filename: str) -> bool:
        """Save performance report"""
        try:
            report = self.get_full_report()
            with open(filename, 'w') as f:
                json.dump(report, f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving report: {e}")
            return False


class PerformanceMonitorModule(BaseModule):
    """Performance Monitoring Module"""
    
    def __init__(self):
        module_info = ModuleInfo(
            module_id='performance',
            name='Performance Monitor Module',
            version='5.0',
            author='Gesture System',
            description='System profiling, bottleneck detection, memory monitoring',
            dependencies=['module_manager'],
            config={}
        )
        super().__init__('performance', module_info)
        
        self.profiler = SystemProfiler()
        self.reports: List[Dict] = []
    
    def initialize(self) -> bool:
        """Initialize performance module"""
        return True
    
    def process(self, frame: Any = None) -> Optional[Any]:
        """Main processing loop"""
        self.profiler.start_frame()
        # Frame processing happens here
        self.profiler.end_frame()
        return None
    
    def start_module_profiling(self, module_id: str) -> None:
        """Start profiling a module"""
        self.profiler.start_module(module_id)
    
    def end_module_profiling(self) -> None:
        """End module profiling"""
        self.profiler.end_module()
    
    def get_performance_report(self) -> Dict:
        """Get current performance report"""
        return self.profiler.get_full_report()
    
    def save_performance_report(self, filename: str) -> bool:
        """Save performance report to file"""
        return self.profiler.save_report(filename)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get module statistics"""
        frame_stats = self.profiler.frame_profiler.get_statistics()
        return {
            'frame_count': self.profiler.frame_profiler.frame_count,
            'avg_fps': frame_stats.get('avg_fps', 0),
            'avg_cpu': frame_stats.get('avg_cpu', 0),
            'avg_memory_mb': frame_stats.get('avg_memory_mb', 0),
            'performance_level': frame_stats.get('performance_level', 'unknown'),
            'memory_warning': self.profiler.memory_monitor.check_memory()['warning']
        }
    
    def cleanup(self) -> None:
        """Clean up resources"""
        try:
            self.save_performance_report("performance_report.json")
        except Exception as e:
            print(f"Error during performance cleanup: {e}")
