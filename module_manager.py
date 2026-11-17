"""
Module Manager for Enhanced Module System Architecture
Phase 2.1 Implementation
Provides:
- Module lifecycle management (init, run, pause, resume, cleanup)
- Module stacking capability
- Inter-module communication through event bus
- Module priority system
- Module configuration system
"""

import time
from typing import Dict, List, Any, Optional, Callable
from enum import Enum
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections import deque


class ModuleState(Enum):
    """Module execution states"""
    IDLE = "idle"
    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class ModuleInfo:
    """Information about a module"""
    module_id: str
    name: str
    version: str
    author: str
    description: str
    dependencies: List[str] = field(default_factory=list)
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModuleEvent:
    """Event for inter-module communication"""
    source_id: str
    event_type: str
    data: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    priority: int = 0  # Higher = more important


class BaseModule(ABC):
    """
    Abstract base class for all modules
    All modules must inherit from this class
    """
    
    def __init__(self, module_id: str, module_info: ModuleInfo):
        """
        Initialize module
        
        Args:
            module_id: Unique module identifier
            module_info: Module metadata
        """
        self.module_id = module_id
        self.info = module_info
        self.state = ModuleState.IDLE
        self.error_message: Optional[str] = None
        
        # Lifecycle callbacks
        self._on_init_callbacks: List[Callable] = []
        self._on_start_callbacks: List[Callable] = []
        self._on_pause_callbacks: List[Callable] = []
        self._on_resume_callbacks: List[Callable] = []
        self._on_stop_callbacks: List[Callable] = []
        
        # Event handling
        self._event_handlers: Dict[str, List[Callable]] = {}
        self._event_history: deque = deque(maxlen=100)
        
        # Statistics
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.total_runtime = 0.0
        self.frame_count = 0
        self.error_count = 0
    
    @abstractmethod
    def initialize(self) -> bool:
        """
        Initialize module resources
        
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def process(self, frame: Any = None) -> Any:
        """
        Process frame or execute module logic
        
        Args:
            frame: Input frame (optional)
            
        Returns:
            Processed output
        """
        pass
    
    @abstractmethod
    def cleanup(self) -> None:
        """Cleanup module resources"""
        pass
    
    def start(self) -> bool:
        """Start module"""
        try:
            self.state = ModuleState.INITIALIZING
            if not self.initialize():
                self.state = ModuleState.ERROR
                return False
            
            self.state = ModuleState.RUNNING
            self.started_at = time.time()
            self._call_callbacks(self._on_start_callbacks)
            return True
        except Exception as e:
            self.error_message = str(e)
            self.state = ModuleState.ERROR
            self.error_count += 1
            return False
    
    def pause(self) -> bool:
        """Pause module execution"""
        if self.state != ModuleState.RUNNING:
            return False
        
        self.state = ModuleState.PAUSED
        self._call_callbacks(self._on_pause_callbacks)
        return True
    
    def resume(self) -> bool:
        """Resume paused module"""
        if self.state != ModuleState.PAUSED:
            return False
        
        self.state = ModuleState.RUNNING
        self._call_callbacks(self._on_resume_callbacks)
        return True
    
    def stop(self) -> None:
        """Stop module"""
        self.state = ModuleState.STOPPING
        
        # Calculate total runtime
        if self.started_at:
            self.total_runtime += time.time() - self.started_at
            self.started_at = None
        
        self.cleanup()
        self._call_callbacks(self._on_stop_callbacks)
        self.state = ModuleState.STOPPED
    
    def register_event_handler(self, event_type: str, handler: Callable) -> None:
        """Register handler for specific event type"""
        if event_type not in self._event_handlers:
            self._event_handlers[event_type] = []
        self._event_handlers[event_type].append(handler)
    
    def emit_event(self, event_type: str, data: Dict[str, Any] = None, priority: int = 0) -> None:
        """Emit event for other modules to handle"""
        event = ModuleEvent(
            source_id=self.module_id,
            event_type=event_type,
            data=data or {},
            priority=priority
        )
        self._event_history.append(event)
    
    def handle_event(self, event: ModuleEvent) -> None:
        """Handle event from another module"""
        handlers = self._event_handlers.get(event.event_type, [])
        for handler in handlers:
            try:
                handler(event)
            except Exception as e:
                self.error_message = f"Event handler error: {str(e)}"
                self.error_count += 1
    
    def _call_callbacks(self, callbacks: List[Callable]) -> None:
        """Call all registered callbacks"""
        for callback in callbacks:
            try:
                callback()
            except Exception as e:
                self.error_message = f"Callback error: {str(e)}"
                self.error_count += 1
    
    def get_status(self) -> Dict[str, Any]:
        """Get module status information"""
        return {
            'module_id': self.module_id,
            'name': self.info.name,
            'state': self.state.value,
            'running': self.state == ModuleState.RUNNING,
            'error': self.error_message,
            'frame_count': self.frame_count,
            'error_count': self.error_count,
            'total_runtime': self.total_runtime,
            'created_at': self.created_at,
            'uptime': time.time() - self.created_at
        }


class ModuleManager:
    """
    Manages module lifecycle, stacking, and communication
    
    Features:
    - Module registration and lifecycle
    - Module stacking (run multiple modules)
    - Priority-based execution
    - Event bus for inter-module communication
    - Configuration management
    """
    
    def __init__(self):
        """Initialize Module Manager"""
        self.modules: Dict[str, BaseModule] = {}
        self.module_stack: List[str] = []  # Stack of active module IDs
        self.module_priority: Dict[str, int] = {}  # Priority for each module
        
        # Event bus
        self.event_queue: deque = deque(maxlen=1000)
        self.event_history: deque = deque(maxlen=500)
        
        # Statistics
        self.total_modules_registered = 0
        self.total_events_processed = 0
        self.created_at = time.time()
    
    def register_module(
        self,
        module: BaseModule,
        priority: int = 0,
        auto_start: bool = False
    ) -> bool:
        """
        Register a module
        
        Args:
            module: Module instance (must inherit from BaseModule)
            priority: Module priority (higher = earlier execution)
            auto_start: Automatically start module
            
        Returns:
            True if successful
        """
        try:
            if module.module_id in self.modules:
                print(f"Module {module.module_id} already registered")
                return False
            
            self.modules[module.module_id] = module
            self.module_priority[module.module_id] = priority
            self.total_modules_registered += 1
            
            # Connect module to event bus
            self._connect_module_to_event_bus(module)
            
            if auto_start:
                return self.start_module(module.module_id)
            
            return True
        except Exception as e:
            print(f"Error registering module {module.module_id}: {e}")
            return False
    
    def unregister_module(self, module_id: str) -> bool:
        """Unregister a module"""
        if module_id not in self.modules:
            return False
        
        module = self.modules[module_id]
        
        # Stop if running
        if module.state == ModuleState.RUNNING:
            self.stop_module(module_id)
        
        # Remove from stack
        if module_id in self.module_stack:
            self.module_stack.remove(module_id)
        
        del self.modules[module_id]
        del self.module_priority[module_id]
        
        return True
    
    def start_module(self, module_id: str) -> bool:
        """Start a module"""
        if module_id not in self.modules:
            return False
        
        module = self.modules[module_id]
        if not module.start():
            print(f"Failed to start module {module_id}: {module.error_message}")
            return False
        
        # Add to stack if not already there
        if module_id not in self.module_stack:
            self.module_stack.append(module_id)
            self._sort_stack_by_priority()
        
        return True
    
    def stop_module(self, module_id: str) -> bool:
        """Stop a module"""
        if module_id not in self.modules:
            return False
        
        module = self.modules[module_id]
        module.stop()
        
        if module_id in self.module_stack:
            self.module_stack.remove(module_id)
        
        return True
    
    def pause_module(self, module_id: str) -> bool:
        """Pause a module"""
        if module_id not in self.modules:
            return False
        
        return self.modules[module_id].pause()
    
    def resume_module(self, module_id: str) -> bool:
        """Resume a paused module"""
        if module_id not in self.modules:
            return False
        
        return self.modules[module_id].resume()
    
    def execute_modules(self, frame: Any = None) -> Dict[str, Any]:
        """
        Execute all active modules in priority order
        
        Args:
            frame: Input frame to process (optional)
            
        Returns:
            Dictionary of module outputs: {module_id: output}
        """
        outputs = {}
        
        # Process events first
        self._process_event_queue()
        
        # Execute modules in priority order
        for module_id in self.module_stack:
            module = self.modules[module_id]
            
            if module.state != ModuleState.RUNNING:
                continue
            
            try:
                output = module.process(frame)
                module.frame_count += 1
                outputs[module_id] = output
            except Exception as e:
                module.error_message = str(e)
                module.error_count += 1
                module.state = ModuleState.ERROR
        
        return outputs
    
    def emit_event(
        self,
        source_id: str,
        event_type: str,
        data: Dict[str, Any] = None,
        priority: int = 0
    ) -> None:
        """Emit event to be processed"""
        event = ModuleEvent(
            source_id=source_id,
            event_type=event_type,
            data=data or {},
            priority=priority
        )
        self.event_queue.append(event)
    
    def _process_event_queue(self) -> None:
        """Process pending events and deliver to handlers"""
        # Sort events by priority
        events = sorted(self.event_queue, key=lambda e: e.priority, reverse=True)
        self.event_queue.clear()
        
        for event in events:
            self.event_history.append(event)
            self.total_events_processed += 1
            
            # Deliver to all modules
            for module_id, module in self.modules.items():
                if module_id != event.source_id:  # Don't send to source
                    module.handle_event(event)
    
    def _connect_module_to_event_bus(self, module: BaseModule) -> None:
        """Connect module's emit_event to manager"""
        original_emit = module.emit_event
        
        def emit_wrapper(event_type: str, data: Dict = None, priority: int = 0):
            self.emit_event(module.module_id, event_type, data, priority)
        
        module.emit_event = emit_wrapper
    
    def _sort_stack_by_priority(self) -> None:
        """Sort execution stack by priority"""
        self.module_stack.sort(
            key=lambda mid: self.module_priority[mid],
            reverse=True
        )
    
    def get_module(self, module_id: str) -> Optional[BaseModule]:
        """Get module by ID"""
        return self.modules.get(module_id)
    
    def get_active_modules(self) -> List[str]:
        """Get list of active (running) module IDs"""
        return [mid for mid in self.module_stack 
                if self.modules[mid].state == ModuleState.RUNNING]
    
    def get_all_modules(self) -> List[str]:
        """Get list of all registered module IDs"""
        return list(self.modules.keys())
    
    def push_module(self, module_id: str) -> bool:
        """Push module to top of stack (make active)"""
        if module_id not in self.modules:
            return False
        
        if module_id in self.module_stack:
            self.module_stack.remove(module_id)
        
        self.module_stack.insert(0, module_id)
        return True
    
    def pop_module(self) -> Optional[str]:
        """Pop active module from stack"""
        if not self.module_stack:
            return None
        
        return self.module_stack.pop(0)
    
    def switch_module(self, target_id: str, pause_current: bool = True) -> bool:
        """
        Switch to different module
        
        Args:
            target_id: Target module to activate
            pause_current: Pause current active module
            
        Returns:
            True if successful
        """
        if target_id not in self.modules:
            return False
        
        # Pause current
        if pause_current and self.module_stack:
            current_id = self.module_stack[0]
            self.pause_module(current_id)
        
        # Activate target
        return self.push_module(target_id)
    
    def get_manager_status(self) -> Dict[str, Any]:
        """Get overall manager status"""
        return {
            'uptime': time.time() - self.created_at,
            'total_modules': len(self.modules),
            'active_modules': len(self.get_active_modules()),
            'total_registered': self.total_modules_registered,
            'total_events': self.total_events_processed,
            'event_queue_size': len(self.event_queue),
            'modules': {
                mid: self.modules[mid].get_status()
                for mid in self.modules
            }
        }
    
    def get_module_status(self, module_id: str) -> Optional[Dict[str, Any]]:
        """Get specific module status"""
        if module_id not in self.modules:
            return None
        
        return self.modules[module_id].get_status()
    
    def cleanup_all(self) -> None:
        """Cleanup all modules"""
        for module_id in list(self.modules.keys()):
            self.stop_module(module_id)
        
        self.modules.clear()
        self.module_stack.clear()
        self.module_priority.clear()
        self.event_queue.clear()
    
    def print_status(self) -> None:
        """Print manager status to console"""
        status = self.get_manager_status()
        
        print("\n" + "="*60)
        print("MODULE MANAGER STATUS")
        print("="*60)
        print(f"Uptime: {status['uptime']:.1f}s")
        print(f"Total Modules: {status['total_modules']}")
        print(f"Active Modules: {status['active_modules']}")
        print(f"Total Events Processed: {status['total_events']}")
        print(f"Event Queue Size: {status['event_queue_size']}")
        
        print("\nModule Stack (execution order):")
        for i, mid in enumerate(self.module_stack):
            mod = self.modules[mid]
            print(f"  {i+1}. {mod.info.name} ({mid}) - {mod.state.value}")
        
        print("\nModule Details:")
        for mid, module in self.modules.items():
            mod_status = module.get_status()
            print(f"  {module.info.name}:")
            print(f"    State: {mod_status['state']}")
            print(f"    Frames: {mod_status['frame_count']}")
            print(f"    Errors: {mod_status['error_count']}")
            if mod_status['error']:
                print(f"    Error: {mod_status['error']}")
        
        print("="*60 + "\n")
