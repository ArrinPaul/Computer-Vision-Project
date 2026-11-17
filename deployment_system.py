"""
Phase 8: Documentation & Deployment System
API reference, user manual, installation, deployment

Complete documentation and deployment framework
"""

import json
import os
import subprocess
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path


@dataclass
class APIEndpoint:
    """API endpoint documentation"""
    name: str
    description: str
    parameters: List[str]
    returns: str
    example: str


class APIDocumenter:
    """Generates API documentation"""
    
    def __init__(self):
        self.endpoints: Dict[str, APIEndpoint] = {}
        self._setup_endpoints()
    
    def _setup_endpoints(self) -> None:
        """Setup API endpoints"""
        # Hand Tracker API
        self.add_endpoint(APIEndpoint(
            name="HandTrackerEnhanced.process_frame",
            description="Process a video frame for hand detection",
            parameters=["frame: np.ndarray (h, w, 3)"],
            returns="Dict[str, Any] with hand positions and poses",
            example="tracker.process_frame(frame)"
        ))
        
        # Gesture Engine API
        self.add_endpoint(APIEndpoint(
            name="GestureEngine.detect_gesture",
            description="Detect gesture from hand data",
            parameters=["hand_data: Dict with position, velocity"],
            returns="GestureEvent or None",
            example="gesture = engine.detect_gesture(hand_data)"
        ))
        
        # Recording API
        self.add_endpoint(APIEndpoint(
            name="SessionRecorder.record_frame",
            description="Record a single frame to session",
            parameters=["frame: np.ndarray (h, w, 3)"],
            returns="None",
            example="recorder.record_frame(frame)"
        ))
        
        self.add_endpoint(APIEndpoint(
            name="SessionRecorder.log_gesture",
            description="Log a gesture to current session",
            parameters=["gesture: GestureLog"],
            returns="None",
            example="recorder.log_gesture(gesture)"
        ))
        
        # Playback API
        self.add_endpoint(APIEndpoint(
            name="PlaybackEngine.next_frame",
            description="Get next frame during playback",
            parameters=[],
            returns="np.ndarray or None",
            example="frame = engine.next_frame()"
        ))
        
        self.add_endpoint(APIEndpoint(
            name="PlaybackEngine.seek",
            description="Seek to specific frame",
            parameters=["frame_number: int"],
            returns="None",
            example="engine.seek(100)"
        ))
        
        # Module Manager API
        self.add_endpoint(APIEndpoint(
            name="ModuleManager.register_module",
            description="Register a new module",
            parameters=["module_id: str", "module: BaseModule"],
            returns="bool",
            example="manager.register_module('my_module', module)"
        ))
        
        self.add_endpoint(APIEndpoint(
            name="ModuleManager.emit_event",
            description="Emit event across module bus",
            parameters=["event_type: str", "data: Dict"],
            returns="None",
            example="manager.emit_event('gesture_detected', data)"
        ))
        
        # Config API
        self.add_endpoint(APIEndpoint(
            name="ConfigurationManager.load_profile",
            description="Load configuration profile",
            parameters=["profile_name: str"],
            returns="Dict with configuration",
            example="config = config_mgr.load_profile('hand_tracker')"
        ))
        
        # Performance API
        self.add_endpoint(APIEndpoint(
            name="PerformanceMonitorModule.get_performance_report",
            description="Get current performance metrics",
            parameters=[],
            returns="Dict with FPS, CPU, memory stats",
            example="report = perf.get_performance_report()"
        ))
    
    def add_endpoint(self, endpoint: APIEndpoint) -> None:
        """Add API endpoint"""
        self.endpoints[endpoint.name] = endpoint
    
    def generate_markdown(self) -> str:
        """Generate markdown documentation"""
        md = "# API Reference\n\n"
        
        for endpoint_name, endpoint in self.endpoints.items():
            md += f"## {endpoint_name}\n\n"
            md += f"**Description:** {endpoint.description}\n\n"
            
            if endpoint.parameters:
                md += "**Parameters:**\n"
                for param in endpoint.parameters:
                    md += f"- `{param}`\n"
                md += "\n"
            
            md += f"**Returns:** {endpoint.returns}\n\n"
            md += f"**Example:**\n```python\n{endpoint.example}\n```\n\n"
        
        return md
    
    def save_documentation(self, filename: str = "API_REFERENCE.md") -> bool:
        """Save API documentation"""
        try:
            with open(filename, 'w') as f:
                f.write(self.generate_markdown())
            return True
        except Exception as e:
            print(f"Error saving documentation: {e}")
            return False


class DeploymentManager:
    """Manages deployment and packaging"""
    
    @staticmethod
    def create_requirements_file(output_file: str = "requirements.txt") -> bool:
        """Create requirements.txt"""
        requirements = [
            "opencv-python==4.12.0.88",
            "mediapipe==0.10.21",
            "numpy==1.26.4",
            "pygame==2.6.1",
            "google-generativeai>=0.3.0",
            "pyttsx3>=2.90",
            "speech-recognition>=3.10.0",
            "psutil>=5.9.0",
            "pyyaml>=6.0"
        ]
        
        try:
            with open(output_file, 'w') as f:
                f.write('\n'.join(requirements))
            return True
        except Exception as e:
            print(f"Error creating requirements file: {e}")
            return False
    
    @staticmethod
    def create_setup_script(output_file: str = "setup.py") -> bool:
        """Create setup.py for installation"""
        setup_content = '''#!/usr/bin/env python3
"""
Setup script for Hand Gesture Control
"""

from setuptools import setup, find_packages

setup(
    name='gesture-control',
    version='1.0.0',
    description='Hand Gesture Interaction System',
    author='Development Team',
    author_email='dev@example.com',
    url='https://github.com/ArrinPaul/Computer-Vision-Project',
    packages=find_packages(),
    install_requires=[
        'opencv-python==4.12.0.88',
        'mediapipe==0.10.21',
        'numpy==1.26.4',
        'pygame==2.6.1',
        'google-generativeai>=0.3.0',
        'pyttsx3>=2.90',
        'speech-recognition>=3.10.0',
        'psutil>=5.9.0',
        'pyyaml>=6.0'
    ],
    python_requires='>=3.10',
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3.10',
    ],
)
'''
        try:
            with open(output_file, 'w') as f:
                f.write(setup_content)
            return True
        except Exception as e:
            print(f"Error creating setup.py: {e}")
            return False
    
    @staticmethod
    def create_docker_file(output_file: str = "Dockerfile") -> bool:
        """Create Dockerfile for containerization"""
        dockerfile = '''FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONUNBUFFERED=1

CMD ["python", "main.py"]
'''
        try:
            with open(output_file, 'w') as f:
                f.write(dockerfile)
            return True
        except Exception as e:
            print(f"Error creating Dockerfile: {e}")
            return False
    
    @staticmethod
    def create_docker_compose(output_file: str = "docker-compose.yml") -> bool:
        """Create docker-compose.yml"""
        compose_content = '''version: '3.8'

services:
  gesture-control:
    build: .
    container_name: gesture-control
    volumes:
      - ./album:/app/album
      - ./resources:/app/resources
    environment:
      - PYTHONUNBUFFERED=1
    ports:
      - "8000:8000"
    restart: unless-stopped
'''
        try:
            with open(output_file, 'w') as f:
                f.write(compose_content)
            return True
        except Exception as e:
            print(f"Error creating docker-compose: {e}")
            return False
    
    @staticmethod
    def create_installation_guide(output_file: str = "INSTALLATION.md") -> bool:
        """Create installation guide"""
        guide = '''# Installation Guide

## System Requirements

- Python 3.10 or higher
- Windows 10/11 or Linux
- 4GB RAM minimum
- Webcam for hand tracking
- 500MB free disk space

## Installation Steps

### 1. Clone Repository
```bash
git clone https://github.com/ArrinPaul/Computer-Vision-Project.git
cd "Mark 1"
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Installation
```bash
python -c "import hand_tracker_enhanced; print('Installation successful!')"
```

## Running the Application

### Quick Start
```bash
python phase3_demo.py
```

### Run Tests
```bash
python test_suite.py
```

### View Dashboard
The UI system provides a real-time dashboard:
```python
from ui_system import UISystemModule
ui = UISystemModule()
ui.process()  # In your main loop
```

## Troubleshooting

### ImportError for opencv
```bash
pip install opencv-python==4.12.0.88 --force-reinstall
```

### NumPy version conflict
```bash
pip install numpy==1.26.4 --force-reinstall
```

### Pygame display issues
Set environment variable:
```bash
export SDL_VIDEODRIVER=dummy  # For headless systems
```

## Docker Installation

### Using Docker
```bash
docker build -t gesture-control .
docker run -it gesture-control
```

### Using Docker Compose
```bash
docker-compose up
```

## Configuration

All configuration files are in `resources/config/`:
- `hand_tracker.json` - Hand tracking parameters
- `gesture_engine.json` - Gesture definitions
- `calibration.json` - Calibration profiles
- `ui.json` - UI settings
- `modules.json` - Module manager settings

Edit these files to customize behavior.

## Next Steps

1. Read [PHASE_3_QUICK_START.md](PHASE_3_QUICK_START.md) for quick start
2. Check [API_REFERENCE.md](API_REFERENCE.md) for API details
3. Run `python test_suite.py` to verify installation
4. Start building with the modules!
'''
        try:
            with open(output_file, 'w') as f:
                f.write(guide)
            return True
        except Exception as e:
            print(f"Error creating installation guide: {e}")
            return False
    
    @staticmethod
    def create_user_manual(output_file: str = "USER_MANUAL.md") -> bool:
        """Create user manual"""
        manual = '''# User Manual

## Getting Started

### 1. Recording a Gesture Session

```python
from recording_system import SessionRecorder
import cv2

recorder = SessionRecorder("my_session", fps=30)
recorder.start()

cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    recorder.record_frame(frame)

recorder.stop()
recorder.save_session(description="My recording")
cap.release()
```

### 2. Playing Back Sessions

```python
from recording_system import PlaybackEngine

engine = PlaybackEngine("album/session_my_session")
engine.play()

while engine.current_frame < len(engine.frames):
    frame = engine.next_frame()
    # Display frame
```

### 3. Analyzing Gestures

```python
timeline = engine.get_gesture_timeline()
for gesture_type, count in timeline.items():
    print(f"{gesture_type}: {count} times")
```

## Module System

All functionality is organized into modules:

### Hand Tracking
- Real-time hand detection
- Pose classification
- Multi-hand support

### Gesture Recognition
- 20+ gesture types
- Velocity-based detection
- Continuous event handling

### Canvas Drawing
- Multiple drawing modes
- Layer support
- Undo/redo

### Camera Control
- Multi-camera support
- Image filters
- Video recording

### Voice Assistant
- Gemini LLM integration
- Conversation history
- Voice commands

### Recording & Playback
- Session recording
- Gesture logging
- Heatmap visualization

## Common Tasks

### Record and Analyze
1. Run recording session
2. Perform gestures
3. Stop recording
4. Load in playback engine
5. View gesture statistics

### Dashboard Monitoring
```python
from ui_system import UISystemModule
ui = UISystemModule()

while running:
    ui.process()
    # Update with metrics
    ui.update_module_status('hand_tracker', 'RUNNING', fps=30)
    ui.add_performance_metrics(fps, cpu, memory)
```

### Performance Tuning
```python
from performance_monitor import PerformanceMonitorModule
perf = PerformanceMonitorModule()

report = perf.get_performance_report()
perf.save_performance_report("report.json")
```

## Tips & Tricks

- Use calibration to improve accuracy
- Configure gesture thresholds in config files
- Monitor performance with built-in profiler
- Save/load configuration profiles
- Use undo/redo during drawing

## FAQ

**Q: Why is hand detection failing?**
A: Try calibration. Run calibration_system.py to adjust settings.

**Q: Can I use multiple cameras?**
A: Yes! camera_module_enhanced supports up to 10 cameras.

**Q: How do I record sessions?**
A: Use SessionRecorder class or through the recording module.

**Q: What format are recordings saved in?**
A: MP4 video + JSON metadata (frames.json and gestures.json).

**Q: Can I use custom gestures?**
A: Yes, define them in gesture_engine.py.

## Support

For issues and questions:
1. Check documentation files
2. Review code examples in demo files
3. Run test suite: `python test_suite.py`
4. Check GitHub issues
'''
        try:
            with open(output_file, 'w') as f:
                f.write(manual)
            return True
        except Exception as e:
            print(f"Error creating user manual: {e}")
            return False


class DeploymentModule:
    """Main deployment module"""
    
    @staticmethod
    def full_deployment() -> bool:
        """Execute full deployment"""
        print("\n" + "="*70)
        print("PHASE 8: DEPLOYMENT INITIALIZATION")
        print("="*70)
        
        documenter = APIDocumenter()
        deployment = DeploymentManager()
        
        # Generate documentation
        print("\n[1/5] Generating API documentation...")
        if documenter.save_documentation("API_REFERENCE.md"):
            print("      ✓ API_REFERENCE.md created")
        
        # Create installation files
        print("\n[2/5] Creating requirements file...")
        if deployment.create_requirements_file():
            print("      ✓ requirements.txt created")
        
        print("\n[3/5] Creating setup script...")
        if deployment.create_setup_script():
            print("      ✓ setup.py created")
        
        print("\n[4/5] Creating Docker files...")
        if deployment.create_docker_file() and deployment.create_docker_compose():
            print("      ✓ Dockerfile and docker-compose.yml created")
        
        # Create guides
        print("\n[5/5] Creating guides...")
        if deployment.create_installation_guide():
            print("      ✓ INSTALLATION.md created")
        if deployment.create_user_manual():
            print("      ✓ USER_MANUAL.md created")
        
        print("\n" + "="*70)
        print("DEPLOYMENT COMPLETE")
        print("="*70)
        print("\nFiles created:")
        print("  - API_REFERENCE.md")
        print("  - requirements.txt")
        print("  - setup.py")
        print("  - Dockerfile")
        print("  - docker-compose.yml")
        print("  - INSTALLATION.md")
        print("  - USER_MANUAL.md")
        print("="*70 + "\n")
        
        return True


if __name__ == "__main__":
    DeploymentModule.full_deployment()
