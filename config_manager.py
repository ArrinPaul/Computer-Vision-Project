"""
Configuration Manager System
Phase 6.1 Implementation
Provides:
- YAML/JSON configuration support
- Profile management (save/load)
- Settings validation
- Default configuration generation
"""

import json
import os
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from pathlib import Path


try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


@dataclass
class ConfigProfile:
    """Configuration profile"""
    name: str
    description: str
    settings: Dict[str, Any]
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ConfigValidator:
    """Validates configuration values against schema"""
    
    @staticmethod
    def validate_type(value: Any, expected_type: type) -> bool:
        """Validate value type"""
        return isinstance(value, expected_type)
    
    @staticmethod
    def validate_range(value: float, min_val: float = None, max_val: float = None) -> bool:
        """Validate value is within range"""
        if min_val is not None and value < min_val:
            return False
        if max_val is not None and value > max_val:
            return False
        return True
    
    @staticmethod
    def validate_choices(value: Any, choices: List[Any]) -> bool:
        """Validate value is one of choices"""
        return value in choices
    
    @staticmethod
    def validate_positive(value: float) -> bool:
        """Validate value is positive"""
        return value > 0


class ConfigurationManager:
    """
    Configuration management system with:
    - YAML/JSON support
    - Profile management
    - Validation
    - Defaults
    """
    
    def __init__(
        self,
        config_dir: str = "resources/config",
        default_profile: str = "default"
    ):
        """
        Initialize Configuration Manager
        
        Args:
            config_dir: Directory for configuration files
            default_profile: Default profile to load
        """
        self.config_dir = Path(config_dir)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        self.default_profile_name = default_profile
        self.current_profile: Optional[ConfigProfile] = None
        self.profiles: Dict[str, ConfigProfile] = {}
        self.validators: Dict[str, callable] = {}
        
        # Load existing profiles
        self._load_profiles()
        
        # Load default profile
        if default_profile in self.profiles:
            self.load_profile(default_profile)
    
    def create_profile(
        self,
        name: str,
        settings: Dict[str, Any],
        description: str = "",
        save: bool = True
    ) -> ConfigProfile:
        """
        Create a new configuration profile
        
        Args:
            name: Profile name
            settings: Configuration settings dictionary
            description: Profile description
            save: Save to file immediately
            
        Returns:
            Created ConfigProfile
        """
        profile = ConfigProfile(
            name=name,
            description=description,
            settings=settings,
            metadata={'created': str(Path.ctime(self.config_dir))}
        )
        
        self.profiles[name] = profile
        
        if save:
            self._save_profile(profile)
        
        print(f"Profile '{name}' created")
        return profile
    
    def load_profile(self, name: str) -> bool:
        """
        Load a configuration profile
        
        Args:
            name: Profile name to load
            
        Returns:
            True if successful
        """
        if name not in self.profiles:
            print(f"Profile '{name}' not found")
            return False
        
        self.current_profile = self.profiles[name]
        print(f"Loaded profile '{name}'")
        return True
    
    def save_current_profile(self) -> bool:
        """Save current profile to file"""
        if not self.current_profile:
            print("No profile loaded")
            return False
        
        self._save_profile(self.current_profile)
        return True
    
    def _save_profile(self, profile: ConfigProfile) -> bool:
        """Save profile to file"""
        try:
            # Determine file format
            json_path = self.config_dir / f"{profile.name}.json"
            yaml_path = self.config_dir / f"{profile.name}.yaml"
            
            # Save as JSON
            profile_data = {
                'name': profile.name,
                'description': profile.description,
                'settings': profile.settings,
                'metadata': profile.metadata or {}
            }
            
            with open(json_path, 'w') as f:
                json.dump(profile_data, f, indent=2)
            
            # Also save as YAML if available
            if HAS_YAML:
                with open(yaml_path, 'w') as f:
                    yaml.dump(profile_data, f, default_flow_style=False)
            
            print(f"Profile '{profile.name}' saved to {json_path}")
            return True
        except Exception as e:
            print(f"Error saving profile: {e}")
            return False
    
    def _load_profiles(self) -> None:
        """Load all profiles from config directory"""
        try:
            # Load JSON profiles
            for json_file in self.config_dir.glob("*.json"):
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                    
                    profile = ConfigProfile(
                        name=data['name'],
                        description=data.get('description', ''),
                        settings=data.get('settings', {}),
                        metadata=data.get('metadata', {})
                    )
                    
                    self.profiles[profile.name] = profile
                except Exception as e:
                    print(f"Error loading {json_file}: {e}")
        except Exception as e:
            print(f"Error loading profiles: {e}")
    
    def get_setting(self, key: str, default: Any = None) -> Any:
        """Get a configuration setting"""
        if not self.current_profile:
            return default
        
        return self.current_profile.settings.get(key, default)
    
    def set_setting(self, key: str, value: Any) -> bool:
        """Set a configuration setting"""
        if not self.current_profile:
            print("No profile loaded")
            return False
        
        # Validate if validator exists
        if key in self.validators:
            if not self.validators[key](value):
                print(f"Invalid value for {key}: {value}")
                return False
        
        self.current_profile.settings[key] = value
        return True
    
    def register_validator(self, key: str, validator: callable) -> None:
        """Register a validator function for a setting"""
        self.validators[key] = validator
    
    def get_profile_names(self) -> List[str]:
        """Get list of available profile names"""
        return list(self.profiles.keys())
    
    def delete_profile(self, name: str) -> bool:
        """Delete a configuration profile"""
        if name not in self.profiles:
            return False
        
        # Delete from memory
        del self.profiles[name]
        
        # Delete files
        (self.config_dir / f"{name}.json").unlink(missing_ok=True)
        (self.config_dir / f"{name}.yaml").unlink(missing_ok=True)
        
        return True
    
    def get_current_settings(self) -> Dict[str, Any]:
        """Get all current settings"""
        if not self.current_profile:
            return {}
        
        return self.current_profile.settings.copy()
    
    def import_settings(self, filepath: str) -> bool:
        """Import settings from file"""
        try:
            with open(filepath, 'r') as f:
                if filepath.endswith('.yaml') or filepath.endswith('.yml'):
                    if HAS_YAML:
                        data = yaml.safe_load(f)
                    else:
                        print("YAML support not available")
                        return False
                else:
                    data = json.load(f)
            
            if not self.current_profile:
                print("No profile loaded")
                return False
            
            self.current_profile.settings.update(data)
            return True
        except Exception as e:
            print(f"Error importing settings: {e}")
            return False
    
    def export_settings(self, filepath: str, profile_name: str = None) -> bool:
        """Export settings to file"""
        try:
            profile = self.profiles.get(profile_name) if profile_name else self.current_profile
            
            if not profile:
                print("No profile to export")
                return False
            
            with open(filepath, 'w') as f:
                if filepath.endswith('.yaml') or filepath.endswith('.yml'):
                    if HAS_YAML:
                        yaml.dump(profile.settings, f, default_flow_style=False)
                    else:
                        print("YAML support not available")
                        return False
                else:
                    json.dump(profile.settings, f, indent=2)
            
            print(f"Settings exported to {filepath}")
            return True
        except Exception as e:
            print(f"Error exporting settings: {e}")
            return False
    
    def get_profile_info(self, name: str = None) -> Dict[str, Any]:
        """Get profile information"""
        profile = self.profiles.get(name) if name else self.current_profile
        
        if not profile:
            return {}
        
        return {
            'name': profile.name,
            'description': profile.description,
            'settings': profile.settings,
            'metadata': profile.metadata,
            'setting_count': len(profile.settings)
        }
    
    def print_profile_info(self, name: str = None) -> None:
        """Print profile information"""
        info = self.get_profile_info(name)
        
        if not info:
            print("Profile not found")
            return
        
        print(f"\nProfile: {info['name']}")
        print(f"Description: {info['description']}")
        print(f"Settings ({info['setting_count']}):")
        
        for key, value in sorted(info['settings'].items()):
            print(f"  {key}: {value}")
        
        if info['metadata']:
            print(f"Metadata: {info['metadata']}")


# Built-in default configurations
DEFAULT_CONFIGS = {
    "hand_tracker": {
        "max_hands": 2,
        "detection_confidence": 0.8,
        "tracking_confidence": 0.7,
        "static_image_mode": False,
        "enable_kalman": True,
        "history_size": 10
    },
    "gesture_engine": {
        "min_confidence": 0.7,
        "swipe_velocity_threshold": 1.5,
        "swipe_min_distance": 0.15,
        "hold_duration": 0.5,
        "gesture_cooldown": 0.3
    },
    "calibration": {
        "camera_resolution": [1280, 720],
        "screen_resolution": [1920, 1080],
        "aspect_ratio_correction": True,
        "perspective_correction": True
    },
    "ui": {
        "window_width": 1280,
        "window_height": 720,
        "show_debug": True,
        "show_landmarks": True,
        "show_fps": True
    },
    "modules": {
        "auto_start": False,
        "module_timeout": 30.0,
        "max_concurrent": 3,
        "pause_on_error": True
    }
}


def create_default_configs(config_dir: str = "resources/config") -> None:
    """Create default configuration profiles"""
    config_path = Path(config_dir)
    config_path.mkdir(parents=True, exist_ok=True)
    
    for name, settings in DEFAULT_CONFIGS.items():
        filepath = config_path / f"{name}.json"
        
        if not filepath.exists():
            with open(filepath, 'w') as f:
                json.dump({
                    'name': name,
                    'description': f'Default configuration for {name}',
                    'settings': settings,
                    'metadata': {'type': 'default'}
                }, f, indent=2)
            
            print(f"Created default config: {name}")
