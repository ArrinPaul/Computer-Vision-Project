"""
Enhanced Voice Assistant with Multi-Model LLM Support
Provides conversational AI, command processing, and context awareness

Phase 2.4 Implementation
"""

import os
import json
import threading
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Callable
from pathlib import Path
from datetime import datetime
from collections import deque
import re

# Optional imports for different LLM providers
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

# For speech recognition (optional)
try:
    import speech_recognition as sr
    HAS_SPEECH_RECOGNITION = True
except ImportError:
    HAS_SPEECH_RECOGNITION = False

# For text-to-speech
try:
    import pyttsx3
    HAS_PYTTSX3 = True
except ImportError:
    HAS_PYTTSX3 = False

from module_manager import BaseModule, ModuleInfo, ModuleEvent


class LLMProvider(Enum):
    """Available LLM providers"""
    GEMINI = "gemini"
    OPENAI = "openai"  # Future support
    LOCAL = "local"  # Future support
    MOCK = "mock"  # For testing


class ResponseMode(Enum):
    """Response generation modes"""
    CONVERSATIONAL = "conversational"
    COMMAND = "command"
    QUERY = "query"
    CONFIRMATION = "confirmation"


class TTSVoice(Enum):
    """Available TTS voices"""
    MALE = "male"
    FEMALE = "female"
    NEUTRAL = "neutral"


@dataclass
class ConversationTurn:
    """Single turn in conversation"""
    timestamp: datetime
    user_input: str
    assistant_response: str
    confidence: float = 1.0
    response_time: float = 0.0
    tokens_used: int = 0
    mode: ResponseMode = ResponseMode.CONVERSATIONAL


@dataclass
class VoiceCommandMapping:
    """Voice command to action mapping"""
    command_pattern: str  # Regex pattern
    action: str  # Action name
    handler: Optional[Callable] = None
    description: str = ""
    confidence_threshold: float = 0.7


@dataclass
class LLMSettings:
    """LLM Configuration"""
    provider: LLMProvider = LLMProvider.GEMINI
    model_name: str = "gemini-pro"
    temperature: float = 0.7  # 0.0 - 1.0
    max_tokens: int = 500
    top_p: float = 0.9
    top_k: int = 40
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    api_key: Optional[str] = None


@dataclass
class TTSSettings:
    """Text-to-Speech Configuration"""
    enabled: bool = True
    voice: TTSVoice = TTSVoice.NEUTRAL
    rate: float = 150.0  # Words per minute
    volume: float = 1.0  # 0.0 - 1.0
    language: str = "en-US"
    output_audio: bool = False  # Save audio to file


@dataclass
class ContextMemory:
    """Conversation context and memory"""
    user_name: str = "User"
    session_topic: str = ""
    recent_gestures: List[str] = field(default_factory=list)
    recent_commands: List[str] = field(default_factory=list)
    preferences: Dict[str, Any] = field(default_factory=dict)
    system_state: Dict[str, Any] = field(default_factory=dict)


class ConversationHistory:
    """Thread-safe conversation history manager"""
    
    def __init__(self, max_turns: int = 50):
        self.max_turns = max_turns
        self.turns: deque = deque(maxlen=max_turns)
        self.lock = threading.Lock()
    
    def add_turn(self, turn: ConversationTurn) -> None:
        """Add conversation turn"""
        with self.lock:
            self.turns.append(turn)
    
    def get_recent_turns(self, count: int = 5) -> List[ConversationTurn]:
        """Get recent conversation turns"""
        with self.lock:
            return list(self.turns)[-count:]
    
    def get_context_string(self, count: int = 5) -> str:
        """Get formatted context string for LLM"""
        recent = self.get_recent_turns(count)
        context = ""
        for turn in recent:
            context += f"User: {turn.user_input}\n"
            context += f"Assistant: {turn.assistant_response}\n\n"
        return context
    
    def clear(self) -> None:
        """Clear history"""
        with self.lock:
            self.turns.clear()
    
    def get_size(self) -> int:
        """Get current history size"""
        with self.lock:
            return len(self.turns)
    
    def save_to_file(self, filepath: str) -> bool:
        """Save conversation to JSON file"""
        try:
            with self.lock:
                turns_data = []
                for turn in self.turns:
                    turns_data.append({
                        'timestamp': turn.timestamp.isoformat(),
                        'user_input': turn.user_input,
                        'assistant_response': turn.assistant_response,
                        'confidence': turn.confidence,
                        'response_time': turn.response_time,
                        'tokens_used': turn.tokens_used,
                        'mode': turn.mode.value
                    })
                
                with open(filepath, 'w') as f:
                    json.dump(turns_data, f, indent=2)
                return True
        except Exception as e:
            print(f"Error saving conversation: {e}")
            return False
    
    def load_from_file(self, filepath: str) -> bool:
        """Load conversation from JSON file"""
        try:
            with open(filepath, 'r') as f:
                turns_data = json.load(f)
            
            with self.lock:
                self.turns.clear()
                for data in turns_data:
                    turn = ConversationTurn(
                        timestamp=datetime.fromisoformat(data['timestamp']),
                        user_input=data['user_input'],
                        assistant_response=data['assistant_response'],
                        confidence=data.get('confidence', 1.0),
                        response_time=data.get('response_time', 0.0),
                        tokens_used=data.get('tokens_used', 0),
                        mode=ResponseMode(data.get('mode', 'conversational'))
                    )
                    self.turns.append(turn)
            return True
        except Exception as e:
            print(f"Error loading conversation: {e}")
            return False


class ResponseCache:
    """Cache for common responses to improve performance"""
    
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.cache: Dict[str, Tuple[str, float]] = {}
        self.access_count: Dict[str, int] = {}
        self.lock = threading.Lock()
    
    def get(self, query: str) -> Optional[str]:
        """Get cached response"""
        with self.lock:
            if query in self.cache:
                self.access_count[query] = self.access_count.get(query, 0) + 1
                response, _ = self.cache[query]
                return response
        return None
    
    def set(self, query: str, response: str) -> None:
        """Cache a response"""
        with self.lock:
            if len(self.cache) >= self.max_size:
                # Remove least accessed item
                least_accessed = min(self.access_count, key=self.access_count.get)
                del self.cache[least_accessed]
                del self.access_count[least_accessed]
            
            self.cache[query] = (response, time.time())
            self.access_count[query] = 0
    
    def clear(self) -> None:
        """Clear cache"""
        with self.lock:
            self.cache.clear()
            self.access_count.clear()
    
    def get_size(self) -> int:
        """Get cache size"""
        with self.lock:
            return len(self.cache)


class LLMService:
    """Abstraction layer for different LLM providers"""
    
    def __init__(self, settings: LLMSettings):
        self.settings = settings
        self.is_ready = False
        self.initialize()
    
    def initialize(self) -> bool:
        """Initialize LLM service"""
        try:
            if self.settings.provider == LLMProvider.GEMINI:
                if not HAS_GEMINI:
                    print("ERROR: google-generativeai not installed")
                    return False
                
                if self.settings.api_key:
                    genai.configure(api_key=self.settings.api_key)
                elif os.getenv('GOOGLE_API_KEY'):
                    genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))
                else:
                    print("WARNING: GOOGLE_API_KEY not found")
                    return False
                
                self.model = genai.GenerativeModel(self.settings.model_name)
                self.is_ready = True
                return True
            
            elif self.settings.provider == LLMProvider.MOCK:
                # Mock provider for testing
                self.is_ready = True
                return True
            
            else:
                print(f"Provider {self.settings.provider.value} not yet implemented")
                return False
        except Exception as e:
            print(f"Error initializing LLM service: {e}")
            return False
    
    def generate_response(self, prompt: str, context: str = "") -> Optional[Tuple[str, int]]:
        """Generate response from LLM"""
        if not self.is_ready:
            return None
        
        try:
            if self.settings.provider == LLMProvider.GEMINI:
                return self._generate_gemini(prompt, context)
            elif self.settings.provider == LLMProvider.MOCK:
                return self._generate_mock(prompt, context)
            else:
                return None
        except Exception as e:
            print(f"Error generating response: {e}")
            return None
    
    def _generate_gemini(self, prompt: str, context: str = "") -> Optional[Tuple[str, int]]:
        """Generate response using Gemini"""
        try:
            full_prompt = context + "\n" + prompt if context else prompt
            
            generation_config = {
                "temperature": self.settings.temperature,
                "top_p": self.settings.top_p,
                "top_k": self.settings.top_k,
                "max_output_tokens": self.settings.max_tokens,
            }
            
            response = self.model.generate_content(
                full_prompt,
                generation_config=generation_config,
                stream=False
            )
            
            return (response.text, len(response.text.split()))
        except Exception as e:
            print(f"Gemini error: {e}")
            return None
    
    def _generate_mock(self, prompt: str, context: str = "") -> Tuple[str, int]:
        """Generate mock response for testing"""
        responses = {
            "hello": "Hello! I'm your gesture-based assistant. How can I help you today?",
            "help": "I can help you with photo capture, video recording, drawing, and more. Try saying 'capture photo' or 'start recording'.",
            "status": "All systems operational. Ready to assist with gestures and commands.",
            "default": "That's an interesting question. I'm designed to help with gesture-based interactions and commands."
        }
        
        query = prompt.lower()
        response = responses.get(query, responses["default"])
        
        return (response, len(response.split()))


class TextToSpeech:
    """Text-to-Speech service"""
    
    def __init__(self, settings: TTSSettings):
        self.settings = settings
        self.engine = None
        self.is_ready = False
        self.initialize()
    
    def initialize(self) -> bool:
        """Initialize TTS engine"""
        if not self.settings.enabled:
            return True
        
        try:
            if HAS_PYTTSX3:
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', self.settings.rate)
                self.engine.setProperty('volume', self.settings.volume)
                self.is_ready = True
                return True
            else:
                print("WARNING: pyttsx3 not installed, TTS disabled")
                return False
        except Exception as e:
            print(f"Error initializing TTS: {e}")
            return False
    
    def speak(self, text: str, save_to_file: Optional[str] = None) -> bool:
        """Convert text to speech"""
        if not self.is_ready or not self.settings.enabled:
            return False
        
        try:
            if save_to_file:
                self.engine.save_to_file(text, save_to_file)
            else:
                self.engine.say(text)
            
            self.engine.runAndWait()
            return True
        except Exception as e:
            print(f"Error in TTS: {e}")
            return False
    
    def stop(self) -> None:
        """Stop current speech"""
        if self.engine:
            try:
                self.engine.stop()
            except Exception as e:
                print(f"Error stopping TTS: {e}")


class SpeechRecognition:
    """Speech-to-Text service"""
    
    def __init__(self):
        self.recognizer = None
        self.is_ready = False
        self.initialize()
    
    def initialize(self) -> bool:
        """Initialize speech recognizer"""
        try:
            if HAS_SPEECH_RECOGNITION:
                self.recognizer = sr.Recognizer()
                self.is_ready = True
                return True
            else:
                print("WARNING: speech_recognition not installed")
                return False
        except Exception as e:
            print(f"Error initializing speech recognition: {e}")
            return False
    
    def recognize_speech_from_microphone(self, duration: float = 5.0) -> Optional[str]:
        """Recognize speech from microphone"""
        if not self.is_ready:
            return None
        
        try:
            with sr.Microphone() as source:
                print("Listening...")
                audio = self.recognizer.listen(source, timeout=duration)
            
            try:
                text = self.recognizer.recognize_google(audio)
                return text
            except sr.UnknownValueError:
                return None
            except sr.RequestError as e:
                print(f"Speech recognition error: {e}")
                return None
        except Exception as e:
            print(f"Error capturing audio: {e}")
            return None


class EnhancedVoiceAssistant(BaseModule):
    """
    Enhanced Voice Assistant with Multi-Model LLM Support
    
    Features:
    - Multi-model LLM support (Gemini, extensible to OpenAI, local models)
    - Conversation history and context management
    - Voice command recognition and execution
    - Response caching for performance
    - Text-to-speech integration
    - Speech-to-text support (optional)
    - Customizable command handlers
    - Gesture integration
    - Multi-turn conversation support
    """
    
    def __init__(self, voice_enabled: bool = True, output_dir: str = "album"):
        """Initialize enhanced voice assistant"""
        module_info = ModuleInfo(
            module_id='voice',
            name='Enhanced Voice Assistant',
            version='2.0',
            author='Gesture System',
            description='Multi-model LLM with context awareness and voice control',
            dependencies=['camera', 'canvas', 'gesture_engine'],
            config={}
        )
        super().__init__('voice', module_info)
        
        # LLM Configuration
        self.llm_settings = LLMSettings()
        self.llm_service = None
        
        # TTS Configuration
        self.tts_settings = TTSSettings(enabled=voice_enabled)
        self.tts = None
        
        # Speech Recognition
        self.speech_recognizer = SpeechRecognition() if voice_enabled else None
        
        # Conversation Management
        self.conversation_history = ConversationHistory(max_turns=50)
        self.response_cache = ResponseCache(max_size=100)
        self.context_memory = ContextMemory()
        
        # Command Handling
        self.command_mappings: Dict[str, VoiceCommandMapping] = {}
        self.custom_handlers: Dict[str, Callable] = {}
        
        # Output settings
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Statistics
        self.response_count = 0
        self.command_count = 0
        self.total_response_time = 0.0
        self.total_tokens_used = 0
        
        # State
        self.is_listening = False
        self.current_session = None
        self.last_response_time = 0
        
        # Thread management
        self.listener_thread = None
        self.listening_active = False
    
    def initialize(self) -> bool:
        """Initialize voice assistant"""
        try:
            # Initialize LLM service
            self.llm_service = LLMService(self.llm_settings)
            
            # Initialize TTS
            self.tts = TextToSpeech(self.tts_settings)
            
            # Register default commands
            self._register_default_commands()
            
            return True
        except Exception as e:
            print(f"Error initializing voice assistant: {e}")
            return False
    
    def process(self, frame: Any = None) -> Optional[Any]:
        """Main processing loop"""
        try:
            # Check if listening is active
            if self.is_listening and self.speech_recognizer and self.speech_recognizer.is_ready:
                # This would be non-blocking in actual implementation
                pass
            
            return None
        except Exception as e:
            print(f"Error in voice process: {e}")
            return None
    
    def handle_gesture(self, gesture_type: str, hand_position: Tuple[float, float],
                      hand_data: Optional[Dict] = None) -> None:
        """Handle gesture-triggered voice commands"""
        try:
            # Map gestures to voice commands
            gesture_to_command = {
                'wave': self.start_listening,
                'point': self.send_message,
                'pinch': self.toggle_recording_transcription,
            }
            
            handler = gesture_to_command.get(gesture_type)
            if handler:
                handler()
        except Exception as e:
            print(f"Error handling gesture {gesture_type}: {e}")
    
    def send_message(self, user_input: str) -> Optional[str]:
        """Send message and get response from LLM"""
        try:
            start_time = time.time()
            
            # Check cache first
            cached_response = self.response_cache.get(user_input)
            if cached_response:
                self.last_response_time = time.time() - start_time
                return cached_response
            
            # Get context
            context = self.context_memory
            context_string = self.conversation_history.get_context_string(count=3)
            
            # Create prompt with context
            full_prompt = self._build_prompt(user_input, context)
            
            # Generate response
            if self.llm_service and self.llm_service.is_ready:
                result = self.llm_service.generate_response(full_prompt, context_string)
                if result:
                    response, tokens = result
                else:
                    response = "I'm having trouble processing that. Please try again."
                    tokens = 0
            else:
                response = "LLM service not available. Please check configuration."
                tokens = 0
            
            response_time = time.time() - start_time
            
            # Cache response
            self.response_cache.set(user_input, response)
            
            # Create conversation turn
            turn = ConversationTurn(
                timestamp=datetime.now(),
                user_input=user_input,
                assistant_response=response,
                confidence=1.0,
                response_time=response_time,
                tokens_used=tokens,
                mode=ResponseMode.CONVERSATIONAL
            )
            
            # Add to history
            self.conversation_history.add_turn(turn)
            
            # Update statistics
            self.response_count += 1
            self.total_response_time += response_time
            self.total_tokens_used += tokens
            self.last_response_time = response_time
            
            # Emit event
            self.emit_event('response_generated', {
                'response': response,
                'response_time': response_time,
                'tokens_used': tokens,
                'timestamp': datetime.now().isoformat()
            })
            
            # Speak response if TTS enabled
            if self.tts and self.tts.is_ready:
                self.tts.speak(response)
            
            return response
        except Exception as e:
            print(f"Error sending message: {e}")
            return None
    
    def send_command(self, command: str) -> bool:
        """Process voice command"""
        try:
            # Match command against patterns
            for pattern_key, mapping in self.command_mappings.items():
                if re.match(mapping.command_pattern, command, re.IGNORECASE):
                    # Execute handler
                    if mapping.handler:
                        mapping.handler(command)
                    
                    self.command_count += 1
                    
                    self.emit_event('command_executed', {
                        'command': command,
                        'action': mapping.action,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    return True
            
            # No matching command found, try LLM
            response = self.send_message(command)
            return response is not None
        except Exception as e:
            print(f"Error processing command: {e}")
            return False
    
    def start_listening(self) -> None:
        """Start listening for voice input"""
        if self.is_listening:
            return
        
        self.is_listening = True
        self.listening_active = True
        
        self.emit_event('listening_started', {
            'timestamp': datetime.now().isoformat()
        })
        
        # Start listening in background thread
        self.listener_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.listener_thread.start()
    
    def stop_listening(self) -> None:
        """Stop listening for voice input"""
        self.is_listening = False
        self.listening_active = False
        
        self.emit_event('listening_stopped', {
            'timestamp': datetime.now().isoformat()
        })
    
    def toggle_recording_transcription(self) -> None:
        """Toggle speech recording and transcription"""
        if self.is_listening:
            self.stop_listening()
        else:
            self.start_listening()
    
    def register_command_handler(self, pattern: str, action: str, 
                                handler: Callable, description: str = "") -> None:
        """Register custom command handler"""
        mapping = VoiceCommandMapping(
            command_pattern=pattern,
            action=action,
            handler=handler,
            description=description
        )
        self.command_mappings[pattern] = mapping
    
    def set_user_context(self, user_name: str = None, topic: str = None, 
                        preferences: Dict = None, system_state: Dict = None) -> None:
        """Set conversation context"""
        if user_name:
            self.context_memory.user_name = user_name
        if topic:
            self.context_memory.session_topic = topic
        if preferences:
            self.context_memory.preferences.update(preferences)
        if system_state:
            self.context_memory.system_state.update(system_state)
    
    def update_system_state(self, state_dict: Dict[str, Any]) -> None:
        """Update system state for context"""
        self.context_memory.system_state.update(state_dict)
    
    def get_conversation_summary(self) -> str:
        """Get summary of conversation"""
        turns = self.conversation_history.get_recent_turns(10)
        summary = f"Conversation Summary ({len(turns)} turns):\n"
        summary += f"User: {self.context_memory.user_name}\n"
        summary += f"Topic: {self.context_memory.session_topic}\n\n"
        
        for i, turn in enumerate(turns, 1):
            summary += f"{i}. User: {turn.user_input[:50]}...\n"
            summary += f"   Assistant: {turn.assistant_response[:50]}...\n"
        
        return summary
    
    def save_session(self, session_name: Optional[str] = None) -> bool:
        """Save conversation session"""
        try:
            if session_name is None:
                session_name = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            session_dir = self.output_dir / f"session_{session_name}"
            session_dir.mkdir(exist_ok=True)
            
            # Save conversation history
            history_file = session_dir / "conversation.json"
            self.conversation_history.save_to_file(str(history_file))
            
            # Save context
            context_file = session_dir / "context.json"
            context_data = {
                'user_name': self.context_memory.user_name,
                'session_topic': self.context_memory.session_topic,
                'preferences': self.context_memory.preferences,
                'system_state': self.context_memory.system_state
            }
            with open(context_file, 'w') as f:
                json.dump(context_data, f, indent=2)
            
            # Save session info
            info_file = session_dir / "session_info.json"
            info_data = {
                'session_name': session_name,
                'created_at': datetime.now().isoformat(),
                'total_turns': self.conversation_history.get_size(),
                'total_responses': self.response_count,
                'total_commands': self.command_count,
                'average_response_time': self.total_response_time / max(self.response_count, 1)
            }
            with open(info_file, 'w') as f:
                json.dump(info_data, f, indent=2)
            
            self.emit_event('session_saved', {
                'session_name': session_name,
                'path': str(session_dir),
                'timestamp': datetime.now().isoformat()
            })
            
            return True
        except Exception as e:
            print(f"Error saving session: {e}")
            return False
    
    def load_session(self, session_name: str) -> bool:
        """Load conversation session"""
        try:
            session_dir = self.output_dir / f"session_{session_name}"
            
            if not session_dir.exists():
                return False
            
            # Load conversation history
            history_file = session_dir / "conversation.json"
            self.conversation_history.load_from_file(str(history_file))
            
            # Load context
            context_file = session_dir / "context.json"
            with open(context_file, 'r') as f:
                context_data = json.load(f)
            
            self.context_memory.user_name = context_data.get('user_name', 'User')
            self.context_memory.session_topic = context_data.get('session_topic', '')
            self.context_memory.preferences = context_data.get('preferences', {})
            self.context_memory.system_state = context_data.get('system_state', {})
            
            self.emit_event('session_loaded', {
                'session_name': session_name,
                'timestamp': datetime.now().isoformat()
            })
            
            return True
        except Exception as e:
            print(f"Error loading session: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get module statistics"""
        stats = {
            'responses_generated': self.response_count,
            'commands_executed': self.command_count,
            'conversation_turns': self.conversation_history.get_size(),
            'cache_size': self.response_cache.get_size(),
            'total_response_time': self.total_response_time,
            'average_response_time': self.total_response_time / max(self.response_count, 1),
            'total_tokens_used': self.total_tokens_used,
            'is_listening': self.is_listening,
            'llm_ready': self.llm_service.is_ready if self.llm_service else False,
            'tts_ready': self.tts.is_ready if self.tts else False
        }
        return stats
    
    def cleanup(self) -> None:
        """Clean up resources"""
        try:
            self.stop_listening()
            
            if self.tts:
                self.tts.stop()
            
            if self.conversation_history.get_size() > 0:
                self.save_session()
        except Exception as e:
            print(f"Error during cleanup: {e}")
    
    # Private methods
    
    def _register_default_commands(self) -> None:
        """Register default voice commands"""
        # Photo capture
        self.register_command_handler(
            r"(take|capture|shoot).*(photo|picture|screenshot)",
            "capture_photo",
            lambda cmd: self.emit_event('command_photo_capture', {}),
            "Take a photo"
        )
        
        # Video recording
        self.register_command_handler(
            r"(start|begin).*(recording|record|video)",
            "start_video",
            lambda cmd: self.emit_event('command_video_start', {}),
            "Start video recording"
        )
        
        self.register_command_handler(
            r"(stop|end).*(recording|record|video)",
            "stop_video",
            lambda cmd: self.emit_event('command_video_stop', {}),
            "Stop video recording"
        )
        
        # Drawing controls
        self.register_command_handler(
            r"(clear|erase).*(canvas|drawing|drawing board)",
            "clear_canvas",
            lambda cmd: self.emit_event('command_clear_canvas', {}),
            "Clear drawing canvas"
        )
        
        # Camera controls
        self.register_command_handler(
            r"(switch|change|next).*(camera|device)",
            "switch_camera",
            lambda cmd: self.emit_event('command_switch_camera', {}),
            "Switch to next camera"
        )
        
        # System controls
        self.register_command_handler(
            r"(show|display|get).*(status|stats|statistics)",
            "show_status",
            lambda cmd: self.emit_event('command_show_status', {}),
            "Show system status"
        )
    
    def _build_prompt(self, user_input: str, context: ContextMemory) -> str:
        """Build prompt with context for LLM"""
        prompt = f"""You are a helpful gesture-based AI assistant for the Hand Gesture Control system.

Current Context:
- User: {context.user_name}
- Session Topic: {context.session_topic if context.session_topic else 'General conversation'}
- System State: {json.dumps(context.system_state, indent=2)}

User Query: {user_input}

Please provide a helpful, concise response that considers the context above."""
        
        return prompt
    
    def _listen_loop(self) -> None:
        """Background listening loop"""
        while self.listening_active:
            try:
                if self.speech_recognizer and self.speech_recognizer.is_ready:
                    text = self.speech_recognizer.recognize_speech_from_microphone(duration=5.0)
                    
                    if text:
                        print(f"Recognized: {text}")
                        self.send_command(text)
                
                time.sleep(0.1)
            except Exception as e:
                print(f"Error in listening loop: {e}")
                time.sleep(1)
