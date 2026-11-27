import cv2
import threading
import speech_recognition as sr
import time
import numpy as np
from utils import load_icon, overlay_image, is_point_in_rect
from voice.llm_service import LLMService
from modes.media_actions import MediaActions
from voice.voice_tools import CommandInterpreter, ToolExecutor
from gtts import gTTS
import queue
import tempfile
from core.system_controller import SystemController
import pygame
import os
import webbrowser
import logging
import json
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
from contextlib import contextmanager
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import subprocess
import sys

# Try to import Windows SAPI for fallback TTS
try:
    import pyttsx3

    SAPI_AVAILABLE = True
except ImportError:
    SAPI_AVAILABLE = False

# Suppress verbose comtypes debug logging globally
logging.getLogger("comtypes").setLevel(logging.WARNING)
logging.getLogger("comtypes._comobject").setLevel(logging.WARNING)
logging.getLogger("comtypes._vtbl").setLevel(logging.WARNING)
logging.getLogger("comtypes.client._managing").setLevel(logging.WARNING)
logging.getLogger("comtypes.client._generate").setLevel(logging.WARNING)
logging.getLogger("comtypes._post_coinit.unknwn").setLevel(logging.WARNING)


@dataclass
class VoiceAssistantConfig:
    """Configuration class for Voice Assistant"""

    speech_timeout: float = 5.0
    phrase_time_limit: float = 10.0
    hover_timeout: float = 1.5
    activation_radius: int = 100
    tts_language: str = "en"
    max_audio_queue: int = 10
    tts_cache_size: int = 50
    log_level: str = "INFO"
    retry_attempts: int = 3
    retry_delay: float = 1.0
    continuous_listening: bool = True  # Enable continuous listening mode
    listen_pause_duration: float = 2.0  # Pause between listening sessions
    prefer_sapi_tts: bool = True  # Prefer Windows SAPI over gTTS for better reliability
    enable_audio_feedback: bool = (
        True  # Enable audio responses (can be disabled for silent mode)
    )

    @classmethod
    def from_file(cls, config_path: str) -> "VoiceAssistantConfig":
        """Load configuration from JSON file"""
        try:
            with open(config_path, "r") as f:
                config_data = json.load(f)
            return cls(**config_data)
        except (FileNotFoundError, json.JSONDecodeError):
            return cls()  # Return default config


class Constants:
    """Application constants"""

    TTS_SPEED_WPS = 3  # words per second
    MIN_SPEECH_DURATION = 2  # minimum seconds for speech
    UI_COLORS = {
        "LISTENING": (255, 0, 0),  # Red in BGR
        "THINKING": (255, 255, 0),  # Yellow in BGR
        "SPEAKING": (0, 255, 0),  # Green in BGR
        "READY": (0, 255, 0),  # Green in BGR
        "ERROR": (0, 0, 255),  # Blue in BGR
    }
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.7
    FONT_THICKNESS = 2


class AudioManager:
    """Manages audio playback and TTS caching"""

    def __init__(self, config: VoiceAssistantConfig):
        self.config = config
        self.audio_queue = queue.Queue(maxsize=config.max_audio_queue)
        self.stop_audio = False
        self.audio_thread = None
        self.tts_cache: Dict[str, str] = {}
        self.temp_files: List[str] = []
        self.thread_pool = ThreadPoolExecutor(max_workers=3)
        self.logger = logging.getLogger(__name__)

        # Suppress comtypes debug logging before initializing SAPI
        logging.getLogger("comtypes._comobject").setLevel(logging.WARNING)
        logging.getLogger("comtypes._vtbl").setLevel(logging.WARNING)
        logging.getLogger("comtypes.client._managing").setLevel(logging.WARNING)
        logging.getLogger("comtypes.client._generate").setLevel(logging.WARNING)
        logging.getLogger("comtypes._post_coinit.unknwn").setLevel(logging.WARNING)
        logging.getLogger("comtypes").setLevel(logging.WARNING)

        # Initialize Windows SAPI TTS engine as fallback
        self.sapi_engine = None
        if SAPI_AVAILABLE:
            try:
                self.sapi_engine = pyttsx3.init()
                # Configure SAPI settings
                voices = self.sapi_engine.getProperty("voices")
                if voices:
                    # Try to find a female voice first, fallback to any voice
                    female_voice = None
                    for voice in voices:
                        if (
                            "female" in voice.name.lower()
                            or "zira" in voice.name.lower()
                        ):
                            female_voice = voice
                            break
                    if female_voice:
                        self.sapi_engine.setProperty("voice", female_voice.id)

                # Set speech rate and volume
                self.sapi_engine.setProperty("rate", 180)  # Speed of speech
                self.sapi_engine.setProperty("volume", 0.9)  # Volume level (0.0 to 1.0)
                self.logger.info("Windows SAPI TTS engine initialized successfully")
            except Exception as e:
                self.logger.warning(f"Failed to initialize Windows SAPI TTS: {e}")
                self.sapi_engine = None

        # Initialize pygame mixer
        try:
            pygame.mixer.init()
            self.logger.info("Pygame mixer initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize pygame mixer: {e}")

        self._start_audio_processor()

    def _start_audio_processor(self):
        """Start the audio processing thread"""

        def audio_processor():
            while not self.stop_audio:
                try:
                    audio_file = self.audio_queue.get(timeout=0.5)
                    if audio_file:
                        self._play_audio_file(audio_file)
                        self._cleanup_temp_file(audio_file)
                        self.audio_queue.task_done()
                except queue.Empty:
                    continue
                except Exception as e:
                    self.logger.error(f"Audio playback error: {e}")

        self.audio_thread = threading.Thread(target=audio_processor, daemon=True)
        self.audio_thread.start()

    def _play_audio_file(self, audio_file: str):
        """Play audio file using pygame mixer with fallbacks"""
        try:
            pygame.mixer.music.load(audio_file)
            pygame.mixer.music.play()

            # Wait for playback to complete
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)

            self.logger.debug(f"Successfully played audio file: {audio_file}")

        except Exception as e:
            self.logger.error(f"Failed to play audio file {audio_file}: {e}")
            # Fallback 1: try to play using Windows media player
            try:
                import subprocess

                subprocess.run(
                    ["start", "/min", "wmplayer.exe", f'"{audio_file}"'],
                    shell=True,
                    check=False,
                    timeout=10,
                )
                time.sleep(2)  # Give it time to play
                self.logger.info("Audio played using Windows Media Player fallback")
            except Exception as fallback_error:
                self.logger.error(
                    f"Windows Media Player fallback also failed: {fallback_error}"
                )
                # Fallback 2: try using system default audio player
                try:
                    import os

                    os.startfile(audio_file)
                    time.sleep(3)  # Give it time to play
                    self.logger.info("Audio played using system default player")
                except Exception as final_fallback_error:
                    self.logger.error(
                        f"All audio playback methods failed: {final_fallback_error}"
                    )

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for TTS text"""
        return hashlib.md5(f"{text}_{self.config.tts_language}".encode()).hexdigest()

    def _cleanup_temp_file(self, file_path: str):
        """Safely cleanup temporary file"""
        try:
            if file_path in self.temp_files:
                self.temp_files.remove(file_path)
            os.unlink(file_path)
        except FileNotFoundError:
            pass
        except Exception as e:
            self.logger.warning(f"Failed to cleanup temp file {file_path}: {e}")

    def _speak_with_sapi(self, text: str) -> bool:
        """Use Windows SAPI to speak text directly (fallback method)"""
        if not self.sapi_engine:
            return False

        try:
            self.logger.info(f"Using Windows SAPI to speak: {text}")
            self.sapi_engine.say(text)
            self.sapi_engine.runAndWait()
            return True
        except Exception as e:
            self.logger.error(f"Windows SAPI TTS failed: {e}")
            return False

    def generate_speech(self, text: str) -> Optional[str]:
        """Generate TTS audio file with caching and better error handling"""
        if not text:
            return None

        cache_key = self._get_cache_key(text)

        # Check cache first
        if cache_key in self.tts_cache and os.path.exists(self.tts_cache[cache_key]):
            return self.tts_cache[cache_key]

        try:
            # Create temp file
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as fp:
                temp_filename = fp.name

            # Generate speech with retry logic
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    tts = gTTS(text=text, lang=self.config.tts_language, slow=False)
                    tts.save(temp_filename)
                    break
                except Exception as e:
                    self.logger.warning(
                        f"TTS generation attempt {attempt + 1} failed: {e}"
                    )
                    if attempt == max_retries - 1:
                        raise e
                    time.sleep(1)  # Wait before retry

            # Verify file was created and has content
            if not os.path.exists(temp_filename) or os.path.getsize(temp_filename) == 0:
                raise Exception("Generated audio file is empty or doesn't exist")

            # Cache the result
            if len(self.tts_cache) >= self.config.tts_cache_size:
                # Remove oldest entry
                oldest_key = next(iter(self.tts_cache))
                old_file = self.tts_cache.pop(oldest_key)
                self._cleanup_temp_file(old_file)

            self.tts_cache[cache_key] = temp_filename
            self.temp_files.append(temp_filename)
            self.logger.debug(f"TTS audio generated successfully: {temp_filename}")
            return temp_filename

        except Exception as e:
            self.logger.error(f"TTS generation error: {e}")
            # Clean up failed temp file
            try:
                if "temp_filename" in locals() and os.path.exists(temp_filename):
                    os.unlink(temp_filename)
            except:
                pass
            return None

    def play_audio(self, audio_file: str):
        """Add audio file to playback queue"""
        try:
            self.audio_queue.put(audio_file, timeout=1.0)
        except queue.Full:
            self.logger.warning("Audio queue is full, skipping audio")

    def cleanup(self):
        """Cleanup resources"""
        self.stop_audio = True
        if self.audio_thread and self.audio_thread.is_alive():
            self.audio_thread.join(timeout=1.0)

        # Stop pygame mixer
        try:
            pygame.mixer.music.stop()
            pygame.mixer.quit()
        except Exception as e:
            self.logger.warning(f"Error stopping pygame mixer: {e}")

        # Stop SAPI engine
        try:
            if self.sapi_engine:
                self.sapi_engine.stop()
                self.sapi_engine = None
        except Exception as e:
            self.logger.warning(f"Error stopping SAPI engine: {e}")

        # Cleanup temp files
        for file_path in self.temp_files[:]:
            self._cleanup_temp_file(file_path)

        # Cleanup cache files
        for file_path in self.tts_cache.values():
            self._cleanup_temp_file(file_path)

        self.thread_pool.shutdown(wait=True)


class SpeechRecognizer:
    """Enhanced speech recognition with retry logic"""

    def __init__(self, config: VoiceAssistantConfig):
        self.config = config
        self.recognizer = sr.Recognizer()
        self.logger = logging.getLogger(__name__)
        self.mic = None
        try:
            self.mic = sr.Microphone()
        except (AttributeError, OSError, ImportError) as e:
            self.logger.warning(f"PyAudio microphone unavailable ({e}); trying sounddevice")
            try:
                from voice.mic_fallback import SoundDeviceMicrophone

                self.mic = SoundDeviceMicrophone()
                self.logger.info("Using sounddevice microphone fallback")
            except Exception as e2:
                self.logger.warning(
                    f"No microphone available ({e2}). Install PyAudio or `pip install sounddevice`."
                )
                self.mic = None
        if self.mic is not None:
            self._calibrate_microphone()

    def _calibrate_microphone(self):
        """Calibrate microphone for ambient noise"""
        try:
            with self.mic as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1)
                self.logger.info("Microphone calibrated for ambient noise")
        except Exception as e:
            self.logger.warning(f"Microphone calibration failed: {e}")

    def recognize_speech(self) -> Tuple[Optional[str], str]:
        """Recognize speech with retry logic and detailed error handling"""
        if self.mic is None:
            return None, "Microphone not available"
        for attempt in range(self.config.retry_attempts):
            try:
                with self.mic as source:
                    self.logger.debug(f"Listening attempt {attempt + 1}")
                    audio = self.recognizer.listen(
                        source,
                        timeout=self.config.speech_timeout,
                        phrase_time_limit=self.config.phrase_time_limit,
                    )

                    result = self.recognizer.recognize_google(audio)
                    self.logger.info(f"Speech recognized: {result}")
                    return result, "success"

            except sr.WaitTimeoutError:
                error_msg = "No speech detected within timeout"
                self.logger.warning(f"{error_msg} (attempt {attempt + 1})")
                if attempt == self.config.retry_attempts - 1:
                    return None, error_msg

            except sr.UnknownValueError:
                error_msg = "Could not understand speech"
                self.logger.warning(f"{error_msg} (attempt {attempt + 1})")
                if attempt == self.config.retry_attempts - 1:
                    return None, error_msg

            except sr.RequestError as e:
                error_msg = f"Speech service error: {e}"
                self.logger.error(f"{error_msg} (attempt {attempt + 1})")
                if attempt == self.config.retry_attempts - 1:
                    return None, error_msg

            # Wait before retry
            if attempt < self.config.retry_attempts - 1:
                time.sleep(self.config.retry_delay)

        return None, "Max retry attempts reached"


class CommandProcessor:
    """Process and validate commands"""

    def __init__(self, system_controller: SystemController):
        self.system = system_controller
        self.logger = logging.getLogger(__name__)

        # Spoken commands that need a spoken "confirm" before they run,
        # because a misheard word could lose work or type into the wrong window.
        self.confirmation_timeout = 15.0
        self._pending = None  # (description, action, expires_at)

    _YES = {"confirm", "yes", "yeah", "yep", "do it", "go ahead", "proceed"}
    _NO = {"cancel", "no", "nope", "stop", "never mind", "abort"}

    def _sanitize_input(self, command: str) -> str:
        """Sanitize user input"""
        # Remove potentially harmful characters
        sanitized = "".join(char for char in command if char.isprintable())
        return sanitized.strip()

    @staticmethod
    def _arg(command: str, *prefixes: str) -> Optional[str]:
        """If `command` is one of `prefixes` followed by whole-word arguments,
        return the argument text ('' when there is none); otherwise None.
        Matching is on whole words, so "reopen x" never matches "open"."""
        for prefix in prefixes:
            if command == prefix:
                return ""
            if command.startswith(prefix + " "):
                return command[len(prefix) + 1 :].strip()
        return None

    def request_confirmation(self, description: str, action) -> str:
        """Ask the user to say "confirm" before `action` runs; returns the question to speak."""
        return self._ask_confirmation(description, action)

    def _ask_confirmation(self, description: str, action) -> str:
        self._pending = (
            description,
            action,
            time.time() + self.confirmation_timeout,
        )
        return f"Do you want me to {description}? Say confirm or cancel."

    def _resolve_pending(self, command: str) -> Optional[str]:
        """Handle a yes/no reply to a pending confirmation, if one is waiting."""
        if not self._pending:
            return None
        description, action, expires_at = self._pending
        self._pending = None
        if time.time() > expires_at:
            return None  # expired: treat this utterance as a fresh command
        if command in self._YES:
            return action()
        if command in self._NO:
            return "Cancelled"
        return None  # unrelated speech cancels the request and runs normally

    def handle_system_command(self, command: str) -> Optional[str]:
        """Handle system commands (exact-word matching, confirmation for risky ones)"""
        cmd = self._sanitize_input(command).lower()
        if not cmd:
            return None

        try:
            pending_result = self._resolve_pending(cmd)
            if pending_result is not None:
                return pending_result
            return self._dispatch(cmd)
        except Exception as e:
            self.logger.error(f"System command error: {e}")
            return f"Error executing command: {str(e)}"

    def _dispatch(self, cmd: str) -> Optional[str]:
        # Web search
        query = self._arg(cmd, "search for", "google")
        if query:
            webbrowser.open(
                f"https://www.google.com/search?q={urllib.parse.quote_plus(query)}"
            )
            return f"Searching Google for {query}"

        # Application control
        app = self._arg(cmd, "open")
        if app:
            return self.system.open_application(app)
        app = self._arg(cmd, "close")
        if app:
            return self._ask_confirmation(
                f"close {app} without saving",
                lambda: self.system.close_application(app),
            )

        # Volume control
        if cmd in ("volume up", "louder"):
            return self.system.volume_up()
        if cmd in ("volume down", "quieter"):
            return self.system.volume_down()
        if cmd == "mute":
            return self.system.mute()
        level = self._arg(cmd, "set volume to")
        if level is not None:
            level = level.replace("%", "").replace("percent", "").strip()
            if level.isdigit() and 0 <= int(level) <= 100:
                return self.system.set_volume(int(level))
            return "Please specify a number between 0 and 100"

        # Media control
        if cmd in ("play", "pause", "play pause", "play/pause"):
            return self.system.hotkey("playpause")
        if cmd in ("next", "next track"):
            return self.system.hotkey("nexttrack")
        if cmd in ("previous", "previous track"):
            return self.system.hotkey("prevtrack")

        # Input control
        key = self._arg(cmd, "press")
        if key:
            return self.system.press_key(key)
        text = self._arg(cmd, "type")
        if text:
            return self._ask_confirmation(
                f"type {text}", lambda: self.system.type_text(text)
            )
        direction = self._arg(cmd, "move mouse")
        if direction:
            return self.system.mouse_move(direction)
        if cmd in ("click", "left click"):
            return self.system.click("left")
        if cmd == "right click":
            return self.system.click("right")
        if cmd in ("scroll up", "scroll down"):
            return self.system.scroll(cmd.split()[1])

        # System commands
        if cmd in ("screenshot", "take screenshot", "take a screenshot"):
            return self.system.take_screenshot()
        if cmd in ("lock", "lock pc", "lock the pc", "lock computer", "lock screen"):
            return self._ask_confirmation("lock the PC", self.system.lock_pc)

        return None


class VoiceAssistant:
    """Enhanced Voice Assistant with improved architecture"""

    def __init__(self, config_path: Optional[str] = None):
        # Initialize threading attributes first
        self.listen_thread = None

        # Load configuration
        self.config = (
            VoiceAssistantConfig.from_file(config_path)
            if config_path
            else VoiceAssistantConfig()
        )

        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)

        try:
            # Initialize components
            self.audio_manager = AudioManager(self.config)
            self.speech_recognizer = SpeechRecognizer(self.config)
            self.system = SystemController()
            self.command_processor = CommandProcessor(self.system)

            # Initialize LLM service with error handling
            self.interpreter = None
            try:
                self.llm_service = LLMService()
                if not self.llm_service.enabled:
                    self.logger.warning(
                        "LLM service is disabled - AI features will not be available. Simple fallback responses will be used."
                    )
                else:
                    self.logger.info("LLM service initialized successfully")
                    # Gemini may answer in text or call a small set of safe tools;
                    # opening an app goes through the same spoken-confirm gate.
                    self.interpreter = CommandInterpreter(
                        self.llm_service,
                        ToolExecutor(
                            media=MediaActions(controller=self.system),
                            system=self.system,
                            confirm=self.command_processor.request_confirmation,
                        ),
                    )
            except Exception as e:
                self.logger.error(f"Failed to initialize LLM service: {e}")
                self.llm_service = None

            # State management
            self.listening = False
            self.is_speaking = False
            self.thinking = False
            self.result = ""
            self.last_result_time = 0
            self.hover_start = None
            self.first_run = True
            self.continuous_listening_active = False
            self.continuous_listen_thread = None
            self.stop_continuous_listening = False

            # UI components
            self.mic_icon = load_icon("mic_icon.png")
            self.return_icon = load_icon("return_icon.png", (80, 80))

            self.logger.info("Voice Assistant initialized successfully")

        except Exception as e:
            self.logger.error(f"Voice Assistant initialization failed: {e}")
            # Ensure cleanup is safe even if initialization failed
            self.audio_manager = None
            raise

    def _setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=getattr(logging, self.config.log_level),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler("voice_assistant.log"),
                logging.StreamHandler(),
            ],
        )

        # Suppress verbose debug output from comtypes library (used by pyttsx3)
        logging.getLogger("comtypes._comobject").setLevel(logging.WARNING)
        logging.getLogger("comtypes._vtbl").setLevel(logging.WARNING)
        logging.getLogger("comtypes.client._managing").setLevel(logging.WARNING)
        logging.getLogger("comtypes.client._generate").setLevel(logging.WARNING)
        logging.getLogger("comtypes._post_coinit.unknwn").setLevel(logging.WARNING)
        logging.getLogger("comtypes").setLevel(logging.WARNING)

    @contextmanager
    def _state_manager(self, state_name: str):
        """Context manager for state transitions"""
        self.logger.debug(f"Entering state: {state_name}")
        setattr(self, state_name, True)
        try:
            yield
        finally:
            setattr(self, state_name, False)
            self.logger.debug(f"Exiting state: {state_name}")

    def speak(self, text: str):
        """Enhanced speak method with better error handling and fallbacks"""
        if not text or self.is_speaking:
            return

        # Check if audio feedback is enabled
        if not self.config.enable_audio_feedback:
            self.result = text
            return

        self.logger.info(f"Speaking: {text}")

        def tts_task():
            with self._state_manager("is_speaking"):
                try:
                    success = False

                    # Choose TTS method based on configuration
                    if self.config.prefer_sapi_tts and self.audio_manager.sapi_engine:
                        # Try Windows SAPI first
                        success = self.audio_manager._speak_with_sapi(text)
                        if not success:
                            # Fallback to gTTS
                            self.logger.warning("SAPI failed, trying gTTS fallback")
                            audio_file = self.audio_manager.generate_speech(text)
                            if audio_file:
                                self.audio_manager.play_audio(audio_file)
                                success = True
                    else:
                        # Try gTTS first (default behavior)
                        audio_file = self.audio_manager.generate_speech(text)
                        if audio_file:
                            self.audio_manager.play_audio(audio_file)
                            success = True
                        else:
                            # Fallback to Windows SAPI
                            self.logger.warning(
                                "gTTS failed, trying Windows SAPI fallback"
                            )
                            success = self.audio_manager._speak_with_sapi(text)

                    if success:
                        # Estimate speaking duration for gTTS
                        if not self.config.prefer_sapi_tts:
                            word_count = len(text.split())
                            duration = max(
                                Constants.MIN_SPEECH_DURATION,
                                word_count / Constants.TTS_SPEED_WPS,
                            )
                            time.sleep(duration)
                        else:
                            # For SAPI, add a small delay to ensure completion
                            time.sleep(0.5)
                    else:
                        # All TTS methods failed, at least show the text on screen
                        self.logger.error(
                            "All TTS methods failed, displaying text only"
                        )
                        self.result = f"[AUDIO FAILED] {text}"

                except Exception as e:
                    self.logger.error(f"TTS error: {e}")
                    # Final fallback: show text on screen
                    self.result = f"[AUDIO FAILED] {text}"
                finally:
                    self.thinking = False

        # Run TTS task in current thread if we're in listening context, otherwise use separate thread
        if self.listening:
            tts_task()
        else:
            threading.Thread(target=tts_task, daemon=True).start()

    def start_listening(self):
        """Enhanced listening with better state management"""
        if self.listening or self.is_speaking:
            return

        self.logger.info("Starting to listen")

        def listen_task():
            with self._state_manager("listening"):
                self.result = ""

                # Recognize speech
                recognized_text, error_message = (
                    self.speech_recognizer.recognize_speech()
                )

                if recognized_text:
                    self.result = recognized_text
                    self.last_result_time = time.time()
                    self.speak("Got it")

                    # Process command immediately after "Got it" is spoken
                    # Wait for "Got it" to finish, then process
                    time.sleep(1.0)  # Give time for "Got it" to be said
                    self._process_command()
                else:
                    self.result = error_message
                    if "timeout" in error_message.lower():
                        self.speak("I didn't hear anything, please try again")
                    elif "understand" in error_message.lower():
                        self.speak("I didn't understand that, could you repeat?")
                    else:
                        self.speak("I'm having trouble with the speech service")

        self.listen_thread = threading.Thread(target=listen_task, daemon=True)
        self.listen_thread.start()

    def start_continuous_listening(self):
        """Start continuous listening mode"""
        if self.continuous_listening_active or not self.config.continuous_listening:
            return

        self.continuous_listening_active = True
        self.stop_continuous_listening = False
        self.logger.info("Starting continuous listening mode")

        def continuous_listen_task():
            while (
                not self.stop_continuous_listening and self.continuous_listening_active
            ):
                try:
                    # Only listen if not currently speaking or processing
                    if (
                        not self.listening
                        and not self.is_speaking
                        and not self.thinking
                    ):
                        self.start_listening()

                        # Wait for current listening to complete
                        if self.listen_thread and self.listen_thread.is_alive():
                            self.listen_thread.join(
                                timeout=self.config.speech_timeout + 2
                            )

                    # Pause between listening sessions
                    time.sleep(self.config.listen_pause_duration)

                except Exception as e:
                    self.logger.error(f"Error in continuous listening: {e}")
                    time.sleep(self.config.listen_pause_duration)

        self.continuous_listen_thread = threading.Thread(
            target=continuous_listen_task, daemon=True
        )
        self.continuous_listen_thread.start()

    def stop_continuous_listening_mode(self):
        """Stop continuous listening mode"""
        if not self.continuous_listening_active:
            return

        self.logger.info("Stopping continuous listening mode")
        self.stop_continuous_listening = True
        self.continuous_listening_active = False

        if self.continuous_listen_thread and self.continuous_listen_thread.is_alive():
            self.continuous_listen_thread.join(timeout=2.0)

    def _process_command(self):
        """Enhanced command processing"""
        if not self.result:
            self.logger.warning("No command to process - result is empty")
            return

        command = self.result.lower()
        self.logger.info(f"Processing command: {command}")

        try:
            # Try system commands first
            system_response = self.command_processor.handle_system_command(command)
            if system_response:
                self.logger.info(f"System command executed: {system_response}")
                self.result = system_response
                self.speak(system_response)
                return

            # Handle time/date queries
            if "time" in command:
                time_str = time.strftime("%I:%M %p")
                self.result = f"Current time is {time_str}"
                self.logger.info(f"Time query answered: {self.result}")
                self.speak(self.result)
                return
            elif "date" in command:
                date_str = time.strftime("%B %d, %Y")
                self.result = f"Today is {date_str}"
                self.logger.info(f"Date query answered: {self.result}")
                self.speak(self.result)
                return

            # Handle LLM queries
            self.logger.info("Delegating to LLM query handler")
            self._handle_llm_query(command)

        except Exception as e:
            self.logger.error(f"Command processing error: {e}")
            error_msg = "I encountered an error processing your request"
            self.result = error_msg
            self.speak(error_msg)

    def _handle_llm_query(self, command: str):
        """Handle LLM queries in separate thread"""
        if not self.llm_service or not self.llm_service.enabled or self.interpreter is None:
            # Provide a simple fallback response instead of just an error
            fallback_response = self._get_fallback_response(command)
            self.result = fallback_response
            self.speak(fallback_response)
            return

        self.thinking = True
        self.result = "Processing your question..."
        self.speak("Let me think about that")

        def llm_task():
            try:
                response = self.interpreter.interpret(command)
                self.result = response
                self.speak(response)
            except Exception as e:
                self.logger.error(f"LLM error: {e}")
                # Provide fallback response instead of generic error
                fallback_response = self._get_fallback_response(command)
                self.result = fallback_response
                self.speak(fallback_response)
            finally:
                self.thinking = False

        threading.Thread(target=llm_task, daemon=True).start()

    def _get_fallback_response(self, command: str):
        """Provide simple fallback responses when LLM is not available"""
        command = command.lower()

        # Simple pattern matching for common queries
        if any(word in command for word in ["hello", "hi", "hey"]):
            return "Hello! How can I help you today?"
        elif any(word in command for word in ["how", "what", "why", "when", "where"]):
            return "How what? Please clarify your question."
        elif any(word in command for word in ["thank", "thanks"]):
            return "You're welcome!"
        elif any(word in command for word in ["weather"]):
            return (
                "I cannot check the weather right now. AI features are not available."
            )
        elif any(word in command for word in ["joke", "funny"]):
            return "I'd love to tell you a joke, but AI features are currently unavailable."
        else:
            return "I heard you, but I need AI features to be properly configured to understand complex requests."

    def _draw_status(
        self, img: np.ndarray, window_size: Tuple[int, int] = None
    ) -> np.ndarray:
        """Draw status information on image with dynamic sizing"""
        if window_size:
            width, height = window_size
        else:
            height, width = img.shape[:2]

        # Determine status and color
        if self.listening:
            status, color = "LISTENING...", Constants.UI_COLORS["LISTENING"]
        elif self.thinking:
            status, color = "THINKING...", Constants.UI_COLORS["THINKING"]
        elif self.is_speaking:
            status, color = "SPEAKING", Constants.UI_COLORS["SPEAKING"]
        else:
            status, color = "READY", Constants.UI_COLORS["READY"]

        # Dynamic font scaling
        font_scale = max(0.5, min(1.2, width / 1280))
        thickness = max(1, int(2 * font_scale))

        # Status background and text
        status_text = f"Status: {status}"
        text_size = cv2.getTextSize(status_text, Constants.FONT, font_scale, thickness)[
            0
        ]

        # Position status in top-right with margin
        margin = int(20 * font_scale)
        status_x = width - text_size[0] - margin
        status_y = int(40 * font_scale)

        # Draw background rectangle
        cv2.rectangle(
            img,
            (status_x - 10, status_y - 25),
            (status_x + text_size[0] + 10, status_y + 5),
            (0, 0, 0),
            -1,
        )
        cv2.rectangle(
            img,
            (status_x - 10, status_y - 25),
            (status_x + text_size[0] + 10, status_y + 5),
            color,
            2,
        )

        # Draw status text
        cv2.putText(
            img,
            status_text,
            (status_x, status_y),
            Constants.FONT,
            font_scale,
            color,
            thickness,
        )

        # Draw continuous listening indicator
        if self.config.continuous_listening and self.continuous_listening_active:
            cl_text = "Continuous Listening: ON"
            cl_size = cv2.getTextSize(cl_text, Constants.FONT, font_scale * 0.7, 1)[0]
            cl_x = width - cl_size[0] - margin
            cl_y = status_y + int(35 * font_scale)

            cv2.rectangle(
                img,
                (cl_x - 10, cl_y - 20),
                (cl_x + cl_size[0] + 10, cl_y + 5),
                (0, 50, 0),
                -1,
            )
            cv2.rectangle(
                img,
                (cl_x - 10, cl_y - 20),
                (cl_x + cl_size[0] + 10, cl_y + 5),
                Constants.UI_COLORS["READY"],
                1,
            )
            cv2.putText(
                img,
                cl_text,
                (cl_x, cl_y),
                Constants.FONT,
                font_scale * 0.7,
                Constants.UI_COLORS["READY"],
                1,
            )

        return img

    def _draw_listening_animation(
        self,
        img: np.ndarray,
        center_x: int,
        center_y: int,
        window_size: Tuple[int, int] = None,
    ) -> np.ndarray:
        """Draw animated circle during listening with dynamic sizing"""
        if not self.listening:
            return img

        if window_size:
            width, height = window_size
        else:
            height, width = img.shape[:2]

        # Scale animation based on window size
        scale_factor = min(width, height) / 720  # Based on default height

        # Animated pulsing circle with multiple rings
        base_radius = int(50 * scale_factor)
        pulse_amplitude = int(20 * scale_factor)
        pulse_frequency = 3

        current_time = time.time()

        # Multiple concentric circles for better effect
        for i in range(3):
            phase_offset = i * 0.5
            radius = base_radius + int(
                pulse_amplitude
                * abs(np.sin(current_time * pulse_frequency + phase_offset))
            )
            alpha = 1.0 - (i * 0.3)  # Fade outer circles

            color = tuple(int(c * alpha) for c in Constants.UI_COLORS["LISTENING"])
            thickness = max(1, int(3 * scale_factor) - i)

            cv2.circle(
                img,
                (center_x, center_y),
                radius + i * int(10 * scale_factor),
                color,
                thickness,
            )

        # Add inner filled circle
        inner_radius = int(15 * scale_factor)
        cv2.circle(
            img,
            (center_x, center_y),
            inner_radius,
            Constants.UI_COLORS["LISTENING"],
            -1,
        )
        cv2.circle(img, (center_x, center_y), inner_radius, (255, 255, 255), 2)

        return img

    def _draw_result_text(
        self, img: np.ndarray, center_y: int, window_size: Tuple[int, int] = None
    ) -> np.ndarray:
        """Draw wrapped result text with dynamic sizing"""
        if not self.result or self.listening:
            return img

        if window_size:
            width, height = window_size
        else:
            height, width = img.shape[:2]

        # Dynamic scaling
        font_scale = max(0.5, min(1.0, width / 1280))
        thickness = max(1, int(2 * font_scale))
        margin = int(40 * font_scale)

        # Enhanced text wrapping logic
        words = self.result.split(" ")
        lines = []
        current_line = ""
        max_width = width - (margin * 2)

        for word in words:
            test_line = current_line + word + " "
            text_size = cv2.getTextSize(
                test_line, Constants.FONT, font_scale, thickness
            )[0]

            if text_size[0] < max_width:
                current_line = test_line
            else:
                if current_line:
                    lines.append(current_line.strip())
                current_line = word + " "

        if current_line:
            lines.append(current_line.strip())

        # Calculate total text height
        line_height = int(35 * font_scale)
        total_height = len(lines) * line_height

        # Position text in lower portion with background
        start_y = max(
            center_y + int(120 * font_scale),
            height - total_height - int(60 * font_scale),
        )

        if lines:
            # Draw background panel for text
            panel_y = start_y - int(20 * font_scale)
            panel_height = total_height + int(40 * font_scale)

            # Gradient background
            overlay = img.copy()
            cv2.rectangle(
                overlay,
                (margin - 10, panel_y),
                (width - margin + 10, panel_y + panel_height),
                (30, 30, 30),
                -1,
            )
            cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)

            # Border
            cv2.rectangle(
                img,
                (margin - 10, panel_y),
                (width - margin + 10, panel_y + panel_height),
                Constants.UI_COLORS["READY"],
                2,
            )

        # Draw text lines
        y_pos = start_y
        for i, line in enumerate(lines):
            if y_pos < height - int(20 * font_scale):
                # Draw shadow
                cv2.putText(
                    img,
                    line,
                    (margin + 2, y_pos + 2),
                    Constants.FONT,
                    font_scale,
                    (0, 0, 0),
                    thickness,
                )
                # Draw main text
                cv2.putText(
                    img,
                    line,
                    (margin, y_pos),
                    Constants.FONT,
                    font_scale,
                    (255, 255, 255),
                    thickness,
                )
                y_pos += line_height

        return img

    def _process_gestures(
        self,
        img: np.ndarray,
        lm_list: List,
        center_x: int,
        center_y: int,
        window_size: Tuple[int, int] = None,
    ) -> bool:
        """Process hand gestures and return exit status with dynamic sizing"""
        should_exit = False

        if not lm_list:
            self.hover_start = None
            return should_exit

        if window_size:
            width, height = window_size
        else:
            height, width = img.shape[:2]

        # Scale activation radius based on window size
        scale_factor = min(width, height) / 720
        activation_radius = int(self.config.activation_radius * scale_factor)

        # Get finger tip position (index finger)
        index_tip = lm_list[8]
        # Convert normalized coordinates to pixel coordinates
        x, y = int(index_tip[1] * width), int(index_tip[2] * height)

        # Enhanced cursor with multiple layers
        cursor_size = max(8, int(15 * scale_factor))
        cv2.circle(img, (x, y), cursor_size + 5, (0, 0, 0), 2)  # Shadow
        cv2.circle(img, (x, y), cursor_size, Constants.UI_COLORS["READY"], 3)
        cv2.circle(img, (x, y), cursor_size - 5, (255, 255, 255), -1)
        cv2.circle(img, (x, y), cursor_size - 8, Constants.UI_COLORS["READY"], -1)

        # Dynamic return button size and position
        button_size = int(80 * scale_factor)
        margin = int(20 * scale_factor)
        return_rect = (margin, margin, margin + button_size, margin + button_size)

        # Check return button hover
        if is_point_in_rect(x, y, return_rect):
            # Draw hover effect
            cv2.rectangle(
                img,
                (return_rect[0] - 5, return_rect[1] - 5),
                (return_rect[2] + 5, return_rect[3] + 5),
                (0, 255, 255),
                3,
            )

            if self.hover_start is None:
                self.hover_start = time.time()
            elif time.time() - self.hover_start >= self.config.hover_timeout:
                should_exit = True
        else:
            # Check microphone activation (only if continuous listening is disabled)
            distance = ((x - center_x) ** 2 + (y - center_y) ** 2) ** 0.5
            if (
                distance < activation_radius
                and not self.listening
                and not self.is_speaking
                and not self.thinking
                and not self.config.continuous_listening
            ):
                # Draw activation zone
                cv2.circle(
                    img, (center_x, center_y), activation_radius, (0, 255, 255), 2
                )
                cv2.putText(
                    img,
                    "Release to activate",
                    (center_x - 80, center_y + activation_radius + 30),
                    Constants.FONT,
                    0.6,
                    (0, 255, 255),
                    2,
                )
                self.start_listening()

            # Reset hover timer when not hovering over return button
            if not is_point_in_rect(x, y, return_rect):
                self.hover_start = None

        return should_exit

    def run(
        self, img: np.ndarray, lm_list: List, window_size: Tuple[int, int] = None
    ) -> Tuple[np.ndarray, bool]:
        """Main method to run the voice assistant interface with dynamic sizing support"""
        should_exit = False

        try:
            # Get window dimensions
            if window_size:
                width, height = window_size
            else:
                height, width = img.shape[:2]

            # Resize image to match window size if needed
            if img.shape[1] != width or img.shape[0] != height:
                img = cv2.resize(img, (width, height))

            # Welcome message on first run
            if self.first_run:
                self.speak(
                    "Welcome to your enhanced personal assistant. How can I help you today?"
                )
                self.first_run = False

                # Start continuous listening if enabled
                if self.config.continuous_listening:
                    self.start_continuous_listening()

            # Calculate center coordinates based on current size
            center_x, center_y = width // 2, height // 2

            # Scale icon sizes based on window size
            scale_factor = min(width, height) / 720
            icon_size = (int(120 * scale_factor), int(120 * scale_factor))
            return_icon_size = (int(80 * scale_factor), int(80 * scale_factor))

            # Resize icons if needed
            mic_icon = (
                cv2.resize(self.mic_icon, icon_size)
                if self.mic_icon is not None
                else None
            )
            return_icon = (
                cv2.resize(self.return_icon, return_icon_size)
                if self.return_icon is not None
                else None
            )

            # Draw enhanced background
            self._draw_background(img, width, height)

            # Draw UI elements with dynamic positioning
            if mic_icon is not None:
                mic_x = center_x - icon_size[0] // 2
                mic_y = center_y - icon_size[1] // 2

                # Draw microphone background circle
                bg_radius = int(icon_size[0] * 0.7)
                cv2.circle(img, (center_x, center_y), bg_radius, (60, 60, 60), -1)
                cv2.circle(img, (center_x, center_y), bg_radius, (120, 120, 120), 3)

                img = overlay_image(img, mic_icon, mic_x, mic_y)

            if return_icon is not None:
                margin = int(20 * scale_factor)
                img = overlay_image(img, return_icon, margin, margin)

            # Draw status information
            img = self._draw_status(img, window_size)

            # Draw listening animation
            img = self._draw_listening_animation(img, center_x, center_y, window_size)

            # Draw result text
            img = self._draw_result_text(img, center_y, window_size)

            # Process hand gestures
            should_exit = self._process_gestures(
                img, lm_list, center_x, center_y, window_size
            )

            # Draw title
            self._draw_title(img, width, height, scale_factor)

        except Exception as e:
            self.logger.error(f"Error in main run loop: {e}")
            cv2.putText(
                img,
                "System Error - Check Logs",
                (50, 50),
                Constants.FONT,
                Constants.FONT_SCALE,
                Constants.UI_COLORS["ERROR"],
                Constants.FONT_THICKNESS,
            )

        return img, should_exit

    def _draw_background(self, img: np.ndarray, width: int, height: int):
        """Draw enhanced background with gradient effect"""
        # Create subtle gradient background
        overlay = img.copy()

        # Dark overlay
        cv2.rectangle(overlay, (0, 0), (width, height), (20, 20, 40), -1)
        cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)

        # Add subtle grid pattern
        grid_spacing = max(50, min(100, width // 20))
        for x in range(0, width, grid_spacing):
            cv2.line(img, (x, 0), (x, height), (40, 40, 60), 1)
        for y in range(0, height, grid_spacing):
            cv2.line(img, (0, y), (width, y), (40, 40, 60), 1)

    def _draw_title(
        self, img: np.ndarray, width: int, height: int, scale_factor: float
    ):
        """Draw title with dynamic scaling"""
        title = "AI Voice Assistant"
        font_scale = max(0.8, min(2.0, scale_factor))
        thickness = max(2, int(3 * scale_factor))

        # Get text size for centering
        text_size = cv2.getTextSize(
            title, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness
        )[0]
        text_x = (width - text_size[0]) // 2
        text_y = int(60 * scale_factor)

        # Draw title background
        cv2.rectangle(
            img,
            (text_x - 20, text_y - 35),
            (text_x + text_size[0] + 20, text_y + 10),
            (30, 30, 30),
            -1,
        )
        cv2.rectangle(
            img,
            (text_x - 20, text_y - 35),
            (text_x + text_size[0] + 20, text_y + 10),
            (100, 100, 100),
            2,
        )

        # Draw shadow
        cv2.putText(
            img,
            title,
            (text_x + 2, text_y + 2),
            cv2.FONT_HERSHEY_DUPLEX,
            font_scale,
            (0, 0, 0),
            thickness + 1,
        )
        # Draw main text
        cv2.putText(
            img,
            title,
            (text_x, text_y),
            cv2.FONT_HERSHEY_DUPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
        )

    def cleanup(self):
        """Cleanup resources and threads"""
        self.logger.info("Cleaning up Voice Assistant resources")

        # Stop continuous listening
        if (
            hasattr(self, "continuous_listening_active")
            and self.continuous_listening_active
        ):
            self.stop_continuous_listening_mode()

        # Stop audio processing
        if hasattr(self, "audio_manager") and self.audio_manager:
            self.audio_manager.cleanup()

        # Wait for listening thread to complete
        if (
            hasattr(self, "listen_thread")
            and self.listen_thread
            and self.listen_thread.is_alive()
        ):
            self.listen_thread.join(timeout=2.0)

        self.logger.info("Voice Assistant cleanup completed")

    def __del__(self):
        """Destructor to ensure cleanup"""
        self.cleanup()
