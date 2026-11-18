"""Voice-Gesture Bridge: gesture-initiated push-to-talk and screen-aware command dispatcher.

Combines hands and voice:
- Hold rock sign (HandPose.ROCK) for 0.6s or press 'V' to start push-to-talk (up to 6s)
- Dispatches recognized voice commands directly to the current screen
- Fallback to Gemini with bridge-specific app_command tool (isolated from PC-acting tools)
- Voice screen owns the microphone; listening is disabled while Voice screen is active
"""

import queue
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# Word-to-number mapping for pen sizes 1..50
_NUMBER_WORDS: Dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "twenty one": 21, "twenty two": 22, "twenty three": 23, "twenty four": 24, "twenty five": 25,
    "twenty six": 26, "twenty seven": 27, "twenty eight": 28, "twenty nine": 29, "thirty": 30,
    "thirty one": 31, "thirty two": 32, "thirty three": 33, "thirty four": 34, "thirty five": 35,
    "thirty six": 36, "thirty seven": 37, "thirty eight": 38, "thirty nine": 39, "forty": 40,
    "forty one": 41, "forty two": 42, "forty three": 43, "forty four": 44, "forty five": 45,
    "forty six": 46, "forty seven": 47, "forty eight": 48, "forty nine": 49, "fifty": 50,
}

VALID_COLORS = {"red", "green", "blue", "yellow", "white", "black"}
VALID_MODES = {"canvas", "camera", "media", "menu", "game", "air_mouse", "presenter", "gestures"}

COMMAND_SCREENS: Dict[str, List[str]] = {
    "go_to": ["any"],
    "back": ["any"],
    "help": ["any"],
    "canvas_undo": ["canvas"],
    "canvas_redo": ["canvas"],
    "canvas_clear": ["canvas"],
    "canvas_save": ["canvas"],
    "canvas_identify": ["canvas"],
    "canvas_color": ["canvas"],
    "canvas_size": ["canvas"],
    "camera_capture": ["camera"],
    "camera_continuous": ["camera"],
    "media_next": ["media"],
    "media_prev": ["media"],
    "media_play_pause": ["media"],
    "media_vol_up": ["media"],
    "media_vol_down": ["media"],
    "media_mute": ["media"],
    "gestures_record": ["gestures"],
}

# Isolated tool specs for Gemini in bridge mode (cannot invoke OS commands)
BRIDGE_TOOL_SPECS: List[dict] = [
    {
        "name": "app_command",
        "description": "Control navigation, canvas drawing, camera, or media player in the app.",
        "params": {
            "command": {
                "type": "string",
                "enum": [
                    "canvas_undo",
                    "canvas_redo",
                    "canvas_clear",
                    "canvas_save",
                    "canvas_identify",
                    "canvas_color",
                    "canvas_size",
                    "camera_capture",
                    "camera_continuous",
                    "media_next",
                    "media_prev",
                    "media_play_pause",
                    "media_vol_up",
                    "media_vol_down",
                    "media_mute",
                    "gestures_record",
                    "go_to",
                    "help",
                    "back",
                ],
                "description": "App action to perform.",
            },
            "color": {
                "type": "string",
                "enum": ["red", "green", "blue", "yellow", "white", "black"],
                "description": "Pen colour for canvas_color.",
            },
            "size": {
                "type": "integer",
                "description": "Absolute pen size 1 to 50 for canvas_size.",
            },
            "delta": {
                "type": "integer",
                "description": "Relative pen size change (-10 to +10) for canvas_size.",
            },
            "mode": {
                "type": "string",
                "enum": ["canvas", "camera", "media", "menu", "game", "air_mouse", "presenter", "gestures"],
                "description": "Target screen for go_to.",
            },
            "continuous_state": {
                "type": "string",
                "enum": ["on", "off", "toggle"],
                "description": "State for camera_continuous.",
            },
        },
        "required": ["command"],
    }
]


@dataclass
class AppCommand:
    name: str
    args: Dict[str, Any] = field(default_factory=dict)


def normalize_text(text: Optional[str]) -> str:
    """Lowercase, strip punctuation, collapse whitespace, drop conversational filler."""
    if not text:
        return ""
    t = text.lower().strip()
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    # Strip common filler prefixes
    fillers = [
        "hey jarvis", "jarvis", "please", "could you", "can you",
        "um", "uh", "would you", "go ahead and", "i want to"
    ]
    changed = True
    while changed:
        changed = False
        for f in fillers:
            if t.startswith(f + " "):
                t = t[len(f) + 1:].strip()
                changed = True
    return t


def parse_number(text: str) -> Optional[int]:
    """Parse integer from digits or word numbers up to 50."""
    t = text.strip()
    if t.isdigit():
        val = int(t)
        return val if 1 <= val <= 50 else None
    return _NUMBER_WORDS.get(t)


def parse_command(text: str, current_mode: str = "") -> Optional[AppCommand]:
    """Parse normalized speech text into an AppCommand based on grammar."""
    t = normalize_text(text)
    if not t:
        return None

    # Global / Navigation commands
    if t in ("help", "open help", "show help"):
        return AppCommand("help")
    if t in ("back", "go back", "exit", "menu", "return to menu"):
        if t in ("menu", "return to menu"):
            return AppCommand("go_to", {"mode": "menu"})
        return AppCommand("back")

    # Navigation ("go to ...", "open ...", "switch to ...")
    nav_match = re.match(r"^(?:go\s+to|open|switch\s+to|show)\s+(.+)$", t)
    target = nav_match.group(1).strip() if nav_match else t
    if target in ("canvas", "paint", "drawing"):
        return AppCommand("go_to", {"mode": "canvas"})
    if target in ("camera", "photo", "photos"):
        return AppCommand("go_to", {"mode": "camera"})
    if target in ("media", "music", "player"):
        return AppCommand("go_to", {"mode": "media"})
    if target in ("game", "drawing game", "pictionary"):
        return AppCommand("go_to", {"mode": "game"})
    if target in ("air mouse", "mouse"):
        return AppCommand("go_to", {"mode": "air_mouse"})
    if target in ("presenter", "slides", "presentation"):
        return AppCommand("go_to", {"mode": "presenter"})
    if target in ("my gestures", "gestures"):
        return AppCommand("go_to", {"mode": "gestures"})

    # Canvas commands
    if t in ("undo", "undo stroke", "revert"):
        return AppCommand("canvas_undo")
    if t in ("redo", "redo stroke"):
        return AppCommand("canvas_redo")
    if t in ("clear", "clear canvas", "erase all"):
        return AppCommand("canvas_clear")
    if t in ("save", "save drawing", "save canvas", "save image"):
        return AppCommand("canvas_save")
    if t in ("identify", "guess", "what did i draw", "recognize"):
        return AppCommand("canvas_identify")

    # Colors
    color_match = re.match(r"^(?:color\s+|pen\s+color\s+|switch\s+to\s+)?(red|green|blue|yellow|white|black)$", t)
    if color_match:
        return AppCommand("canvas_color", {"color": color_match.group(1)})

    # Pen sizes
    if t in ("bigger", "larger", "thicker", "increase size", "make it bigger"):
        return AppCommand("canvas_size", {"delta": 3})
    if t in ("smaller", "thinner", "decrease size", "make it smaller"):
        return AppCommand("canvas_size", {"delta": -3})

    size_match = re.match(r"^(?:pen\s+size|brush\s+size|size)\s+(.+)$", t)
    if size_match:
        num = parse_number(size_match.group(1))
        if num is not None:
            return AppCommand("canvas_size", {"size": num})

    # Camera commands
    if t in ("take a photo", "take photo", "capture", "shoot", "snap", "take picture"):
        return AppCommand("camera_capture")
    if t in ("continuous on", "start continuous", "turn on continuous"):
        return AppCommand("camera_continuous", {"state": "on"})
    if t in ("continuous off", "stop continuous", "turn off continuous"):
        return AppCommand("camera_continuous", {"state": "off"})
    if t in ("continuous", "toggle continuous"):
        return AppCommand("camera_continuous", {"state": "toggle"})

    # Media commands
    if t in ("next", "next track", "skip", "next song"):
        return AppCommand("media_next")
    if t in ("previous", "prev", "previous track", "previous song", "back track"):
        return AppCommand("media_prev")
    if t in ("play", "pause", "play pause", "stop", "toggle playback"):
        return AppCommand("media_play_pause")
    if t in ("volume up", "louder", "turn it up", "increase volume"):
        return AppCommand("media_vol_up")
    if t in ("volume down", "quieter", "turn it down", "decrease volume", "lower volume"):
        return AppCommand("media_vol_down")
    if t in ("mute", "unmute", "silence"):
        return AppCommand("media_mute")

    # Personal gestures
    if t in ("record", "record gesture", "record pose", "start recording"):
        return AppCommand("gestures_record")

    return None


def validate_bridge_command(args: Dict[str, Any]) -> Optional[AppCommand]:
    """Validate and sanitize arguments from Gemini's app_command tool call."""
    if not isinstance(args, dict):
        return None
    cmd = args.get("command")
    if cmd not in COMMAND_SCREENS:
        return None

    clean_args: Dict[str, Any] = {}
    if cmd == "canvas_color":
        col = str(args.get("color", "")).lower()
        if col not in VALID_COLORS:
            return None
        clean_args["color"] = col
    elif cmd == "canvas_size":
        if "size" in args and args["size"] is not None:
            try:
                s = int(args["size"])
                clean_args["size"] = max(1, min(50, s))
            except (ValueError, TypeError):
                return None
        elif "delta" in args and args["delta"] is not None:
            try:
                d = int(args["delta"])
                clean_args["delta"] = max(-10, min(10, d))
            except (ValueError, TypeError):
                return None
        else:
            return None
    elif cmd == "camera_continuous":
        st = str(args.get("continuous_state", "toggle")).lower()
        if st not in ("on", "off", "toggle"):
            st = "toggle"
        clean_args["state"] = st
    elif cmd == "go_to":
        m = str(args.get("mode", "")).lower()
        if m not in VALID_MODES:
            return None
        clean_args["mode"] = m

    return AppCommand(name=cmd, args=clean_args)


class VoiceBridge:
    """Manages push-to-talk speech recognition and command execution in a background thread."""

    def __init__(
        self,
        recognizer_factory: Optional[Callable[[], Any]] = None,
        listen_seconds: float = 6.0,
        gemini_fallback: Optional[Callable[[str, str], Optional[AppCommand]]] = None,
    ) -> None:
        self._recognizer_factory = recognizer_factory
        self._recognizer: Optional[Any] = None
        self._recognizer_attempted = False
        self.listen_seconds = float(listen_seconds)
        self.gemini_fallback = gemini_fallback

        self.available = True
        self.reason = ""
        self.listening = False

        self._listen_start = 0.0
        self._session_token = 0
        self._queue: queue.Queue[Tuple[int, Optional[str], str]] = queue.Queue()
        self._thread: Optional[threading.Thread] = None

    def _get_recognizer(self) -> Optional[Any]:
        if not self._recognizer_attempted:
            self._recognizer_attempted = True
            if self._recognizer_factory is not None:
                try:
                    self._recognizer = self._recognizer_factory()
                except Exception as e:
                    self.available = False
                    self.reason = f"Microphone init failed: {e}"
                    self._recognizer = None
            else:
                try:
                    from voice_assistant import SpeechRecognizer, VoiceAssistantConfig
                    cfg = VoiceAssistantConfig(speech_timeout=int(self.listen_seconds), phrase_time_limit=int(self.listen_seconds))
                    self._recognizer = SpeechRecognizer(cfg)
                except Exception as e:
                    self.available = False
                    self.reason = f"Microphone unavailable: {e}"
                    self._recognizer = None

        if self._recognizer is not None and getattr(self._recognizer, "mic", True) is None:
            self.available = False
            self.reason = "Microphone not available"
            return None
        return self._recognizer

    def start_listening(self, now: float, current_mode: str) -> Tuple[bool, str]:
        """Begin listening on a background thread. Returns (success, reason)."""
        if current_mode == "voice":
            return False, "Voice screen owns the microphone"
        if not self.available:
            return False, self.reason or "Microphone not available"
        if self.listening:
            return False, "Already listening"

        rec = self._get_recognizer()
        if rec is None or not self.available:
            return False, self.reason or "Microphone not available"

        self.listening = True
        self._listen_start = now
        self._session_token += 1
        token = self._session_token

        def _worker():
            try:
                text, status = rec.recognize_speech()
                self._queue.put((token, text, status))
            except Exception as e:
                self._queue.put((token, None, str(e)))

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
        return True, ""

    def poll(self, now: float) -> Optional[Tuple[Optional[str], str]]:
        """Poll for recognized text. Returns (text, status) or None if still listening/idle."""
        while not self._queue.empty():
            token, text, status = self._queue.get_nowait()
            if token == self._session_token and self.listening:
                self.listening = False
                return text, status

        if self.listening and (now - self._listen_start > self.listen_seconds + 3.0):
            # Timed out waiting for thread
            self.listening = False
            self._session_token += 1
            return None, "No speech detected within timeout"

        return None

    def cancel(self) -> None:
        """Cancel current listening session and discard in-flight results."""
        self.listening = False
        self._session_token += 1

    def close(self) -> None:
        """Clean up bridge state."""
        self.cancel()

    def gemini_parse(self, text: str, current_mode: str) -> Optional[AppCommand]:
        """Attempt to parse free-form text using Gemini with isolated bridge tools."""
        if self.gemini_fallback is not None:
            return self.gemini_fallback(text, current_mode)

        try:
            from gemini_client import generate_with_tools, is_available
            if not is_available():
                return None
            system_instruction = (
                "You control a desktop gesture-driven application. "
                f"The user is currently on the '{current_mode}' screen. "
                "Map the user's spoken words to an app_command call. "
                "If the request does not correspond to an app action, do not call app_command."
            )
            reply = generate_with_tools(
                contents=text,
                specs=BRIDGE_TOOL_SPECS,
                system_instruction=system_instruction,
            )
            for call in reply.calls:
                if call.name == "app_command":
                    cmd = validate_bridge_command(call.args)
                    if cmd:
                        return cmd
        except Exception as e:
            print(f"Gemini bridge error: {e}")
        return None

