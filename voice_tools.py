"""Gemini tool calling for the voice assistant.

When a spoken phrase is not one of the exact built-in commands ("turn it up a
bit", "skip this song", "look up pasta recipes"), Gemini may answer in text or
ask for one of the tools below. Its output is treated as untrusted:

  * only the tools in TOOL_SPECS exist; anything else is refused
  * every argument is validated and limited (enums, ranges, lengths, characters)
  * opening an application always needs a spoken "confirm" first
  * closing programs, typing, locking and shutting down are NOT available here
    (they remain exact-phrase commands that ask for confirmation themselves)
"""

import re
import urllib.parse
import webbrowser
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

# ---------------------------------------------------------------- the tools

TOOL_SPECS: List[dict] = [
    {
        "name": "media_control",
        "description": "Play or pause the music or video, skip to the next or previous track, or mute the sound.",
        "params": {"action": {"type": "string", "enum": ["play_pause", "next_track", "prev_track", "mute"],
                              "description": "What to do."}},
        "required": ["action"],
    },
    {
        "name": "change_volume",
        "description": "Make the volume louder or quieter by a relative amount.",
        "params": {
            "direction": {"type": "string", "enum": ["up", "down"], "description": "Louder or quieter."},
            "amount": {"type": "integer",
                       "description": "Percentage points, 1 to 50. Use 5 for 'a bit', 10 by default, 25 for 'a lot'."},
        },
        "required": ["direction"],
        "limits": {"amount": (1, 50)},
    },
    {
        "name": "set_volume",
        "description": "Set the volume to an exact percentage.",
        "params": {"percent": {"type": "integer", "description": "0 to 100."}},
        "required": ["percent"],
        "limits": {"percent": (0, 100)},
    },
    {
        "name": "take_screenshot",
        "description": "Take a screenshot of the screen.",
        "params": {},
        "required": [],
    },
    {
        "name": "web_search",
        "description": "Search the web in the browser for the given text.",
        "params": {"query": {"type": "string", "description": "What to search for."}},
        "required": ["query"],
        "maxlen": {"query": 200},
    },
    {
        "name": "open_application",
        "description": "Open an application by its common name, for example notepad or calculator.",
        "params": {"name": {"type": "string", "description": "The application name."}},
        "required": ["name"],
        "maxlen": {"name": 40},
    },
]

SYSTEM_INSTRUCTION = (
    "You are a voice assistant on a Windows PC. When the user asks for something one of your tools can do, "
    "call that tool. For questions and conversation, answer in one or two short spoken sentences with no "
    "markdown or lists. You can only do what the tools allow: if asked for anything else (closing programs, "
    "typing, locking the computer, shutting down), say briefly that you can't do that by tool and suggest "
    "the exact spoken command instead. Do not call a tool unless the user asked for that action."
)

SPEC_BY_NAME = {s["name"]: s for s in TOOL_SPECS}

APP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$")
# Programs that give a shell or change the system; never opened on Gemini's say-so.
DENIED_APPS = {
    "cmd", "powershell", "pwsh", "wscript", "cscript", "mshta", "regedit", "reg", "wsl", "bash",
    "diskpart", "format", "taskkill", "net", "sc", "schtasks", "msiexec", "rundll32", "bitsadmin",
    "certutil", "curl", "wget", "python", "node",
}


class ToolError(ValueError):
    """A refused tool call. The message is safe to speak aloud."""


@dataclass
class Call:
    name: str
    args: Dict[str, Any]


# ---------------------------------------------------------------- validation

def _as_int(value, lo: int, hi: int, label: str) -> int:
    if isinstance(value, bool):
        raise ToolError(f"I didn't understand the {label}.")
    if isinstance(value, str) and re.fullmatch(r"-?\d{1,4}", value.strip()):
        value = int(value)
    if isinstance(value, float) and value == value and abs(value) < 1e6:
        value = int(round(value))
    if not isinstance(value, int):
        raise ToolError(f"I didn't understand the {label}.")
    return max(lo, min(hi, value))


def validate_call(name: Any, args: Any) -> Call:
    """Check a model-requested call against its spec; returns a clean Call or
    raises ToolError. Unknown tools, unknown arguments and bad values never pass."""
    if not isinstance(name, str) or name not in SPEC_BY_NAME:
        raise ToolError("I can't do that.")
    spec = SPEC_BY_NAME[name]
    if args is None:
        args = {}
    if not isinstance(args, dict):
        raise ToolError("I didn't understand that request.")

    clean: Dict[str, Any] = {}
    for pname, p in spec["params"].items():
        if pname not in args:
            if pname in spec["required"]:
                raise ToolError("I need a bit more detail for that.")
            continue
        value = args[pname]
        if "enum" in p:
            if value not in p["enum"]:
                raise ToolError("I can't do that.")
            clean[pname] = value
        elif p["type"] == "integer":
            lo, hi = spec.get("limits", {}).get(pname, (-1000, 1000))
            clean[pname] = _as_int(value, lo, hi, pname)
        elif p["type"] == "string":
            if not isinstance(value, str):
                raise ToolError(f"I didn't understand the {pname}.")
            # control characters become spaces, so two lines do not merge into one word
            text = " ".join("".join(ch if ch.isprintable() else " " for ch in value).split())
            if not text or len(text) > spec.get("maxlen", {}).get(pname, 200):
                raise ToolError(f"I didn't understand the {pname}.")
            clean[pname] = text

    if name == "open_application":
        app = clean["name"]
        stem = app.lower()
        for suffix in (".exe", ".com", ".bat", ".cmd", ".lnk"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
        if not APP_NAME_RE.match(app) or stem in DENIED_APPS:
            raise ToolError("I can't open that.")
    return Call(name, clean)


# ---------------------------------------------------------------- execution

class ToolExecutor:
    def __init__(self, media, system, confirm: Callable[[str, Callable[[], str]], str],
                 open_url: Callable[[str], Any] = webbrowser.open):
        """media:   object with run(action), nudge_volume(delta), set_volume(percent)
        system:  object with open_application(name)  (None = unavailable)
        confirm: asks the user to say "confirm"; returns the question to speak
        open_url: opens a web address (injectable for tests)"""
        self.media = media
        self.system = system
        self.confirm = confirm
        self.open_url = open_url
        self.asked_confirmation = False

    def execute(self, call: Call) -> str:
        """Run a validated call; returns what to say. Never raises."""
        try:
            handler = getattr(self, f"_do_{call.name}")
            return handler(call.args) or ""
        except Exception as e:
            return f"Sorry, that didn't work: {e}"

    def _do_media_control(self, a) -> str:
        return self.media.run(a["action"])

    def _do_change_volume(self, a) -> str:
        amount = a.get("amount", 10)
        return self.media.nudge_volume(amount if a["direction"] == "up" else -amount)

    def _do_set_volume(self, a) -> str:
        done = self.media.set_volume(a["percent"])
        return f"Volume set to {done}%" if done is not None else "Volume control is not available"

    def _do_take_screenshot(self, a) -> str:
        return self.media.run("screenshot")

    def _do_web_search(self, a) -> str:
        query = a["query"]
        self.open_url("https://www.google.com/search?q=" + urllib.parse.quote_plus(query))
        return f"Searching Google for {query}"

    def _do_open_application(self, a) -> str:
        if self.system is None:
            return "I can't open applications on this machine"
        name = a["name"].lower()
        self.asked_confirmation = True
        return self.confirm(f"open {name}", lambda: self.system.open_application(name))


# ---------------------------------------------------------------- orchestration

MAX_CALLS = 3


class CommandInterpreter:
    """Gemini turns a phrase into tool calls (or a text answer); this validates
    and runs them. `llm.interpret(text)` must return a gemini_client.ToolReply."""

    def __init__(self, llm, executor: ToolExecutor):
        self.llm = llm
        self.executor = executor

    def interpret(self, utterance: str) -> str:
        try:
            reply = self.llm.interpret(utterance)
        except Exception:
            return "I'm having trouble understanding that right now."
        if not reply.calls:
            return reply.text or "I'm not sure how to help with that."

        self.executor.asked_confirmation = False
        spoken: List[str] = []
        for name, args in reply.calls[:MAX_CALLS]:
            try:
                call = validate_call(name, args)
            except ToolError as e:
                spoken.append(str(e))
                continue
            result = self.executor.execute(call)
            if result:
                spoken.append(result)
            if self.executor.asked_confirmation:
                break  # only one question at a time
        return " ".join(spoken) or reply.text or "Done."
