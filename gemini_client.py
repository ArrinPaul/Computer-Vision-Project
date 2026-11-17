"""Single shared Gemini client for the whole app.

Both the voice assistant (llm_service.py) and the canvas drawing analyzer
(ai_drawing_analyzer.py) go through here, so the API key, SDK and model name
are configured in exactly one place.

Configuration (environment or .env):
    GEMINI_API_KEY   required
    GEMINI_MODEL     optional, defaults to DEFAULT_MODEL
"""

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "gemini-2.5-flash"
REQUEST_TIMEOUT_MS = 15000  # a hung request must not hang the voice assistant

_client = None
_client_lock = threading.Lock()


def get_model_name() -> str:
    return os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL


def get_client():
    """Return the shared google-genai client, or None if it is unavailable
    (no API key, or the google-genai package is not installed)."""
    global _client
    if _client is not None:
        return _client

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    with _client_lock:
        if _client is None:
            try:
                from google import genai
                from google.genai import types

                _client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
                )
            except Exception as e:  # ImportError, bad key format, etc.
                print(f"Failed to initialize Gemini client: {e}")
                return None
    return _client


def is_available() -> bool:
    return get_client() is not None


def generate_text(contents) -> str:
    """Send `contents` (a string, or a list mixing strings and PIL images)
    to the configured model and return the stripped reply text ('' if empty).
    Raises on API errors so callers can map them to user-facing messages."""
    client = get_client()
    if client is None:
        raise RuntimeError("Gemini client is not available")
    response = client.models.generate_content(
        model=get_model_name(), contents=contents
    )
    return (response.text or "").strip()


# ---------------------------------------------------------------- tool calling

@dataclass
class ToolReply:
    """What the model answered: spoken text, and/or tool calls it wants made.
    Calls are untrusted model output and must be validated before use."""
    text: str = ""
    calls: List[Tuple[str, Dict[str, Any]]] = field(default_factory=list)


def build_tool(specs: Sequence[dict]):
    """Turn plain tool specs into a google-genai Tool (declarations only, so
    the SDK never runs anything by itself)."""
    from google.genai import types

    declarations = []
    for spec in specs:
        properties = {}
        for pname, p in spec.get("params", {}).items():
            kwargs = {"type": types.Type[p["type"].upper()], "description": p.get("description", "")}
            if "enum" in p:
                kwargs["enum"] = list(p["enum"])
            properties[pname] = types.Schema(**kwargs)
        schema = None
        if properties:
            schema = types.Schema(type=types.Type.OBJECT, properties=properties,
                                  required=list(spec.get("required", [])))
        declarations.append(types.FunctionDeclaration(
            name=spec["name"], description=spec["description"], parameters=schema))
    return types.Tool(function_declarations=declarations)


def _reply_from_response(response) -> ToolReply:
    """Extract text and function calls from a model response, tolerating the
    empty or blocked responses the API sometimes returns."""
    reply = ToolReply()
    candidates = getattr(response, "candidates", None) or []
    parts = []
    if candidates and getattr(candidates[0], "content", None) is not None:
        parts = getattr(candidates[0].content, "parts", None) or []
    texts = []
    for part in parts:
        text = getattr(part, "text", None)
        if text:
            texts.append(text)
        call = getattr(part, "function_call", None)
        if call is not None and getattr(call, "name", None):
            reply.calls.append((call.name, dict(getattr(call, "args", None) or {})))
    reply.text = " ".join(t.strip() for t in texts).strip()
    return reply


def generate_with_tools(contents, specs: Sequence[dict],
                        system_instruction: Optional[str] = None) -> ToolReply:
    """Ask the model, letting it answer in text or request calls to `specs`.
    Raises on API errors so callers can map them to user-facing messages."""
    client = get_client()
    if client is None:
        raise RuntimeError("Gemini client is not available")
    from google.genai import types

    config = types.GenerateContentConfig(
        tools=[build_tool(specs)],
        system_instruction=system_instruction,
        temperature=0.2,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    response = client.models.generate_content(
        model=get_model_name(), contents=contents, config=config)
    return _reply_from_response(response)
