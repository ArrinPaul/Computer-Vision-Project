"""Gemini for the voice assistant: answers questions and, through tool calling,
turns natural phrases into safe actions (see voice_tools.py for the tools)."""

import time

from voice import gemini_client
from dotenv import load_dotenv
from voice.gemini_client import ToolReply
from voice.voice_tools import SYSTEM_INSTRUCTION, TOOL_SPECS

load_dotenv()

UNAVAILABLE = ("I'm sorry, the AI service is not available right now. "
               "Please check your internet connection and API configuration.")
CACHE_SECONDS = 60


def friendly_error(error: Exception) -> str:
    """A spoken sentence for an API failure."""
    text = str(error).lower()
    if "quota" in text or "rate limit" in text or "429" in text:
        return "I'm getting too many requests. Please try again in a moment."
    if "api key" in text or "authentication" in text or "permission" in text or "401" in text or "403" in text:
        return "Authentication error. Please check your Gemini API key configuration."
    if "blocked" in text or "safety" in text:
        return "I cannot process that request due to safety filters. Please try rephrasing your question."
    if "timed out" in text or "timeout" in text or "deadline" in text:
        return "The AI service took too long to answer. Please try again."
    print(f"Gemini API error: {error}")
    return "I'm having trouble connecting to the AI service. Please try again later."


class LLMService:
    def __init__(self):
        self.last_used = 0.0
        self.last_query = ""
        self.last_text = ""
        self.enabled = False

        self._initialize_client()

    @property
    def model(self):
        """Kept for callers that test `llm.model`; the real client is shared."""
        return gemini_client.get_client()

    def _initialize_client(self):
        """Check that the shared Gemini client is usable."""
        if gemini_client.is_available():
            self.enabled = True
            print(f"Gemini client initialized successfully ({gemini_client.get_model_name()})")
        else:
            print("Gemini unavailable: set GEMINI_API_KEY in your .env file and install google-genai")
            self.enabled = False

    def interpret(self, utterance: str) -> ToolReply:
        """Ask Gemini what to do with `utterance`: a text answer, tool calls, or
        both. Never raises: failures come back as a spoken-text reply."""
        if not self.enabled:
            return ToolReply(text=UNAVAILABLE)

        # A repeated question is answered from cache; actions are never cached,
        # because saying "next track" twice must skip twice.
        if utterance == self.last_query and self.last_text and time.time() - self.last_used < CACHE_SECONDS:
            return ToolReply(text=self.last_text)

        try:
            reply = gemini_client.generate_with_tools(utterance, TOOL_SPECS, SYSTEM_INSTRUCTION)
        except Exception as e:
            return ToolReply(text=friendly_error(e))

        if reply.text and not reply.calls:
            self.last_query, self.last_text, self.last_used = utterance, reply.text, time.time()
        else:
            self.last_query, self.last_text = "", ""
        return reply
