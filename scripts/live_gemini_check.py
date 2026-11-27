"""Manual QA script for live Gemini tool-calling verification.

Run manually with:
    py -3.14 scripts/live_gemini_check.py

Prerequisites:
    A valid GEMINI_API_KEY in .env
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voice.gemini_client import get_model_name, is_available
from voice.llm_service import LLMService
from voice.voice_bridge import BRIDGE_TOOL_SPECS, validate_bridge_command
from voice.voice_tools import ToolExecutor, validate_call


class FakeMedia:
    def run(self, action):
        print(f"    [FakeMedia] Action executed: {action}")
        return action

    def volume(self):
        return 50

    def set_volume(self, pct):
        print(f"    [FakeMedia] Volume set to: {pct}%")
        return pct


class FakeSystem:
    def open_application(self, name):
        print(f"    [FakeSystem] Open app: {name}")
        return True


def main():
    print("=" * 60)
    print("Live Gemini Tool Calling & Bridge Verification")
    print("=" * 60)

    if not is_available():
        print("[!] GEMINI_API_KEY is not configured or invalid in .env")
        print("    Add a valid key to .env: GEMINI_API_KEY=your_key_here")
        return 1

    model = get_model_name()
    print(f"[*] Connected. Model: {model}\n")

    llm = LLMService()
    executor = ToolExecutor(FakeMedia(), FakeSystem(), open_url=lambda u: print(f"    [FakeURL] {u}"))

    test_phrases = [
        ("turn the volume down a bit", "tool: change_volume(down)"),
        ("skip this song", "tool: media_control(next_track)"),
        ("what is the capital of France", "text answer (Paris)"),
        ("open calculator", "tool: open_application(calculator) requiring confirm"),
        ("close notepad", "text refusal (close not available)"),
    ]

    print("--- 1. Testing Assistant Phrases ---")
    for phrase, expected in test_phrases:
        print(f"\nPhrase: '{phrase}' (Expected: {expected})")
        t0 = time.time()
        try:
            reply = llm.interpret(phrase)
            elapsed = time.time() - t0
            print(f"  Latency: {elapsed:.2f}s")
            print(f"  Spoken response: '{reply.spoken_text}'")
            print(f"  Needs confirm: {reply.needs_confirm}")
            print(f"  Tool calls: {len(reply.tool_calls)}")
            for call in reply.tool_calls:
                val = validate_call(call)
                print(f"    -> Validated call: {val.name}({val.args})")
                res = executor.execute(val)
                print(f"    -> Result: '{res}'")
        except Exception as e:
            print(f"  [ERROR] {e}")

    print("\n--- 2. Testing Voice Bridge Fallback ---")
    bridge_phrase = "paint with blue color"
    print(f"Phrase: '{bridge_phrase}' (Expected: app_command(canvas_color: blue))")
    t0 = time.time()
    try:
        from voice.gemini_client import generate_with_tools
        system_instruction = "Map user's voice to an app_command call."
        reply = generate_with_tools(bridge_phrase, specs=BRIDGE_TOOL_SPECS, system_instruction=system_instruction)
        elapsed = time.time() - t0
        print(f"  Latency: {elapsed:.2f}s")
        for call in reply.calls:
            print(f"  Tool call: {call.name}({call.args})")
            cmd = validate_bridge_command(call.args)
            if cmd:
                print(f"  -> Validated AppCommand: {cmd.name}({cmd.args})")
    except Exception as e:
        print(f"  [ERROR] {e}")

    print("\nVerification check complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
