"""Gemini tool calling: validation, execution, the confirm gate, orchestration,
the LLM service and the SDK glue. No network: Gemini is always a fake."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from voice import gemini_client
from voice import llm_service
from voice.gemini_client import ToolReply
from test_voice_commands import voice  # voice_assistant loaded with audio/UI stubbed
from voice.voice_tools import (SPEC_BY_NAME, TOOL_SPECS, Call, CommandInterpreter, ToolError,
                         ToolExecutor, validate_call)


class FakeMedia:
    def __init__(self):
        self.ran, self.nudges, self.sets, self.volume_result = [], [], [], 40

    def run(self, action):
        self.ran.append(action)
        return f"ran {action}"

    def nudge_volume(self, delta):
        self.nudges.append(delta)
        return f"nudged {delta}"

    def set_volume(self, percent):
        self.sets.append(percent)
        return self.volume_result


class FakeSystem:
    def __init__(self):
        self.opened = []

    def open_application(self, name):
        self.opened.append(name)
        return f"Opening {name}"


def make_executor():
    media, system = FakeMedia(), FakeSystem()
    processor = voice.CommandProcessor(system)
    urls = []
    executor = ToolExecutor(media, system, processor.request_confirmation, open_url=urls.append)
    return executor, media, system, processor, urls


class ValidationTests(unittest.TestCase):
    def test_the_tool_list_is_exactly_the_safe_set(self):
        self.assertEqual({s["name"] for s in TOOL_SPECS},
                         {"media_control", "change_volume", "set_volume", "take_screenshot",
                          "web_search", "open_application"})

    def test_valid_calls_pass(self):
        for action in ("play_pause", "next_track", "prev_track", "mute"):
            self.assertEqual(validate_call("media_control", {"action": action}).args, {"action": action})
        self.assertEqual(validate_call("take_screenshot", {}).args, {})
        self.assertEqual(validate_call("take_screenshot", None).args, {})

    def test_unknown_tools_are_refused(self):
        for name in ("close_application", "lock_pc", "shutdown", "type_text", "__import__", "", None, 5, ["a"]):
            with self.assertRaises(ToolError, msg=repr(name)):
                validate_call(name, {})

    def test_bad_enum_values_and_missing_arguments_are_refused(self):
        for args in ({"action": "format_disk"}, {"action": ""}, {"action": None}, {}, {"action": ["mute"]}):
            with self.assertRaises(ToolError, msg=repr(args)):
                validate_call("media_control", args)
        with self.assertRaises(ToolError):
            validate_call("media_control", "mute")  # args must be a dict

    def test_unknown_arguments_are_dropped_not_passed_on(self):
        call = validate_call("media_control", {"action": "mute", "shell": "rm -rf /", "x": 1})
        self.assertEqual(call.args, {"action": "mute"})

    def test_numbers_are_coerced_and_clamped(self):
        cv = lambda v: validate_call("change_volume", {"direction": "up", "amount": v}).args["amount"]
        self.assertEqual(cv(10.0), 10)
        self.assertEqual(cv("15"), 15)
        self.assertEqual(cv(500), 50)
        self.assertEqual(cv(0), 1)
        self.assertEqual(cv(-30), 1)
        sv = lambda v: validate_call("set_volume", {"percent": v}).args["percent"]
        self.assertEqual(sv(150), 100)
        self.assertEqual(sv(-5), 0)
        self.assertEqual(sv(37.6), 38)

    def test_non_numbers_are_refused(self):
        for bad in (True, None, "loud", [5], {"a": 1}, float("nan"), float("inf")):
            with self.assertRaises(ToolError, msg=repr(bad)):
                validate_call("set_volume", {"percent": bad})

    def test_optional_amount_may_be_omitted(self):
        self.assertEqual(validate_call("change_volume", {"direction": "down"}).args, {"direction": "down"})

    def test_strings_are_cleaned_and_limited(self):
        q = lambda v: validate_call("web_search", {"query": v}).args["query"]
        self.assertEqual(q("  pasta   recipes \n quick\x00 "), "pasta recipes quick")
        for bad in ("", "   ", "\n\t", "x" * 201, 5, None, ["a"]):
            with self.assertRaises(ToolError, msg=repr(bad)):
                validate_call("web_search", {"query": bad})
        self.assertEqual(len(q("x" * 200)), 200)

    def test_application_names_must_be_plain_and_not_a_shell(self):
        ok = lambda n: validate_call("open_application", {"name": n}).args["name"]
        self.assertEqual(ok("Notepad"), "Notepad")
        self.assertEqual(ok("visual studio code"), "visual studio code")
        self.assertEqual(ok("calc\x00"), "calc", "a null byte is cleaned away, leaving a plain name")
        refused = ["cmd", "CMD.EXE", "PowerShell", "powershell.exe", "pwsh", "python", "regedit", "wsl",
                   "C:\\Windows\\System32\\cmd.exe", "..\\..\\evil", "/bin/sh", "notepad; calc",
                   "notepad && del *", "a|b", "$(calc)", "`calc`", "x" * 41, "-rf", ".hidden"]
        for name in refused:
            with self.assertRaises(ToolError, msg=repr(name)):
                validate_call("open_application", {"name": name})


class ExecutorTests(unittest.TestCase):
    def setUp(self):
        self.ex, self.media, self.system, self.proc, self.urls = make_executor()

    def run_call(self, name, args):
        return self.ex.execute(validate_call(name, args))

    def test_media_and_screenshot(self):
        self.run_call("media_control", {"action": "next_track"})
        self.run_call("take_screenshot", {})
        self.assertEqual(self.media.ran, ["next_track", "screenshot"])

    def test_relative_volume(self):
        self.run_call("change_volume", {"direction": "up"})
        self.run_call("change_volume", {"direction": "down", "amount": 5})
        self.assertEqual(self.media.nudges, [10, -5])

    def test_set_volume_and_unavailable_volume(self):
        self.assertEqual(self.run_call("set_volume", {"percent": 40}), "Volume set to 40%")
        self.media.volume_result = None
        self.assertIn("not available", self.run_call("set_volume", {"percent": 40}))

    def test_web_search_encodes_the_query(self):
        self.run_call("web_search", {"query": "a&b=c d"})
        self.assertEqual(self.urls, ["https://www.google.com/search?q=a%26b%3Dc+d"])

    def test_opening_an_app_waits_for_a_spoken_confirm(self):
        reply = self.run_call("open_application", {"name": "Notepad"})
        self.assertIn("confirm", reply.lower())
        self.assertEqual(self.system.opened, [])
        self.assertTrue(self.ex.asked_confirmation)
        self.proc.handle_system_command("confirm")
        self.assertEqual(self.system.opened, ["notepad"])

    def test_cancel_or_unrelated_speech_does_not_open_it(self):
        self.run_call("open_application", {"name": "notepad"})
        self.proc.handle_system_command("cancel")
        self.proc.handle_system_command("confirm")
        self.assertEqual(self.system.opened, [])

    def test_execute_never_raises(self):
        self.media.run = mock.Mock(side_effect=RuntimeError("boom"))
        self.assertIn("didn't work", self.run_call("media_control", {"action": "mute"}))

    def test_no_system_means_no_app_opening(self):
        ex = ToolExecutor(self.media, None, self.proc.request_confirmation)
        self.assertIn("can't open", ex.execute(Call("open_application", {"name": "notepad"})))


class InterpreterTests(unittest.TestCase):
    def setUp(self):
        self.ex, self.media, self.system, self.proc, self.urls = make_executor()
        self.llm = mock.Mock()
        self.interp = CommandInterpreter(self.llm, self.ex)

    def say(self, reply):
        self.llm.interpret.return_value = reply
        return self.interp.interpret("whatever")

    def test_plain_answers_pass_through(self):
        self.assertEqual(self.say(ToolReply(text="Paris.")), "Paris.")

    def test_empty_replies_get_a_fallback(self):
        self.assertIn("not sure", self.say(ToolReply()))

    def test_tool_results_are_spoken_instead_of_the_models_chatter(self):
        out = self.say(ToolReply(text="Sure thing, skipping!", calls=[("media_control", {"action": "next_track"})]))
        self.assertEqual(out, "ran next_track")

    def test_at_most_three_calls_run_in_order(self):
        calls = [("media_control", {"action": a}) for a in ("mute", "next_track", "prev_track", "play_pause")]
        self.say(ToolReply(calls=calls))
        self.assertEqual(self.media.ran, ["mute", "next_track", "prev_track"])

    def test_an_invalid_call_is_refused_and_the_rest_still_run(self):
        out = self.say(ToolReply(calls=[("lock_pc", {}), ("media_control", {"action": "mute"})]))
        self.assertIn("can't do that", out)
        self.assertEqual(self.media.ran, ["mute"])

    def test_after_a_confirmation_question_nothing_else_runs(self):
        out = self.say(ToolReply(calls=[("open_application", {"name": "notepad"}),
                                        ("media_control", {"action": "mute"})]))
        self.assertIn("confirm", out.lower())
        self.assertEqual(self.media.ran, [])

    def test_a_failing_llm_gives_a_friendly_message(self):
        self.llm.interpret.side_effect = RuntimeError("down")
        self.assertIn("trouble", self.interp.interpret("x"))

    def test_each_utterance_resets_the_confirmation_flag(self):
        self.say(ToolReply(calls=[("open_application", {"name": "notepad"})]))
        self.say(ToolReply(calls=[("media_control", {"action": "mute"}), ("media_control", {"action": "next_track"})]))
        self.assertEqual(self.media.ran, ["mute", "next_track"])


class LLMServiceTests(unittest.TestCase):
    def make(self, enabled=True):
        with mock.patch.object(llm_service.gemini_client, "is_available", return_value=enabled):
            return llm_service.LLMService()

    def test_disabled_service_says_so(self):
        svc = self.make(False)
        self.assertEqual(svc.interpret("hi").text, llm_service.UNAVAILABLE)

    def test_text_answers_are_cached_for_a_minute(self):
        svc = self.make()
        with mock.patch.object(llm_service.gemini_client, "generate_with_tools",
                               return_value=ToolReply(text="Four.")) as gen:
            self.assertEqual(svc.interpret("what is two plus two").text, "Four.")
            self.assertEqual(svc.interpret("what is two plus two").text, "Four.")
            self.assertEqual(gen.call_count, 1)
            svc.interpret("something else")
            self.assertEqual(gen.call_count, 2)
            with mock.patch.object(llm_service.time, "time", return_value=svc.last_used + 61):
                svc.interpret("something else")
            self.assertEqual(gen.call_count, 3)

    def test_actions_are_never_cached(self):
        svc = self.make()
        # a realistic reply: Gemini often adds a friendly sentence next to the call
        reply = ToolReply(text="Sure, skipping.", calls=[("media_control", {"action": "next_track"})])
        with mock.patch.object(llm_service.gemini_client, "generate_with_tools", return_value=reply) as gen:
            svc.interpret("skip this song")
            svc.interpret("skip this song")
            self.assertEqual(gen.call_count, 2)

    def test_errors_become_friendly_sentences_and_never_raise(self):
        svc = self.make()
        cases = {"429 quota exceeded": "too many requests", "API key not valid": "Authentication",
                 "response was blocked": "safety", "request timed out": "too long", "weird": "trouble connecting"}
        for message, expected in cases.items():
            with mock.patch.object(llm_service.gemini_client, "generate_with_tools",
                                   side_effect=RuntimeError(message)):
                self.assertIn(expected, svc.interpret(f"q {message}").text, message)

    def test_the_tools_and_instruction_are_sent(self):
        svc = self.make()
        with mock.patch.object(llm_service.gemini_client, "generate_with_tools",
                               return_value=ToolReply(text="ok")) as gen:
            svc.interpret("hello")
        args = gen.call_args[0]
        self.assertEqual(args[0], "hello")
        self.assertIs(args[1], TOOL_SPECS)
        self.assertIn("voice assistant", args[2])


class GeminiGlueTests(unittest.TestCase):
    def test_tool_specs_build_real_sdk_declarations(self):
        tool = gemini_client.build_tool(TOOL_SPECS)
        decls = {d.name: d for d in tool.function_declarations}
        self.assertEqual(set(decls), set(SPEC_BY_NAME))
        media = decls["media_control"].parameters
        self.assertEqual(list(media.properties["action"].enum), ["play_pause", "next_track", "prev_track", "mute"])
        self.assertEqual(list(media.required), ["action"])
        self.assertIsNone(decls["take_screenshot"].parameters)
        self.assertEqual(decls["set_volume"].parameters.properties["percent"].type.name, "INTEGER")

    def part(self, text=None, call=None):
        fc = SimpleNamespace(name=call[0], args=call[1]) if call else None
        return SimpleNamespace(text=text, function_call=fc)

    def response(self, parts):
        return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts))])

    def test_response_parsing(self):
        reply = gemini_client._reply_from_response(self.response([
            self.part(text="Okay."), self.part(call=("media_control", {"action": "mute"})),
            self.part(call=("take_screenshot", None)), self.part(call=("", {"x": 1}))]))
        self.assertEqual(reply.text, "Okay.")
        self.assertEqual(reply.calls, [("media_control", {"action": "mute"}), ("take_screenshot", {})])

    def test_empty_and_blocked_responses_do_not_crash(self):
        for response in (SimpleNamespace(candidates=None), SimpleNamespace(candidates=[]),
                         SimpleNamespace(candidates=[SimpleNamespace(content=None)]),
                         SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=None))]),
                         self.response([])):
            reply = gemini_client._reply_from_response(response)
            self.assertEqual((reply.text, reply.calls), ("", []))

    def test_request_disables_automatic_calling_and_declares_the_tools(self):
        captured = {}

        class Models:
            def generate_content(self, model, contents, config):
                captured.update(model=model, contents=contents, config=config)
                return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(
                    parts=[SimpleNamespace(text="hi", function_call=None)]))])

        with mock.patch.object(gemini_client, "get_client", return_value=SimpleNamespace(models=Models())):
            reply = gemini_client.generate_with_tools("hello", TOOL_SPECS, "be brief")
        self.assertEqual(reply.text, "hi")
        cfg = captured["config"]
        self.assertTrue(cfg.automatic_function_calling.disable, "the SDK must never run tools by itself")
        self.assertEqual(len(cfg.tools[0].function_declarations), len(TOOL_SPECS))
        self.assertEqual(cfg.system_instruction, "be brief")

    def test_missing_client_raises_a_clear_error(self):
        with mock.patch.object(gemini_client, "get_client", return_value=None):
            with self.assertRaises(RuntimeError):
                gemini_client.generate_with_tools("x", TOOL_SPECS)


if __name__ == "__main__":
    unittest.main()
