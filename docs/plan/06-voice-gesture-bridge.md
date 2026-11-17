# Feature 1: Combining voice with gestures

Use voice and hands together in the main app: start listening with a hand gesture, then speak a
command that acts on **the screen you are on** (undo, change colour, take a photo, next track...).

**Size:** large. **Depends on:** nothing hard (R0 recommended). Touches `voice_tools.py`, so coordinate
with whoever works on housekeeping H1.
**Needs:** a microphone. Optional: a valid Gemini key (for free-form phrases).

## Why

Today voice and gestures live in separate worlds: the Voice screen has its own interface, owns the
microphone, and only controls the PC. The rest of the app is gesture-only. Hands are busy while
drawing or posing; voice is the natural way to say "undo", "red" or "take the photo" without moving.

## User-facing behavior

* **Push-to-talk by gesture:** hold a **"rock" sign** (index + pinky up; `HandPose.ROCK`) for 0.6 s
  on any screen except the Voice screen. A "Listening..." indicator and a rising cue appear. Speak for
  up to 6 s. (`V` on the keyboard also starts listening. The gesture is configurable later.)
* The recognized text is shown briefly as a toast ("Heard: undo"), then executed.
* **Commands act on the current screen** (case-insensitive, a few synonyms each):

| Screen | Commands |
|---|---|
| Any | "go to canvas / camera / media / menu", "help", "back" |
| Canvas | "undo", "redo", "clear", "save", "identify", "red/green/blue/yellow/white", "bigger", "smaller", "pen size five" |
| Camera | "take a photo", "capture", "continuous on/off" |
| Media | "next", "previous", "play", "pause", "volume up/down", "mute" |
| My gestures | "record", "back" |

* Anything not in the table goes to **Gemini** (if available) with an extra tool, `app_command`
  (below), so "make the pen thicker" or "switch to the photo thing" can work. Without Gemini the toast
  says "I didn't understand that".
* The Voice screen is unchanged and **owns the microphone while it is open**: push-to-talk is
  unavailable there (the cue says so).

## Non-goals

* Pointing at an object and saying "this" (deictic commands), continuous always-on listening, wake
  words, offline speech recognition (a later option: `vosk`), speaking replies, changing the original
  Voice screen.

## Safety and privacy (requirements)

1. **App-internal commands only.** Bridge commands can navigate the app and change drawing/photo state;
   they cannot run PC commands (no close/type/lock/open apps). Media screen commands reuse
   `MediaActions` and so stay inside `media_actions.ACTIONS`.
2. **Gemini's `app_command` tool is validated** exactly like the existing tools (enum of known
   commands, ranges, no free text executed). It cannot reach the PC-acting tools from this path: the
   bridge uses its **own** tool list (`BRIDGE_TOOL_SPECS`), not `TOOL_SPECS`.
3. **Audio leaves the machine**: the existing recognizer uses Google Web Speech
   (`recognize_google`). State this in the README Safety section. Listening is **only** while the
   indicator shows (max 6 s per press); there is no always-on mic.
4. **No recording to disk.**
5. If the mic is missing or in use: the feature disables itself with a message; the app keeps running.

## Design

### New files

* `voice_bridge.py`: `VoiceBridge` (listening thread, result queue, mic ownership) and the pure
  command grammar `parse_command(text, mode) -> Optional[AppCommand]`.
* `app_commands.py` (or inside `voice_bridge.py`): `AppCommand` dataclass, the `COMMANDS` table, and
  `BRIDGE_TOOL_SPECS` + `validate_app_command(args)` for Gemini.
* Changes: `voice_tools.py` only if you reuse its helpers (`validate` patterns, `ToolError`); a hook in
  `gesture_app.py::step` to poll the bridge and execute commands through an **app command
  dispatcher**; `sounds.CUES` ("listen_on", "listen_off"); help text; README.

### `VoiceBridge`

```python
class VoiceBridge:
    def __init__(self, recognizer_factory, listen_seconds=6.0): ...
    available: bool                 # mic usable; False after a failed init (with .reason)
    listening: bool
    def start_listening(self, now) -> bool       # False if unavailable/busy; non-blocking
    def poll(self, now) -> Optional[str]         # recognized text, once; None otherwise
    def cancel(self) -> None
    def close(self) -> None
```

* The recognizer is the existing `voice_assistant.SpeechRecognizer` (`recognize_speech() -> (text,
  status)`, blocking) created lazily by a factory so tests inject a fake and the real one is only built
  on first use. It already handles the PyAudio/sounddevice fallback.
* One worker thread per listen; a `queue.Queue` carries the result; `poll` is called from `step()`.
  Late results after `cancel` or a mode change are discarded (use a token).
* **Mic ownership:** `GestureApp.open_mode(VOICE)` calls `bridge.cancel()`; while the Voice screen is
  open `start_listening` returns False with a reason. When leaving Voice, the bridge is usable again.
  (The Voice assistant creates its own recognizer; never share a microphone object between them.)

### Command grammar

* `normalize` (lowercase, strip punctuation, collapse spaces, drop filler like "please", "um").
* A table: `COMMANDS[mode] = [(phrases/regex, AppCommand)]`; exact/phrase matching first. Numbers
  ("pen size five") via a small word-to-number map for 1 to 50.
* `AppCommand(name: str, args: dict)`, names such as `go_to`, `canvas_undo`, `canvas_redo`,
  `canvas_clear`, `canvas_save`, `canvas_identify`, `canvas_color`, `canvas_size`, `camera_capture`,
  `camera_continuous`, `media`, `help`, `back`.
* **Dispatcher** `GestureApp.run_app_command(cmd, now)`: maps each name to the **existing** action
  handlers (`_run_canvas_action("undo")`, `open_mode`, `camera.start_countdown`,
  `MediaActions.run`...). It must refuse a command that does not belong to the current screen (toast
  "That only works on the Canvas screen") except the "Any" group.

### Gemini fallback

`BRIDGE_TOOL_SPECS` has one tool `app_command(command: enum[...], color?: enum[...], amount?: int)`
mirroring the table. `validate_app_command` clamps ranges and rejects anything else. Reuse
`gemini_client.generate_with_tools` (it already disables automatic function calling) with a bridge
system instruction ("You control a drawing and camera app. Map the user's words to one app command or
say you can't."). Never merge these tools into `TOOL_SPECS`.

### UI

* Indicator: a microphone glyph + "Listening..." with a shrinking timer bar, drawn by the shared
  overlay code (like the idle marker), plus a rising `listen_on` cue and a falling `listen_off`.
* Toast shows "Heard: ..." for 2 s. On errors: "Mic not available", "Didn't catch that",
  "I didn't understand that".
* Help screen: add the rock sign and the command list.

## Tasks

1. `voice_bridge.py` core with `FakeRecognizer` tests (no audio): lifecycle, threading, cancel, mic
   ownership, late results.
2. Command grammar + dispatcher with table-driven tests per screen.
3. Gesture trigger in `step()` (rock sign hold 0.6 s, re-arm after releasing) and `V` key in
   `handle_key`.
4. Gemini fallback (`BRIDGE_TOOL_SPECS`, validation, `generate_with_tools` call on a worker thread)
   with fakes.
5. Indicator, cues, help text, README (features, Safety/privacy).
6. Render PNGs (listening indicator on Canvas and Camera) and look at them.
7. Manual QA with a real mic (human): see below.

## Tests

* Bridge: `start_listening` returns False when unavailable; success path returns text once via `poll`;
  timeout path returns None and clears `listening`; `cancel` discards a late result; opening the Voice
  screen cancels and blocks listening; no thread leaks (`threading.active_count()` back to baseline);
  `close` is idempotent. All with `FakeRecognizer` (no mic, no network).
* Grammar: table-driven: each phrase -> expected `AppCommand` for each screen; synonyms; number words;
  unknown phrases -> None; commands for another screen are refused by the dispatcher with the right
  toast; "go to X" validates X.
* Dispatcher: each command calls the same code path as its button (assert effects: undo changes ink,
  colour changes pen colour, capture starts the countdown, media commands call `FakeMediaActions`).
* Gesture trigger: rock hold 0.6 s starts listening once; short hold does not; re-arm after release;
  not on the Voice screen; `V` key works.
* Gemini fallback: valid tool call executes; invalid enum/args refused; the bridge's tools are **not**
  `TOOL_SPECS` and cannot reach `open_application` etc. (assert the sets are disjoint); Gemini down ->
  friendly toast.
* Privacy: no audio object is created until the user starts listening (assert the factory is not called
  at app start).
* Sabotage: let the dispatcher run a command on the wrong screen; let `app_command` accept an unknown
  command; keep listening after `cancel`; each must fail a test.

## Acceptance criteria

- [ ] Push-to-talk by gesture and by key works with a fake recognizer; commands act on the current
      screen; Gemini fallback validated; Voice screen unaffected and owns the mic while open.
- [ ] No always-on listening; disclosed in the README; no audio stored.
- [ ] Tests pass; sabotage recorded; UI rendered and reviewed; README and help updated.
- [ ] Hand-off states what was **not** verified (real microphone, recognition accuracy, accents, noise).

## Manual QA (human, real mic)

1. Canvas: draw, rock-sign, say "undo": the stroke disappears. Say "blue", draw: blue ink.
2. Camera: say "take a photo": countdown and a photo.
3. Media: with music playing, say "next" and "volume down".
4. Open the Voice screen: rock-sign shows "Voice screen owns the microphone"; leave it: works again.
5. Unplug/disable the mic: clear message, app unaffected.
6. Background noise: note misrecognitions; check the toast shows what was heard.

## Risks and open questions

* **Recognition quality and latency** depend on Google Web Speech and the mic; 1 to 3 s round trips are
  typical. Not controllable here.
* **Rock sign misfires** while posing/drawing. Mitigation: 0.6 s hold and the pose must be
  `ROCK` with confidence >= 0.8. If it misfires in practice, move the trigger to a personal gesture or
  the `V` key only.
* Open: also allow a personal-gesture action "listen" (extending the **bridge's own** action list, not
  `media_actions.ACTIONS`)? Recommended later, not v1.
