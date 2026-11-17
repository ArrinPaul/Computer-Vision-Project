# Housekeeping, QA and leftovers (H1 to H8)

Smaller items that do not need a big design but should be done. They can run in parallel with the
features, by an agent that wants a lower-risk task. Each item says whether a human, a valid API key or
a real camera is required.

---

## H1: Verify Gemini tool calling against the real service  (needs a valid API key)

**Status:** the feature (`voice_tools.py`, `llm_service.interpret`, `gemini_client.generate_with_tools`)
is built and tested with fakes and with the real SDK type objects, but it has **never talked to the
live service**: the key in `.env` is rejected (`API_KEY_INVALID`).

**Do:**
1. The owner creates a new key in Google AI Studio and puts it in `.env` as `GEMINI_API_KEY` (never
   commit it).
2. Add `scripts/live_gemini_check.py` (a manual script, never run by pytest or CI) that sends these
   five short phrases through `LLMService().interpret` and feeds the replies through the real
   `validate_call` and a `ToolExecutor` wired to **fakes** (fake media, fake system, `open_url`
   recorder), printing the raw calls, the spoken text and what the fakes saw:
   * "turn the volume down a bit" -> expect `change_volume(direction=down, amount ~5)`
   * "skip this song" -> expect `media_control(action=next_track)`
   * "what is the capital of France" -> expect a text answer, no tool call
   * "open calculator" -> expect `open_application(name=calculator)` and a spoken confirm question
   * "close notepad" -> expect **no tool call** (closing is not offered) and a text explanation
3. If the model returns calls the code cannot validate (schema mismatch), fix the **spec**
   descriptions in `voice_tools.TOOL_SPECS` first, then the validators; add a regression test for each
   fix. Record the model name used (`GEMINI_MODEL`, default `gemini-2.5-flash`).
4. Also check the Canvas Identify AI fallback once (after the consent work in 05).
5. Record latencies (typical 0.3 to 1.5 s) in the hand-off.

**Acceptance:** all five phrases behave as expected with a real key; the script is documented in the
README under Troubleshooting; no key printed anywhere.

---

## H2: Voice screen parity  (no special hardware for the code; a human to judge)

**Problem:** the Voice screen is the original assistant wrapped by `LegacyModule` in
`gesture_app.py`. It receives **raw** landmarks and draws its own cursor, so it does not use the
calibrated active area, the One Euro smoothing, the pinch hysteresis, the hint bar, the sound cues or
the help screen. It can feel different from every other screen.

**Option A (recommended, small):** in `LegacyModule.run`, pass landmarks that have been mapped through
`app.area` and smoothed (apply `area.apply` to each landmark's x/y; smooth the index tip with the app's
`CursorSmoother`), and have the app draw the shared hint bar and play the usual cues around the
screen. Do not edit `voice_assistant.py` for this.
**Option B (large, later):** a native Voice screen that reuses the assistant's core (listening thread,
`CommandProcessor`, `LLMService`, TTS) behind the new `Screen` interface. Only if Option A is not
enough.

**Tests:** a fake legacy module records the landmark list it receives; assert the list is mapped
through a non-identity active area; assert the mic/TTS objects are not created in tests.

**Also note:** entering the Voice screen takes about 3 s (mic calibration + client init) because a new
`VoiceAssistant` is created each time. Consider keeping the instance between visits (careful with
cleanup and the mic).

---

## H3: Real-hand tuning session and a debug overlay  (needs a human with a camera)

All thresholds were set without real-hand tuning (table in `CONTEXT.md` section 7).

**Build:** a debug overlay (toggle with `D`) showing live signals: pinch gap ratio and state (both
thresholds), pose + confidence, hand velocity, swipe candidate distance/velocity, personal-gesture best
match distance, tracker time. Keep it cheap and tested for "draws without crashing".

**Human session:** follow a checklist, change one constant at a time, record the result:
1. Pinch: can you click reliably from 0.5 m and 1 m? Adjust `PinchDetector` engage/release.
2. Hold-to-select: is 1.5 s comfortable? (`DwellSelector.dwell`)
3. Swipes: do next/previous trigger on a natural flick and not on arm repositioning? Adjust
   `GestureEngine` velocity/distance.
4. Personal gestures: record 3 poses; check false positives over 2 minutes of normal movement. Adjust
   `GestureLibrary.threshold`.
5. Idle: 8 s before pausing; wake delay acceptable?
6. Cursor smoothing: jitter vs lag; adjust One Euro `min_cutoff`/`beta`.

**Acceptance:** an updated table in `CONTEXT.md` and `METHODOLOGY.md` with the tuned values and why.

---

## H4: Git hygiene  (needs the owner's decision)

**Problem:** the last commit is the original import; about 66 changed/new files are uncommitted. Risky
for any parallel work.

**Do (suggested commit sequence, each with passing tests):**
1. Phase 0 fixes: peace-sign threshold, absolute model path, Gemini client, voice safety, mic fallback,
   requirements, archive of old files.
2. Generation-2 core: Tasks API port, `interaction.py`, `gesture_app.py`, Canvas/Camera modes, shape
   recognition, tests, CI.
3. Phase 2: settings, calibration, tutorial, sounds, preferred hand, help.
4. Phase 3: media actions/mode, personal gestures, canvas upgrades, idle, Gemini tool calling.
5. `docs/plan/`.
Do **not** commit `.env`, `settings.json`, `custom_gestures.json`, `album/` contents, `*.log`.
Verify `.gitignore` first. Branch per feature from then on.

---

## H5: CI verification  (needs GitHub)

`.github/workflows/tests.yml` (Windows runner, Python 3.12, `pip install -r requirements-dev.txt`,
`python -m pytest tests -q`) has **never run**. Push a branch and fix whatever breaks (likely: Windows
audio/COM packages, `pycaw`/`comtypes` install, `pygame` import, MediaPipe wheel). Add pip caching,
fail the job on any skipped test that is not marked intentionally, and keep total time under about
3 minutes. Optionally add a Python 3.11 matrix entry if the wheels allow.

---

## H6: Documentation refresh

* `METHODOLOGY.md` still describes the old pipeline (exponential smoothing `alpha`, fixed pinch
  `d < 0.04`, the old shape rules, the old voice pipeline). Rewrite it to match the code: One Euro
  filter, hand-size-relative pinch with hysteresis, active-area mapping and calibration, shape
  recognition with gap closing, personal-gesture features and the 0.18 threshold, auto-pause, the Gemini
  tool-calling and allow-lists, the safety model.
* README "Project status" and Safety sections must stay truthful after each feature; each feature spec
  lists the README edits it owes.
* Add `CONTRIBUTING.md`: how to run tests, the harness, the verification discipline (sabotage), the
  hard rules from `CONTEXT.md`.

---

## H7: Decide the fate of the unused generation-2 files

Not imported by `main.py`: `calibration_system.py`, `recording_system.py`, `ui_system.py`,
`performance_monitor.py`, `config_manager.py`, `deployment_system.py`, `camera_module_enhanced.py`,
`voice_assistant_enhanced.py`, `ui_demo.py`, `phase1_demo.py`, `phase3_demo.py`, `ui_theme.py`,
`database/`, `modules/`, `resources/`. (`module_manager.py` is used by the Canvas.)

**Recommended:** move them to `archive/unused_core/` after `grep` confirms nothing imports them and the
suite passes; update the README structure block. Exceptions worth considering instead of archiving:
* `recording_system.py` could power an optional **session record/replay harness** (see H8).
* `deployment_system.py` has packaging ideas (setup script, Docker) that are untested and reference
  non-existent resources: archive.

---

## H8: Optional extras from the original roadmap (not started; only if the owner asks)

| Idea | Notes |
|---|---|
| Record/replay harness | Save real `HandState` sequences to JSON during a session; replay them through `GestureApp.step` in tests. Gives regression tests from real hands. Highest value of the extras. |
| Settings screen | Gestures-reachable toggles: sound, preferred hand, idle delay, thresholds. |
| PyInstaller single-file `.exe` | Needs model/asset paths via `sys._MEIPASS`, camera permission notes, antivirus false-positive notes. |
| Platform layer for macOS/Linux | Hide Windows-only code (`pycaw`, `winsound`, `ctypes.windll`) behind interfaces; `media_actions.py` and I1 already point that way. |
| Offline speech | `vosk` as a recognizer option so audio does not leave the machine. |
| Vector stroke store | Needed only if raster zoom (feature 5) pixelation is unacceptable. |

---

## Known issues list (so nobody rediscovers them)

* Canvas **Identify** sends the drawing to Gemini **without asking** (fixed by the consent work in 05).
* The Gemini key in `.env` is invalid (H1).
* `ai_drawing_analyzer.py` prints status text on construction; harmless but noisy.
* `LegacyModule` recreates the whole `VoiceAssistant` on each visit (about 3 s).
* `GestureEngine` two-hand events (`TWO_HAND_PINCH/SPREAD/CLAP`) were never verified; do not depend on them.
* Swipe sensitivity, pinch thresholds and the personal-gesture threshold are untuned on real hands (H3).
* Tests take about 32 s; the heaviest are the long scripted-hold app tests.
* Handedness labels from MediaPipe can flicker for a moment when a hand enters the frame.
