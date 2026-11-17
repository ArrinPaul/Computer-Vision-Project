# Shared context for every agent

Read this fully before starting any feature. It describes the project as it is today (not as it
was planned), the conventions, the test harness, and the rules that keep the PC safe.

## 1. What the project is

A Windows webcam app. The camera tracks up to two hands (MediaPipe Tasks API). A fingertip is the
cursor on an on-screen interface with these screens: **menu, Canvas (air drawing), Camera (photos),
Media (music and volume), My gestures (teach your own poses), Voice assistant, Calibration, Help,
Tutorial.** A voice assistant understands exact commands offline and uses Gemini (tool calling) for
everything else.

* Language/runtime: Python 3.12, Windows 10/11. Run with `python main.py`.
* Main libraries: `opencv-python`, `mediapipe` (Tasks API; `mp.solutions` no longer exists),
  `numpy`, `google-genai`, `SpeechRecognition` (+ `sounddevice` mic fallback), `pycaw`,
  `pyautogui`, `gTTS`/`pyttsx3`/SAPI, `pygame`.
* Repo root for all paths below: `Mark 1/` (this is the git root; the parent folder only holds
  duplicate assets).
* **Nothing from the recent work is committed** (last commit is the original import). Do not
  assume a clean git history; work on a branch and keep commits small.

## 2. Architecture map

```
main.py                      camera loop: read -> flip -> (idle?) track -> app.step -> imshow -> keys
 |- hand_tracker_enhanced.py HandTrackerEnhanced.find_hands(frame) -> (frame, [HandState])
 |- idle.py                  IdleGovernor: skip tracking when no hand for 8 s
 |- gesture_app.py           GestureApp: ALL screens + shared services (1,071 lines; see refactor R0)
 |    |- interaction.py      Button, DwellSelector, PinchDetector, OneEuroFilter, CursorSmoother, hand_scale
 |    |- gesture_engine.py   GestureEngine.detect_gestures(hands) -> swipe/pose/etc. events
 |    |- calibration.py      ActiveArea (maps hand area -> whole screen), Calibrator wizard
 |    |- tutorial.py, settings.py, sounds.py, hand_overlay.py (skeleton/cursor drawing), perf.py
 |    |- canvas_module_enhanced.py  EnhancedCanvasModule (layers, undo/redo, pen, eraser helpers)
 |    |- camera_mode.py      CameraMode (peace sign, countdown, sessions)
 |    |- media_mode.py       MediaMode (swipe, palm, pinch volume, personal gestures)
 |    |- media_actions.py    ACTIONS allow-list + MediaActions (media keys, volume, screenshot)
 |    |- gesture_trainer.py  GestureLibrary, Recorder, extract_features (personal gestures)
 |    |- shape_recognition.py detect_shape (offline shape guess for Identify)
 |    '- voice_assistant.py  original voice assistant, wrapped by LegacyModule (own screen/UI)
 |- voice_tools.py           Gemini tool specs, validate_call, ToolExecutor, CommandInterpreter
 |- llm_service.py, gemini_client.py   Gemini access (google-genai), ToolReply
 '- system_controller.py     Windows actions (apps, keys, volume via pycaw, lock...)
archive/                     retired code; do not import from it
tests/                       pytest suite + harness (no webcam/audio/network needed)
```

Files that exist but are **not used by `main.py`** (leave alone unless your spec says otherwise):
`calibration_system.py`, `recording_system.py`, `ui_system.py`, `performance_monitor.py`,
`config_manager.py`, `deployment_system.py`, `camera_module_enhanced.py`,
`voice_assistant_enhanced.py`, `ui_demo.py`, `phase1_demo.py`, `phase3_demo.py`,
`ui_theme.py`, `database/`, `modules/`, `resources/`. (`module_manager.py` *is* used by the canvas.)

## 3. Core data and conventions

### Coordinates
* The frame is **mirrored (flipped) before tracking**, so x grows to the user's right as they see
  it on screen. y grows downward.
* `HandState.landmarks` is a list of 21 `[x, y, z]` lists, **normalized 0..1** to the camera frame.
  Index 0 wrist, 4 thumb tip, 8 index tip, 9 middle knuckle, 12/16/20 other tips.
* The camera frame size is whatever the camera gives (usually 1280x720). The app's screen size
  equals the frame size. Convert with `GestureApp._to_px(...)`; map through
  `self.area.apply(x, y)` (the calibrated *active area*) before converting, for anything that
  follows the user's fingertip.
* `HandState`: `hand_id`, `landmarks`, `handedness` ("Left"/"Right", as MediaPipe labels the
  mirrored image), `confidence`, `pose` (`HandPose`: OPEN_PALM, CLOSED_FIST, PINCH, POINT, PEACE,
  THUMBS_UP, OK_SIGN, ROCK, GRAB, UNKNOWN), `pose_confidence`, `center`, `hand_size`, `velocity`.
* `hand_id`s are assigned by the tracker and stay stable while a hand stays visible.

### Time
Everything that depends on time takes `now` (seconds, float) as a parameter. `GestureApp.step(frame,
hands, now)` is deterministic. **Never call `time.time()` inside logic that tests need to control;
accept `now`.** This is what makes the 220-test suite fast and reliable.

### Interaction primitives (`interaction.py`)
* `Button(id, label, rect=(x, y, w, h))`.
* `DwellSelector(dwell=1.5, lockout=0.7).update(buttons, cursor, pinching, now) -> SelectorResult(hovered, progress, activated)`.
  A button activates by holding the cursor on it, or by a *new* pinch while over it.
* `PinchDetector(engage=0.25, release=0.40).update(landmarks) -> bool` (thumb-index gap relative to
  hand size, with hysteresis). One instance tracks **one hand**; the app has one for the primary hand.
* `OneEuroFilter(min_cutoff, beta)` / `CursorSmoother(min_cutoff=1.2, beta=0.02).update(x, y, now)`.
* `hand_scale(landmarks)`: wrist to middle-knuckle distance; use it to make any distance
  independent of how far the hand is from the camera.

### Settings and persistence
* `settings.Settings(path, **overrides)`: `data` dict; keys are validated in `settings._clean` and
  defaulted in `settings.DEFAULTS`. Current keys: `tutorial_done`, `active_area`, `dominant_hand`,
  `sound`. **Add new keys in both places**, with a validator. Pass `path=None` in tests (in-memory).
* Other per-user files (all git-ignored): `settings.json`, `custom_gestures.json`. Photos and
  drawings go to `album/`.

### Sound cues
`sounds.CUES` maps names to tone lists: `select, back, click, tick, shutter, ok`. Add a cue by
adding an entry; play with `self._cue(name)` in the app. Tests inject `FakeSound`.

### PC-acting code is allow-listed
* `media_actions.ACTIONS` is the **only** set of PC actions that gestures (Media mode, personal
  gestures) may trigger: none, play_pause, next_track, prev_track, volume_up, volume_down, mute,
  screenshot.
* `voice_tools.TOOL_SPECS` is the **only** set of tools Gemini may call. Everything it returns is
  validated by `validate_call`. Opening an app needs a spoken "confirm".
* Exact voice phrases are matched in `voice_assistant.CommandProcessor`; `close`, `type`, `lock`
  ask for "confirm".
* **Do not widen these lists casually.** A spec that needs a new PC action must say so, add it to
  the allow-list explicitly, and add tests that the new action cannot be reached any other way.

## 4. How the app is structured today (before refactor R0)

`GestureApp` in `gesture_app.py` is one class that owns everything. Adding a screen currently means
touching about eight places. If R0 has been merged, see `00-refactor-screens.md` for the new
pattern instead; the steps below show what each piece is for.

1. A mode constant (`MENU, CANVAS, CAMERA, VOICE, CALIBRATE, MEDIA, GESTURES`).
2. A `_layout_X()` returning that screen's `Button`s (created in `__init__`).
3. A `_step_X(frame, hand, cursor, pinching, ..., now)` that: dims/draws the camera frame, calls
   `self.selector.update(buttons, cursor, pinching, now)`, runs its logic, draws buttons with
   `_draw_button`, and sets `self._ui = (cursor, hand, pinching, result, drawing)` so the shared
   code draws the cursor and the hold-progress ring.
4. A dispatch branch in `step()`.
5. A hook in `open_mode()` for per-entry setup.
6. A menu tile: add to `_layout_menu()` (tiles are spaced `k * width // 5`; changing the count means
   changing that divisor), add an icon name to the `icons` dict in `_step_menu`, and handle the id in
   `_menu_action`. `_icon()` falls back to a generated glyph when `assets/<name>` does not exist
   (see `_make_media_icon`).
7. Add the screen's buttons to `center()` in `tests/app_harness.py` so tests can aim at them.
8. Keys: `handle_key(key)` is the place for new keyboard shortcuts; `main.py` forwards every key
   except `q`/Esc/`f`.

`step()` order each frame: pick primary hand -> update pinch/cursor (through the active area and
One Euro filter) -> `GestureEngine.detect_gestures(hands)` -> tutorial update -> dispatch to the
screen -> draw hand skeleton -> draw cursor -> draw the idle marker.

Idle: `main.py` skips tracking most frames after 8 s without a hand and sets `app.idle`.

## 5. The test harness (use it; do not invent another)

* Run everything: `python -m pytest tests -q` (about 32 s, 220 tests at the time of writing).
* `tests/hand_fixtures.py`:
  * `make_landmarks(fingers=(thumb, index, middle, ring, pinky), pinch=False, cx, cy)`: 21
    landmarks of a right hand; `fingers` entries are 1 for extended.
  * `make_hand_at(x, y, pinch=False, confidence=0.95, hand_id=0, pose=None, fingers=None, velocity=(0, 0))`:
    a `HandState` whose **index fingertip** is at normalized (x, y). Note: for palm-based logic the
    palm centre (landmark 9) is offset about (+0.09, +0.25) from that point; see `palm_at()` in
    `tests/test_phase3_app.py`.
  * `make_state(pose, ...)`: a bare `HandState` for engine-level tests.
* `tests/app_harness.py`: `AppTestCase` builds a `GestureApp` with identity calibration,
  `FakeSound`, `FakeMediaActions`, an in-memory `GestureLibrary`, `FakeLegacyMode` (voice) and
  `FakeAnalyzer`. Helpers: `step(hand_or_list_of_hands)`, `idle(seconds)`, `hold(button_id, seconds,
  pinch)`, `center(button_id)`, `enter_canvas()`, `stroke(points, pinch)`, `line(...)`, `ink()`.
  `self.settings`, `self.sound`, `self.media_actions`, `self.library`, `self.app` are available.
* **Never use `np.random` in tests or tools**: on some managed Windows machines its DLL is blocked
  by an Application Control policy. Use deterministic arithmetic (see `shaky()` in
  `tests/test_gesture_trainer.py`).
* Tests for anything with OS side effects must inject a fake backend (see
  `FakeMediaActions`, `FakeSound`, `FakeWinsound` in `tests/test_phase2_modules.py`).
* Per-frame budget test: `tests/test_latency.py::FrameBudgetTests`.

### Verification discipline (this caught real bugs in earlier phases)
1. Write the test first, watch it fail for the right reason.
2. After it passes, **sabotage**: break the behavior (or the safety rule) on purpose and confirm a
   test fails. If nothing fails, the test is too weak. Restore the code.
3. Render screens to PNG and look at them (draw with a synthetic hand, `cv2.imwrite`).
4. Do not claim "works" for anything that needs a real hand, real audio, a real mic or a real API
   key. Say what you could and could not verify.

## 6. Environment notes and gotchas

* The Gemini key in `.env` is currently **invalid** (Google answers `API_KEY_INVALID`). Voice
  answers and the Canvas Identify AI fallback therefore fail until the owner supplies a new key.
  Never print or commit keys. Use fakes; do live checks only when the owner confirms a valid key.
* `pycaw` changed its API: use `device.EndpointVolume` (already handled in `system_controller.py`).
* Windows default camera backend (MSMF) delivers 30 fps without a stale-frame queue on the dev
  machine; DirectShow was 3x slower. Do not "optimize" capture without measuring.
* Measured costs (dev machine, noisy): hand tracking about 16 to 50 ms CPU per call, app step
  3 to 8 ms, `imshow`+`waitKey` about 3 ms.
* Machine load varies a lot; whole-loop CPU measurements were unreliable. Measure a single component.
* `cv2.waitKey` only receives keys while the OpenCV window is focused. Any mode that moves the real
  mouse or hands focus to another app **cannot rely on keyboard input to this app** (see spec I1).
* Windows ignores injected input aimed at elevated (administrator) windows and the secure desktop.
* Shell/tooling quirk seen by earlier agents: very long heredocs in the Bash tool failed; write
  files with a file-writing tool instead.

## 7. Where the tunable numbers live

| Behavior | Where | Current value |
|---|---|---|
| Pinch start / release (x hand size) | `interaction.PinchDetector` | 0.25 / 0.40 |
| Hold-to-select time | `gesture_app.py` `DwellSelector(dwell=...)` | 1.5 s (lockout 0.7 s) |
| Cursor smoothing | `gesture_app.py` `CursorSmoother(...)` | cursor 1.2 / 0.02, brush 2.0 / 0.03, eraser 1.5 / 0.02 |
| Default active area | `settings.DEFAULT_AREA` | (0.08, 0.08, 0.92, 0.92) |
| Swipe detection | `gesture_engine.GestureEngine` defaults | velocity 1.5, distance 0.15, cooldown 0.3 s |
| Media: swipe cooldown / palm hold / custom hold / volume gain | `media_mode.MediaMode` | 0.8 s / 0.8 s / 0.5 s / 120 %/screen |
| Camera: peace hold / countdown / thumbs hold / interval | `camera_mode.CameraMode` | 0.8 s / 3 s / 0.3 s / 3 s |
| Personal gesture match threshold, neighbours | `gesture_trainer.GestureLibrary` | 0.18 (hand-size units), k=5 |
| Recorder | `gesture_trainer.Recorder` | 3 s countdown, 2 s, 12 samples min |
| Eraser radius / palm hold | `gesture_app.ERASER_RADIUS`, `_update_eraser` | 48 px / 0.25 s |
| Idle | `idle.IdleGovernor` | after 8 s, 4 checks/s |
| Calibration | `calibration.Calibrator` | hold 1.2 s, still 0.03, leave 0.06 |
| Tracker confidence, tracking width | `main.py` | 0.7 / 0.6, 640 px |

All of these were set without a real-hand tuning session. Treat them as starting points.

## 8. Hard rules

1. **Safety first.** Anything that can act on the PC goes through an allow-list, a fake in tests,
   and a documented way to stop it. Never add a gesture or tool that can close programs, type text,
   lock, shut down, delete files or run arbitrary programs.
2. **No network or audio in tests.**
3. **Keep the app responsive:** no blocking calls in `GestureApp.step`; use a worker thread and a
   result queue (see `_identify` in `gesture_app.py` for the pattern: thread + `_last_now` toast).
4. **Fail soft:** missing mic, missing key, missing `pycaw`, no camera permission: the feature
   disables itself with an on-screen message; the app keeps running.
5. **Privacy:** anything sent to Google (speech audio, drawings) must be disclosed in the README
   Safety section and, for new image uploads, gated by consent (`ai_drawings_consent`).
6. Do not commit `.env`, `settings.json`, `custom_gestures.json`, or `album/` contents.
7. Match the existing style: small modules, dataclasses/plain classes, type hints on public
   functions, docstrings that explain *why*, no dead code, no speculative abstractions.
