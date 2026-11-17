# Implementation plan: remaining features

This folder is a work order for AI coding agents (and humans). Each feature has its own
self-contained spec. Every agent should read **`CONTEXT.md`** first, then only its own spec.

## Status of the original feature list

| # | Feature | Status | Spec |
|---|---|---|---|
| 1 | Combining voice with gestures | **To do** | [06-voice-gesture-bridge.md](06-voice-gesture-bridge.md) |
| 2 | Gemini tool calls instead of text-matching | **Done** (verified with fakes only; live check blocked by an invalid API key) | [07-housekeeping-qa.md](07-housekeeping-qa.md) item H1 |
| 3 | Desktop air mouse | **To do** | [02-air-mouse.md](02-air-mouse.md) |
| 4 | Auto-pause when no hand is visible | **Done** (`idle.py`) | n/a |
| 5 | Two-hand canvas zoom and pan | **To do** | [04-canvas-zoom-pan.md](04-canvas-zoom-pan.md) |
| 6 | "AI guesses your drawing" game | **To do** | [05-drawing-game.md](05-drawing-game.md) |
| 7 | Slide-show control | **To do, redesigned** (the original design cannot work, see the spec) | [03-presenter-mode.md](03-presenter-mode.md) |

Extra work that the features above depend on or that is still open:

| Id | Work | Spec |
|---|---|---|
| R0 | Split `gesture_app.py` (1,071 lines) into one file per screen so agents can work in parallel | [00-refactor-screens.md](00-refactor-screens.md) |
| I1 | Shared infrastructure: always-on-top non-focus HUD window, OS input backend, foreground-window info | [01-hud-window-and-input.md](01-hud-window-and-input.md) |
| H | Housekeeping and QA: live Gemini check, Voice screen parity, tuning guide, docs, CI, unused modules | [07-housekeeping-qa.md](07-housekeeping-qa.md) |

## Recommended order and dependencies

```
R0  refactor screens  ──────────────┬──> 04 canvas zoom/pan ──> 05 drawing game
 (do first, alone)                  ├──> 06 voice-gesture bridge
                                    └──> I1 HUD + input ──┬──> 02 air mouse
                                                          └──> 03 presenter mode
H (housekeeping) can run at any time, in parallel.
```

* **R0 is optional if only one agent works, one feature at a time.** If two or more agents work
  at once, do R0 first and alone, merge it, then start the rest. Without it, every feature edits
  the same 1,071-line file and the merges will hurt.
* **04 before 05:** the drawing game reuses the Canvas screen. Doing 04 first avoids both agents
  rewriting the same canvas code.
* **I1 before 02 and 03:** both need the HUD window and the input backend.
* **06 is independent** apart from touching the menu/help text and `voice_tools.py`.

## Suggested agent assignment (parallel plan)

| Wave | Agent | Work | Main files owned |
|---|---|---|---|
| 0 | A | R0 refactor | `gesture_app.py`, new `screens/` |
| 1 | B | I1 HUD + input | `hud_window.py`, `input_backend.py`, `foreground.py` |
| 1 | C | 04 canvas zoom/pan | `canvas_view.py`, `screens/canvas.py` |
| 1 | D | 06 voice-gesture bridge | `voice_bridge.py`, `voice_tools.py`, `screens/` hooks |
| 1 | E | H housekeeping | docs, CI, `scripts/` |
| 2 | F | 02 air mouse | `air_mouse.py`, `screens/air_mouse.py` |
| 2 | G | 03 presenter | `presenter.py`, `screens/presenter.py` |
| 2 | H | 05 drawing game | `game_mode.py`, `screens/game.py` |

Rule for parallel agents: **each agent only edits the files listed as owned in its spec**, plus the
small, clearly marked shared touch points (menu registration, `settings.py` keys, `sounds.py`
cues, README rows). If you must change another agent's file, make the smallest edit and say so in
your hand-off notes.

## Definition of done (applies to every feature)

1. The feature behaves as the spec says, and every acceptance criterion has a named test.
2. `python -m pytest tests -q` passes (all existing tests plus the new ones), with no test
   skipped to make it pass.
3. **Sabotage check:** for each safety rule and each core behavior, temporarily break the code and
   confirm at least one test fails, then restore it. Record what you broke in your notes.
4. Nothing in the test suite presses a real key, moves the real mouse, opens the microphone or
   calls the network. Real-world effects go through an injectable backend with a fake in tests.
5. README updated (features table, gestures table, project structure, Safety section if the
   feature can act on the PC or sends data to a service).
6. New settings go through `settings.py` validation; new sound cues through `sounds.CUES`.
7. A short hand-off note: what was built, what was verified how, what could **not** be verified
   (anything needing a real hand, real speakers, a real microphone or a real API key), and open
   questions.
8. The per-frame time budget stays intact: the app's own work must stay under about 10 ms per
   frame (see `tests/test_latency.py`). Add a budget test for any new per-frame work.

## Decisions the project owner should make (each spec states a recommended default)

| Question | Recommended default |
|---|---|
| Do R0 first? | Yes, if more than one agent will work |
| Panic key for HUD modes (air mouse, presenter) | `F12`, read with `GetAsyncKeyState` so it works without window focus |
| Presenter: may swipes send Esc or F5? | No by default; opt-in setting |
| Send drawings to Google for the game and Identify? | Ask once, remember in `settings.json` (`ai_drawings_consent`) |
| Voice commands: keep Google Web Speech (online) for the bridge? | Yes for v1 (same as the existing assistant); document that audio leaves the machine |
| Air mouse on multiple monitors | Primary monitor only in v1 |

## Folder map

| File | Purpose |
|---|---|
| `CONTEXT.md` | Architecture, conventions, test harness, constants, environment notes. Read first. |
| `00-refactor-screens.md` | R0 |
| `01-hud-window-and-input.md` | I1 |
| `02-air-mouse.md` | Feature 3 |
| `03-presenter-mode.md` | Feature 7 |
| `04-canvas-zoom-pan.md` | Feature 5 |
| `05-drawing-game.md` | Feature 6 |
| `06-voice-gesture-bridge.md` | Feature 1 |
| `07-housekeeping-qa.md` | H1 to H8 |
