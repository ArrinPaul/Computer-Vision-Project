<div align="center">

# Computer Vision Project

### Control your computer with hand gestures and your voice

_Point to move a cursor, pinch to click, draw in the air, take photos with a peace sign and talk to an assistant, all from your webcam._

[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

![Python](https://img.shields.io/badge/Python-3.9--3.12-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-hand_tracking-0097A7)
![Gemini](https://img.shields.io/badge/Gemini-API-8E75B2?logo=googlegemini&logoColor=white)
![Platform](https://img.shields.io/badge/platform-Windows-0078D4?logo=windows&logoColor=white)

[Quickstart](#quickstart) · [Features](#features) · [How it works](#how-it-works) · [Methodology](./METHODOLOGY.md) · [Safety](#safety) · [Project status](#project-status) · [Report an issue](https://github.com/ArrinPaul/Computer-Vision-Project/issues)

</div>

---

## About

This project turns a webcam into a hands-free interface. It tracks one hand with [MediaPipe](https://developers.google.com/mediapipe), and your fingertip becomes the cursor on a full-screen menu. Hold it over an icon for two seconds to open that mode, or pinch your thumb and finger together to click.

There are three modes (the menu icons are Voice Assistant, Camera and Canvas):

- **Camera:** designed so a peace sign takes a photo after a countdown and a thumbs up switches continuous capture on or off. The peace-sign check has a bug, so see [Project status](#project-status).
- **Canvas:** draw in the air with your fingertip, pick colors, and let the app guess what you drew when it is a simple shape such as a circle, triangle or rectangle.
- **Voice assistant:** speak commands to control the PC (open an app, change the volume, take a screenshot) or ask a question, which is answered by Google Gemini and read aloud.

**Who it's for:** anyone curious about computer vision and gesture interfaces, and people who want a starting point for a touchless interface.

> **This app can control your computer.** It can open and close programs, type, press keys, click and lock your PC from spoken commands. Read [Safety](#safety) before you use it. It is built for **Windows**.

## Table of Contents

1. [About](#about)
2. [Features](#features)
3. [Quickstart](#quickstart)
4. [How it works](#how-it-works)
5. [Gestures and voice commands](#gestures-and-voice-commands)
6. [Configuration](#configuration)
7. [Tech stack](#tech-stack)
8. [Project structure](#project-structure)
9. [Safety](#safety)
10. [Testing](#testing)
11. [Project status](#project-status)
12. [Troubleshooting](#troubleshooting)
13. [Documentation](#documentation)
14. [Contributing](#contributing)
15. [License](#license)

## Features

| Area | What it does |
| :--- | :--- |
| **Hand tracking** | Tracks up to two hands (21 landmarks each) from the default webcam and draws the hand skeleton over them (press `h` to hide it) |
| **Gesture menu** | A menu with Voice Assistant, Camera and Canvas icons. Hold your fingertip on an icon until the bar fills, or pinch to click. |
| **Camera mode** | Hold a peace sign for under a second, then a 3-second countdown saves a photo. A thumbs up toggles continuous capture. A Capture button does the same by hand. Photos are saved without any overlay into a timestamped session folder under `album/`. |
| **Canvas (paint) mode** | Pinch to draw in the air, five colours (buttons or swipe), pen size, Undo, Redo, Clear, Save as PNG, an **eraser** (hold an open palm over the ink), two-hand pinch **zoom and pan** (50% to 400%, with a `1:1` reset button and canvas boundary frame), and **Identify**: it guesses circles, triangles, squares and rectangles on your machine, and asks Gemini when it is unsure |
| **Air Mouse** | Control the desktop cursor system-wide with your hand. Disengaged by default; hold open palm for 1s to engage clutch. Pinch index for left click/drag (with click anchoring), pinch middle for right click, peace sign to scroll. Disengages on fist, hand loss, physical mouse takeover, or global F12 panic key. Displays via compact non-activating HUD. |
| **Presenter mode** | Control slide shows hands-free while another program (PowerPoint, Google Slides, PDF viewer) is focused. Runs as a non-activating HUD showing the target window name. Arm/disarm with 1.0s thumbs-up. Swipe right/left for slides, hold fist for black screen (`b`), hold palm for white screen (`w`). Auto-disarms after 30s with no hand. |
| **AI Drawing Game** | Pictionary-style guessing game against Gemini (or in Friend mode without AI). 5-round sessions from an 80-word everyday noun bank with synonym and typo tolerance. Speed bonus scoring, 45s timer, persistent high scores. Strict consent modal before any drawing pixels leave the machine. |
| **Voice-Gesture Bridge** | Push-to-talk by gesture (hold rock sign for 0.6s) or `V` key on any screen. Spoken commands act on the current screen (undo, change colour, pen size, capture photo, playback controls, navigation). Unmatched phrases fall back to Gemini via an isolated `app_command` tool. The Voice screen retains dedicated ownership of the microphone. |
| **Media mode** | Control music hands-free: swipe right or left for next or previous track, hold an open palm to play or pause, pinch and move up or down to change the volume. On-screen buttons do the same. |
| **Personal gestures** | Teach the app your own hand poses (Media mode > My gestures): record a pose, pick what it does, and it runs when you hold the pose in Media mode. Only a short list of safe actions is available (play/pause, next, previous, volume, mute, screenshot). |
| **Auto-pause** | After 8 seconds with no hand in view, hand tracking drops to about 4 checks a second (it saves roughly 40 to 70% of a CPU core on the test machine) and wakes the moment your hand returns. A small "Idle" marker shows while paused. |
| **Comfort and setup** | A first-run tutorial (press `T` to replay it). A 4-corner **calibration** (button in the menu, or `C`) that stretches your comfortable hand area over the whole screen. A **preferred hand** setting for left-handed use (`L`). Sound cues (`M` to mute). A help screen (`?`). All choices are remembered in `settings.json`. |
| **Voice assistant** | Speech recognition and spoken replies. Exact phrases ("volume up", "open notepad") work offline. Anything else goes to Gemini, which can answer a question or use a short list of safe tools, so "turn it up a bit", "skip this song" or "look up pasta recipes" work too. |
| **System control** | Open or close apps, volume, mute, media keys, press keys, type text, move or click the mouse, scroll, screenshot and lock the PC |
| **Offline behaviour** | With no Gemini key, the assistant still handles PC commands and gives simple canned replies |

## Quickstart

Prerequisites: **Windows 10 or 11**, Python 3.9 to 3.12, a webcam and a microphone.

```bash
git clone https://github.com/ArrinPaul/Computer-Vision-Project.git
cd Computer-Vision-Project

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file next to `main.py` if you want AI answers:

```env
GEMINI_API_KEY=your-gemini-key
```

Then run it:

```bash
python main.py
```

Keys in the window: `q` or `Esc` quit, `?` help, `h` show or hide the hand lines, `f` show or hide speed stats, `c` calibrate, `l` preferred hand, `m` sound, `t` replay the tutorial, `s` skip it. The first time you start, a short tutorial shows how to point and pinch.

Notes on installing:

- `pyaudio` often fails to install with pip on Windows. If it does, install a prebuilt wheel (for example `pip install pipwin` and then `pipwin install pyaudio`).
- Hand tracking uses MediaPipe's Tasks API and the model in `models/hand_landmarker.task`, so current MediaPipe releases work.
- If `pyaudio` will not install, the app falls back to `sounddevice` (already in `requirements.txt`).

## How it works

```mermaid
flowchart LR
    CAM[Webcam] --> HT[HandTrackerEnhanced<br/>MediaPipe landmarks, 2 hands]
    HT --> G[GestureEngine<br/>poses · swipes · cooldowns]
    HT --> PD[Pinch detector<br/>scaled to hand size]
    G --> APP[GestureApp]
    PD --> APP
    APP --> M[Menu<br/>hold or pinch to choose]
    M --> C[Canvas mode]
    M --> P[Camera mode]
    M --> V[Voice assistant]
    V --> S[Speech recognition]
    S --> CP[Command processor<br/>exact words + confirm]
    S --> LLM[Gemini]
    CP --> SYS[System controller<br/>apps · keys · volume]
    V --> TTS[Text to speech]
```

1. `main.py` reads frames, flips them like a mirror, and asks `HandTrackerEnhanced` for the hands.
2. `GestureApp.step()` smooths the fingertip, detects a pinch (relative to hand size, with a release margin so it does not flicker) and routes everything to the active mode.
3. Canvas and Camera are drawn by the app itself. The voice assistant keeps its own screen and is called with the hand landmarks.
4. The voice assistant listens, then either runs a recognized PC command or sends the question to Gemini and speaks the answer.

The thresholds, smoothing and shape-recognition rules are explained in [METHODOLOGY.md](./METHODOLOGY.md).

## Gestures and voice commands

**Gestures**

| Gesture | How | Effect |
| :--- | :--- | :--- |
| Move cursor | Point with the index finger | Cursor follows your fingertip |
| Click | Pinch thumb and index finger together | Selects the button under the cursor |
| Activate | Hold the cursor on a button until the bar fills | Opens that mode |
| Draw (Canvas) | Pinch away from the toolbar | Draws; release to end the stroke |
| Zoom and pan (Canvas) | Pinch thumb + index with BOTH hands (hold 0.2 s) | Spreading/closing zooms about hands; moving both hands pans |
| Reset zoom (Canvas) | Select `1:1` button in toolbar | Resets canvas zoom and pan back to 100% |
| Change colour (Canvas) | Swipe left or right | Previous or next colour |
| Take a photo (Camera) | Peace sign, held briefly | Countdown, then saves a photo |
| Continuous capture (Camera) | Thumbs up | Toggles it on or off |
| Erase (Canvas) | Hold an open palm over the drawing | Rubs out ink; one Undo brings it back |
| Next / previous track (Media) | Swipe right / left | Sends the media key |
| Play / pause (Media) | Hold an open palm | Sends the media key, once per hold |
| Volume (Media) | Pinch, then move up or down | Raises or lowers the volume from where you started |
| Engage Air Mouse | Open palm facing camera for 1.0 s | Engages desktop cursor control (HUD turns blue) |
| Move desktop cursor | Move engaged hand in view | Cursor follows hand motion on screen |
| Left click / drag | Pinch thumb + index finger (<120 ms tap = click, hold = drag) | Left clicks or drags desktop target |
| Right click | Pinch thumb + middle finger | Right clicks desktop target |
| Scroll | Peace sign (index + middle extended) moved vertically | Scrolls active desktop window |
| Disengage Air Mouse | Closed fist (0.7 s), move real mouse, or press F12 | Immediately releases clutch and halts cursor |
| Exit Air Mouse | Two open palms held for 1.5 s, or press Esc / F12 | Closes Air Mouse and returns to menu |
| Arm / Disarm Presenter | Thumbs-up held for 1.0 s | Toggles presenter mode armed state |
| Next / previous slide | Swipe right / left while armed | Sends right / left arrow key to target window |
| Toggle black screen | Closed fist held for 0.8 s | Sends `b` key (PowerPoint / presentation standard) |
| Toggle white screen | Open palm held for 0.8 s | Sends `w` key |
| Exit Presenter | Two open palms held for 1.5 s, or press Esc / F12 | Closes Presenter and restores menu |

**Voice commands** (the command must start with one of these words; others go to Gemini)

`search for ...`, `google ...`, `open <app>`, `close <app>`, `volume up`, `volume down`, `set volume to <0-100>`, `mute`, `play`, `pause`, `next`, `previous`, `press <key>`, `type <text>`, `move mouse <direction>`, `click` (or `right click`), `scroll up` or `scroll down`, `screenshot` and `lock`.

## Configuration

| Setting | Where | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `.env` | Enables Gemini answers. Without it the assistant gives canned replies. |
| `voice_config.json` | project root | Speech timeout (5 s), phrase limit (10 s), hover timeout (1.5 s), activation radius (100 px), text-to-speech language and cache size, retry settings, continuous listening and TTS preferences |
| `presenter_allow_start_keys` | `settings.json` | Opt-in (default `false`) allowing F5 and Esc in Presenter mode key allow-list |

Never commit `.env`. It is already in `.gitignore`.

## Tech stack

| Layer | Technology |
| :--- | :--- |
| Language | Python |
| Vision | OpenCV, MediaPipe Hands, NumPy |
| Voice | SpeechRecognition with PyAudio, gTTS, pyttsx3, Windows SAPI, pygame (audio playback) |
| AI | Google Generative AI (`gemini-1.5-flash`) |
| System control | PyAutoGUI, pycaw (volume), psutil, pywin32 and comtypes |
| UI | OpenCV drawing (no GUI toolkit) |

## Project structure

```text
Computer-Vision-Project/
├── main.py                 Entry point: camera loop, hand tracking, window
├── gesture_app.py          App services, mode registry, and loop dispatch (<400 lines)
├── screens/                Dedicated screen modules behind common Screen interface
│   ├── base.py             Base Screen class & FrameContext
│   ├── menu.py             Menu dashboard, help & tutorial overlays
│   ├── canvas.py           Air-drawing canvas, layers, colors, eraser, identify
│   ├── camera.py           Camera mode, countdown, photos
│   ├── media.py            Media player & volume control
│   ├── gestures.py         Personal gestures trainer & action binder
│   ├── calibrate.py        Active-area 4-corner calibration wizard
│   ├── voice.py            Voice assistant screen wrapper
│   ├── air_mouse.py        Desktop Air Mouse HUD screen
│   ├── presenter.py        Slide-show presenter HUD screen
│   └── game.py             AI Drawing Game screen (rounds, consent, friend mode)
├── ui_widgets.py           Shared drawing widgets (buttons, toasts, hints, progress)
├── hud_window.py           Always-on-top non-activating HUD window (320x180)
├── input_backend.py        Safe OS cursor and keyboard sender (rate limits, key allow-list)
├── foreground.py           Foreground window detection and global F12 panic key
├── air_mouse.py            Desktop air mouse logic (clutch engage, anchoring, safety)
├── presenter.py            Presenter logic (slide swipes, black/white screens, safety gates)
├── canvas_view.py          Canvas zoom/pan affine math and two-hand navigator
├── words.py                Word bank of 80 visual nouns with synonyms and typo tolerance
├── game_mode.py            Pure-logic Pictionary state machine (5 rounds, timer, scoring)
├── game_ai.py              Defensive Gemini guess parser and ink-on-white image conversion
├── voice_bridge.py         Push-to-talk speech bridge, screen command grammar, and Gemini app_command tool
├── scripts/hud_demo.py     Manual QA script for HUD window, foreground tracking, and cursor motion
├── camera_mode.py          Camera mode: peace sign, countdown, sessions, continuous capture
├── media_mode.py           Media mode: swipes, palm, pinch volume, personal gestures
├── media_actions.py        The allow-list of PC actions gestures may trigger
├── gesture_trainer.py      Personal gestures: features, recorder, recognition
├── shape_recognition.py    On-device shape guess for Identify
├── hand_overlay.py         Hand skeleton, cursor and info panel drawing
├── settings.py             Saved preferences (settings.json)
├── calibration.py          Active-area mapping and the 4-corner wizard
├── tutorial.py             First-run tutorial
├── sounds.py               Sound cues
├── perf.py                 Frame-time stats overlay (F)
├── idle.py                 Auto-pause when no hand is in view
├── voice_tools.py          Gemini tool calls: allow-list, validation, confirm gate
├── interaction.py          Cursor smoothing, pinch detection, hover/pinch selection
├── hand_tracker_enhanced.py, gesture_engine.py, module_manager.py   Core (two hands, swipes, plugins)
├── canvas_module_enhanced.py   Drawing canvas, layers, undo
├── voice_assistant.py      Speech in and out, command processing, Gemini replies
├── mic_fallback.py         sounddevice microphone when PyAudio is missing
├── gemini_client.py, llm_service.py, ai_drawing_analyzer.py   Gemini access
├── system_controller.py    Windows actions: apps, keys, mouse, volume, lock
├── voice_config.json       Voice assistant settings
├── models/                 MediaPipe hand model
├── assets/                 Menu icons
├── album/                  Saved photos and drawings
├── tests/                  Unit and end-to-end tests (no webcam needed)
├── archive/                Retired files: the old single-hand app and broken entry points
└── LICENSE
```

The other generation-2 files (`calibration_system.py`, `recording_system.py`, `ui_system.py`, `performance_monitor.py`, `config_manager.py`, `deployment_system.py`, `*_demo.py`) are not used by `main.py` yet.

## Safety

The voice assistant can act on your PC. What it can and cannot do:

- **Exact phrases run as soon as they are recognized**, so a misheard word can open the wrong program or press a key. The risky ones ask first: `close <app>`, `type <text>` and `lock` wait for you to say "confirm" (or "cancel").
- **`open <name>` starts any program on your PATH** that matches what was heard, with no confirmation, when you say it as an exact phrase.
- **Shutdown and restart exist in code but are not reachable by voice.**
- **Gemini can trigger a few actions.** When a phrase is not an exact command, Gemini may call one of six tools: media keys, relative volume, exact volume, screenshot, web search, and open an application. Its requests are treated as untrusted: unknown tools and arguments are refused, values are range-checked, shells and scripting programs cannot be opened, at most three calls run per phrase, and **opening an application always asks you to say "confirm"**. Closing programs, typing, locking and shutting down are not available to Gemini at all.
- **Media mode and personal gestures** can only run the same short list of media actions (play/pause, next, previous, volume, mute, screenshot).
- **HUD modes and OS input (Air mouse, Presenter):** Modes that control the PC shrink the app to a small 320x180 HUD window in the corner. The HUD has the `WS_EX_NOACTIVATE` style so it never takes focus away from other apps. Injected mouse and keyboard actions go through a `SafeInput` wrapper enforcing rate limits (120 mouse events/s, 5 key presses/s), coordinate clamping, and an allow-list of safe navigation keys. A global panic key (**F12**, checked via `GetAsyncKeyState`) works without window focus to immediately halt OS input and restore the full window. Windows blocks injected input to elevated (administrator) windows.
- **A microphone and webcam are always on while it runs.** Photos are saved locally. When Gemini is enabled, any spoken phrase that is not an exact command is sent to Google.
- **Push-to-talk voice bridge:** Uses Google Web Speech (`recognize_google`) only while the indicator is shown (max 6s per trigger). Audio is never stored to disk. Bridge commands navigate and control app state only, and cannot run OS commands.
- **AI Drawing uploads (Game and Canvas Identify):** Drawings are never sent to Gemini without explicit user opt-in (`ai_drawings_consent` setting, prompted before the first game round). In Friend mode or when consent is denied, judging is performed locally with zero network calls.

Use it on a machine you can afford to experiment on, and close important work first.

## Testing

The tests need no webcam, microphone, speaker or API key: `python -m pytest tests` (about 20 seconds). They cover the voice commands, the gesture core, pinch and selection logic, smoothing, shape recognition, Camera mode, the tutorial, calibration, preferred hand, settings, sounds, and the whole app driven by scripted synthetic hands (menu, drawing, undo, save, photos), plus a per-frame time budget so the Canvas screen cannot quietly become slow again. What they cannot cover is how the thresholds feel on a real hand.

## Project status

This is a working but experimental project.

- **Peace-sign photo gesture:** fixed. The finger-spread check now scales with hand size instead of using a pixel value.
- **Windows only.** Volume control, process handling and locking use Windows APIs.
- **Dependencies:** `torch`, `torchvision`, `transformers` and other unused packages were removed from `requirements.txt`.
- **One codebase:** `main.py` runs on the generation-2 core. The old single-hand app is in `archive/`. The voice assistant is the original one (with the safety fixes), wrapped by the new app. The pinch and hold thresholds were set without a real hand to tune against, so adjust them in `interaction.py` and `gesture_app.py` if they feel off.
- **Speed:** the app's own work per frame is about 3 ms in the menu and 3 to 8 ms in Canvas (it was 38 ms in Canvas). Hand tracking (about 17 ms) is now the biggest cost, and the camera itself delivers 30 frames per second, so that is the ceiling. Cursor smoothing uses a One Euro filter: steady when your hand is still, with about 13 times less lag than the old fixed filter when it moves fast. Tracking runs on a 640-pixel-wide copy of the frame.
- **Personal gestures are best-effort:** a pose is matched by distance to your recorded samples (threshold 0.18 in hand-size units, set in `gesture_trainer.py`). Record in the lighting and distance you will use, and pick poses that look clearly different from each other. The screen warns when a new pose looks like an existing one.
- **Roadmap features completed:** Desktop Air Mouse, Presenter mode HUD, Two-hand Canvas pinch zoom and pan, Pictionary-style AI Drawing game, and Voice-Gesture Bridge.
- **Gemini:** uses the `google-genai` SDK through `gemini_client.py`. Set `GEMINI_MODEL` in `.env` to change the model (default `gemini-2.5-flash`).
- **Risky voice commands ask first:** `close`, `type` and `lock` wait for you to say "confirm" (or "cancel").
- **`CHANGES_AFTER_GITHUB_VERSION.md`** is a development note about local commits and is not user documentation.
- **CI:** a GitHub Actions workflow (`.github/workflows/tests.yml`) runs the tests on push.

## Troubleshooting

| Symptom | Likely cause | Fix |
| :--- | :--- | :--- |
| `pip install` fails on `pyaudio` | No compiler or wheel on Windows | Install a prebuilt wheel (see [Quickstart](#quickstart)). |
| `AttributeError` about `mp.solutions` | A newer MediaPipe without the legacy API | Install MediaPipe 0.10.x. |
| The cursor is jumpy or lags | Poor light or a busy CPU | Improve lighting and close other heavy apps. |
| Hand not detected | Hand is too small, too far or in low light | Move closer to the camera and keep the whole hand in view. |
| Voice commands are ignored | Microphone not found or the speech service is unreachable | Check the default microphone and your connection, and look at `voice_assistant.log`. |
| "AI service is not available" | `GEMINI_API_KEY` missing | Add a key to `.env`. |
| "Authentication error" | The key in `.env` is invalid, expired or revoked (Google replies `API_KEY_INVALID`) | Create a new key in Google AI Studio and replace it in `.env`. |

## Documentation

| Document | Purpose |
| :--- | :--- |
| [METHODOLOGY.md](METHODOLOGY.md) | Gesture thresholds, smoothing, shape recognition and the voice command pipeline |
| [docs/plan/](docs/plan/README.md) | Implementation plan for the remaining features, written so AI agents can pick up one feature each |
| [CHANGES_AFTER_GITHUB_VERSION.md](CHANGES_AFTER_GITHUB_VERSION.md) | Development note about local changes |

## Contributing

Issues and pull requests are welcome. Please keep changes small, never commit keys, and describe how you tested a gesture or voice change, since there is no automated test suite.

## License

Released under the MIT License. See [LICENSE](LICENSE).
