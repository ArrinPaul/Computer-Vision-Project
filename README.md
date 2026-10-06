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
| **Hand tracking** | Tracks one hand (21 landmarks) from the default webcam, with position smoothing and a short gesture history |
| **Gesture menu** | A menu with Voice Assistant, Camera and Canvas icons. Hover for 2 seconds to activate, or pinch to click. Every mode has a return button in the top-left corner. |
| **Camera mode** | Intended: a peace sign (held briefly) starts a 3-second countdown and saves a photo, and a thumbs up toggles continuous capture. Photos go into a timestamped session folder under `album/`. The peace-sign detector currently cannot trigger (see [Project status](#project-status)). |
| **Canvas (paint) mode** | Air drawing with a six-color palette, plus shape recognition for circles, triangles, squares, rectangles and a few other outlines |
| **Voice assistant** | Speech recognition, spoken replies (gTTS, pyttsx3 or Windows SAPI), a fixed set of PC commands and Gemini answers to general questions |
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

Press `q` in the window to quit. `d` toggles a debug overlay.

Notes on installing:

- `pyaudio` often fails to install with pip on Windows. If it does, install a prebuilt wheel (for example `pip install pipwin` and then `pipwin install pyaudio`).
- The project uses MediaPipe's `mp.solutions.hands` API, which works with MediaPipe 0.10.x. Newer releases may remove it.
- `torch`, `torchvision` and `transformers` are in `requirements.txt` but the current code does not use them (see [Project status](#project-status)). You can skip them to save several gigabytes.

## How it works

```mermaid
flowchart LR
    CAM[Webcam] --> HT[HandTracker<br/>MediaPipe landmarks]
    HT --> G[Gesture logic<br/>pinch · point · peace · thumbs up]
    G --> M[Main menu<br/>hover or pinch to choose]
    M --> C[Camera module]
    M --> P[Canvas module]
    M --> V[Voice assistant]
    V --> S[Speech recognition]
    S --> CP[Command processor<br/>allow-list]
    S --> LLM[Gemini]
    CP --> SYS[System controller<br/>apps · keys · volume]
    V --> TTS[Text to speech]
```

1. `main.py` reads frames, flips them like a mirror, and asks `HandTracker` for hand landmarks.
2. The fingertip position is scaled to the window and smoothed, and gestures are detected from landmark distances.
3. The menu hands control to one module. Each module gets the frame and the landmarks and draws its own interface.
4. The voice assistant listens, then either runs a recognized PC command or sends the question to Gemini and speaks the answer.

The thresholds, smoothing and shape-recognition rules are explained in [METHODOLOGY.md](./METHODOLOGY.md).

## Gestures and voice commands

**Gestures**

| Gesture | How | Effect |
| :--- | :--- | :--- |
| Move cursor | Point with the index finger | Cursor follows your fingertip |
| Click | Pinch thumb and index finger together briefly | Selects what is under the cursor |
| Activate | Hover over an icon for 2 seconds | Opens that mode |
| Take a photo | Peace sign, held briefly (Camera mode) | Countdown, then saves a photo. **Currently not detected, see Project status.** |
| Continuous capture | Thumbs up (Camera mode) | Toggles it on or off |

**Voice commands** (the command must start with one of these words; others go to Gemini)

`search for ...`, `google ...`, `open <app>`, `close <app>`, `volume up`, `volume down`, `set volume to <0-100>`, `mute`, `play`, `pause`, `next`, `previous`, `press <key>`, `type <text>`, `move mouse <direction>`, `click` (or `right click`), `scroll up` or `scroll down`, `screenshot` and `lock`.

## Configuration

| Setting | Where | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `.env` | Enables Gemini answers. Without it the assistant gives canned replies. |
| `voice_config.json` | project root | Speech timeout (5 s), phrase limit (10 s), hover timeout (1.5 s), activation radius (100 px), text-to-speech language and cache size, retry settings, continuous listening and TTS preferences |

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
├── main.py              Entry point, main menu, cursor and click logic
├── hand_tracker.py      MediaPipe wrapper and gesture detection
├── camera_module.py     Photo capture mode
├── canvas_module.py     Canvas (paint) mode and shape recognition
├── voice_assistant.py   Speech in and out, command processing, Gemini replies
├── llm_service.py       Gemini client with a short response cache
├── system_controller.py Windows actions: apps, keys, mouse, volume, lock
├── ui_theme.py          Colors and drawing helpers
├── utils.py             Icon loading and small helpers
├── voice_config.json    Voice assistant settings
├── assets/              Menu icons
├── album/               Per-session photo folders
├── *_old.py, hand_tracker_new.py   Earlier versions kept for reference
└── LICENSE
```

## Safety

The voice assistant can act on your PC, so treat it like a remote control with no confirmation step.

- **Commands run as soon as speech is recognized.** A misheard word can open or close the wrong program, press keys or type text into whatever window is focused.
- **`close <app>` kills any process with that name**, without saving its work. **`open <name>` tries to start any program on your PATH** that matches what was heard.
- **Shutdown and restart exist in code but are not reachable by voice.** The command allow-list does not include them.
- **Gemini answers are only spoken, never executed.** The model's reply is not turned into PC commands.
- **A microphone and webcam are always on while it runs.** Photos are saved locally. Questions are sent to Google when Gemini is enabled.

Use it on a machine you can afford to experiment on, and close important work first.

## Testing

There are no automated tests. All modules compile with `python -m py_compile`, but the app needs a webcam, a microphone and Windows to run, so behaviour has only been checked by hand.

## Project status

This is a working but experimental project (about 6,000 lines of Python).

- **The peace-sign photo gesture cannot trigger.** `camera_module.py` receives landmarks in normalized units (0 to 1), but the peace-sign check requires the index and middle fingertips to be more than 30 apart, which only makes sense in pixels. It can never be true, so photos cannot be taken by gesture until the threshold is converted to normalized units or the landmarks are converted to pixels. The thumbs-up check does not have this problem.
- **Windows only.** Volume control, process handling and locking use Windows APIs.
- **Unused heavy dependencies.** `torch`, `torchvision` and `transformers` are installed but the machine-learning branch of shape recognition is commented out. Recognition uses OpenCV contours only.
- **Duplicate files.** `hand_tracker_new.py` is almost identical to `hand_tracker.py`, and `*_old.py` files are earlier versions. `main.py` uses `hand_tracker.py`.
- **Gemini model name** `gemini-1.5-flash` is hard-coded and may need updating if Google retires it.
- **No confirmation for risky voice commands** (see [Safety](#safety)).
- **`CHANGES_AFTER_GITHUB_VERSION.md`** is a development note about local commits and is not user documentation.
- **No tests or CI.**

## Troubleshooting

| Symptom | Likely cause | Fix |
| :--- | :--- | :--- |
| `pip install` fails on `pyaudio` | No compiler or wheel on Windows | Install a prebuilt wheel (see [Quickstart](#quickstart)). |
| `AttributeError` about `mp.solutions` | A newer MediaPipe without the legacy API | Install MediaPipe 0.10.x. |
| The cursor is jumpy or lags | Poor light or a busy CPU | Improve lighting and close other heavy apps. |
| Hand not detected | Hand is too small, too far or in low light | Move closer to the camera and keep the whole hand in view. |
| Voice commands are ignored | Microphone not found or the speech service is unreachable | Check the default microphone and your connection, and look at `voice_assistant.log`. |
| "AI service is not available" | `GEMINI_API_KEY` missing or invalid | Add a valid key to `.env`. |

## Documentation

| Document | Purpose |
| :--- | :--- |
| [METHODOLOGY.md](METHODOLOGY.md) | Gesture thresholds, smoothing, shape recognition and the voice command pipeline |
| [CHANGES_AFTER_GITHUB_VERSION.md](CHANGES_AFTER_GITHUB_VERSION.md) | Development note about local changes |

## Contributing

Issues and pull requests are welcome. Please keep changes small, never commit keys, and describe how you tested a gesture or voice change, since there is no automated test suite.

## License

Released under the MIT License. See [LICENSE](LICENSE).
