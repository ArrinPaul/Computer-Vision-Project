# Contributing to Mark 1 Hand Gesture Interaction Jarvis

Thank you for your interest in contributing to this project! This document outlines testing conventions, safety requirements, and development guidelines.

---

## 1. Safety and Conservative Development

This repository contains critical gesture and system interaction logic.
Always adhere to these core rules:

- **Never perform destructive operations without explicit approval:** Do not delete files, directories, tests, documentation, or assets without authorization.
- **Prefer surgical changes:** Minimal diffs, localized edits, preserving comments and formatting.
- **Never commit secrets:** Never commit `.env`, `settings.json`, `custom_gestures.json`, or log files.
- **Verify before implementing:** Consult architecture and documentation before introducing new patterns.

---

## 2. Environment and Prerequisites

- **Operating System:** Windows 10 or 11.
- **Python:** 3.9 through 3.12 (Python 3.14 supported for core cv2/mediapipe/pytest).
- **Core Dependencies:**
  ```bash
  pip install -r requirements.txt
  pip install -r requirements-dev.txt
  ```

---

## 3. Running Tests

All unit, screen, and integration tests run entirely without requiring a physical webcam, microphone, speakers, or an active Gemini API key:

```bash
# Run the full test suite
python -m pytest tests -q

# Run a specific test module
python -m pytest tests/test_voice_bridge.py -v
```

### Test Architecture

- **`tests/app_harness.py`:** Provides `AppTestCase`, instantiating the full application with mocked audio (`FakeSound`), mocked speech recognition (`FakeSpeechRecognizer`), and synthetic media actions (`FakeMediaActions`).
- **`tests/hand_fixtures.py`:** Generates synthetic 21-landmark MediaPipe hand states (`make_hand_at`, `make_state`), enabling deterministic scripted testing of hover, pinch, dwell, and gesture transitions.

---

## 4. Verification Discipline (Sabotage Testing)

When developing a new feature or safety gate:
1. Write the positive test verifying the intended behavior.
2. **Sabotage test:** Deliberately break the safety gate or threshold (e.g., skip consent check, allow OS tools in bridge mode, leak secret words into prompts) and verify that a test fails.
3. Fix the sabotage and commit cleanly.

---

## 5. Coding Conventions

- **Modular Screens:** Screens reside in `screens/` and subclass `screens.base.Screen`.
- **Pure Logic vs UI:** State machines and mathematical models (e.g. `game_mode.py`, `words.py`, `canvas_view.py`) remain separated from OpenCV and UI drawing logic.
- **Rate Limits and Clamping:** All user-injected OS actions must pass through `InputBackend` and respect allow-lists and rate limits.
- **Global Panic Key:** Any mode controlling OS input (Air Mouse, Presenter) must support the global **F12** panic key.
