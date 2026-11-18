# Methodology

How the project turns webcam frames into touchless interface actions: tracking, filtering, gestures, calibration, desktop input, computer vision shape recognition, game mechanics, and the voice command pipelines.

[← Back to README](./README.md)

---

## Contents

1. [Hand Tracking and Landmark Geometry](#1-hand-tracking-and-landmark-geometry)
2. [Filtering and Smoothing (One Euro Filter)](#2-filtering-and-smoothing-one-euro-filter)
3. [Gesture Detection and Invariant Thresholds](#3-gesture-detection-and-invariant-thresholds)
4. [Active-Area Calibration](#4-active-area-calibration)
5. [Selection and Interaction (Dwell and Pinch)](#5-selection-and-interaction-dwell-and-pinch)
6. [Desktop Air Mouse and OS Input](#6-desktop-air-mouse-and-os-input)
7. [Presenter HUD Mode](#7-presenter-hud-mode)
8. [Two-Hand Canvas Zoom and Pan](#8-two-hand-canvas-zoom-and-pan)
9. [Shape Recognition and AI Fallback](#9-shape-recognition-and-ai-fallback)
10. [Pictionary-Style AI Drawing Game](#10-pictionary-style-ai-drawing-game)
11. [Personal Gestures (Custom Poses)](#11-personal-gestures-custom-poses)
12. [Voice Pipeline and Voice-Gesture Bridge](#12-voice-pipeline-and-voice-gesture-bridge)
13. [Idle Detection and Auto-Pause](#13-idle-detection-and-auto-pause)
14. [Safety, Rate Limits, and Consent Gates](#14-safety-rate-limits-and-consent-gates)

---

## 1. Hand Tracking and Landmark Geometry

Tracking uses **MediaPipe Hands** (Tasks API / Solutions wrapper) processing up to two hands at 30 FPS.
- Resolution: default capture is 1280x720. For tracking throughput, frames are downscaled to 640px width before inference.
- Landmarks: 21 landmarks $(x, y, z)$ normalized to $[0, 1]$.
- Hand scale metric: $S_{\text{hand}} = \sqrt{(x_9 - x_0)^2 + (y_9 - y_0)^2}$, measured as the distance between the wrist (landmark 0) and the MCP joint of the middle finger (landmark 9). All pinch and spread distances are divided by $S_{\text{hand}}$ to achieve scale invariance across varying distances from the webcam.

---

## 2. Filtering and Smoothing (One Euro Filter)

To eliminate hand jitter during resting postures while maintaining zero perceptible lag during rapid gestures, the app uses adaptive **$1€$ (One Euro) filters** (`OneEuroFilter` in `interaction.py`):

$$\hat{x}_k = \alpha\, x_k + (1 - \alpha)\,\hat{x}_{k-1}$$

$$\alpha = \frac{1}{1 + \frac{\tau}{T_e}},\qquad \tau = \frac{1}{2\pi f_c}$$

$$f_c = f_{c,\text{min}} + \beta\, |\dot{x}_k|$$

- **Cursor navigation:** $f_{c,\text{min}} = 1.2\text{ Hz}$, $\beta = 0.02$. Provides stable targeting on small UI buttons without latency during flick motions.
- **Inking brush:** $f_{c,\text{min}} = 2.0\text{ Hz}$, $\beta = 0.03$. Allows fluid stroke drawing with high fidelity.
- **Eraser:** $f_{c,\text{min}} = 1.5\text{ Hz}$, $\beta = 0.02$.

---

## 3. Gesture Detection and Invariant Thresholds

Gestures are classified per frame using scale-invariant geometric relationships:

- **Pinch with hysteresis:**
  $$\text{gap} = \frac{\|(x_{\text{thumb\_tip}}, y_{\text{thumb\_tip}}) - (x_{\text{finger\_tip}}, y_{\text{finger\_tip}})\|}{S_{\text{hand}}}$$
  - Engage threshold: $\text{gap} < 0.25$
  - Release threshold: $\text{gap} > 0.40$
  - The hysteresis band $[0.25, 0.40]$ prevents boundary jitter and click flickering.
- **Peace sign (Camera capture):**
  - Index and middle fingers extended.
  - Ring and pinky curled down.
  - Finger spread metric: $\|(x_{\text{index\_tip}}, y_{\text{index\_tip}}) - (x_{\text{middle\_tip}}, y_{\text{middle\_tip}})\| / S_{\text{hand}} > 0.35$.
- **Rock sign (Voice push-to-talk trigger):**
  - Index and pinky fingers extended (`HandPose.ROCK`).
  - Middle and ring fingers curled down.
  - Requires hold duration $\ge 0.6\text{ s}$ and pose confidence $\ge 0.80$. Re-arming requires releasing the pose.
- **Open palm (Eraser & clutch):**
  - All five fingers extended and unpinched.
- **Thumbs up (Continuous capture toggle & presenter arming):**
  - Thumb extended upward, remaining fingers curled.

---

## 4. Active-Area Calibration

Users sit at different distances and have different comfortable ranges of physical motion.
- Active area: defined by a normalized bounding box $[x_{\text{min}}, y_{\text{min}}, x_{\text{max}}, y_{\text{max}}]$ (persisted in `settings.json`).
- 4-corner wizard (`CalibrateScreen`): guides the user to touch top-left, top-right, bottom-right, and bottom-left bounds in comfortable air space.
- Transformation: linear affine clamping and stretching of hand landmarks:
  $$x_{\text{mapped}} = \frac{x_{\text{raw}} - x_{\text{min}}}{x_{\text{max}} - x_{\text{min}}},\qquad y_{\text{mapped}} = \frac{y_{\text{raw}} - y_{\text{min}}}{y_{\text{max}} - y_{\text{min}}}$$

---

## 5. Selection and Interaction (Dwell and Pinch)

Button activation supports dual modalities (`DwellSelector`):
1. **Dwell activation:** Holding the smoothed cursor inside a button rect for $1.5\text{ s}$ fills a circular progress indicator and triggers the button.
2. **Pinch click:** A fresh pinch transition ($\text{pinching} \land \neg\text{prev\_pinching}$) while hovering immediately triggers the action.
3. **Lockout window:** After an activation, a lockout period ($0.7\text{ s}$) suppresses accidental double-activations.

---

## 6. Desktop Air Mouse and OS Input

The Air Mouse controls the Windows desktop cursor system-wide:
- **Clutch engage:** Disengaged by default. Engaging requires holding an open palm in view for $1.0\text{ s}$.
- **Click anchoring:** Left-click triggers on index pinch ($\text{gap} < 0.25$). On pinch-down, cursor coordinates are locked in place for $150\text{ ms}$ or until displacement exceeds a deadzone ($15\text{ px}$), preventing unwanted drag drift during single clicks.
- **Right click:** Middle-finger pinch ($\text{gap}_{\text{middle}} < 0.25$).
- **Scroll mode:** Holding peace sign translates vertical hand motion into smooth OS wheel scroll events.
- **Safety releases:** Disengages clutch immediately on closed fist, hand loss, physical mouse takeover ($>25\text{ px}$ delta), or global **F12** panic key.
- **HUD window:** Shrinks app to a $320\times 180$ window with `WS_EX_NOACTIVATE` style, allowing OS input injection without stealing keyboard/mouse focus from the user's active application.

---

## 7. Presenter HUD Mode

Allows hands-free presentation control of PowerPoint, Google Slides, or PDF viewers:
- **Foreground detection:** Continuously queries `GetForegroundWindow` to identify and verify the target presentation app name displayed on the HUD.
- **Arming gate:** 2-second hold of thumbs-up arms presenter mode. Automatically disarms after $30\text{ s}$ of no hand detection.
- **Slide navigation:** Horizontal swipe right sends `VK_RIGHT` / `VK_NEXT`; horizontal swipe left sends `VK_LEFT` / `VK_PRIOR`.
- **Slide blackout:** Hold closed fist for $1.0\text{ s}$ sends `'b'` (black screen); hold open palm for $1.0\text{ s}$ sends `'w'` (white screen).
- **Global panic:** Global F12 panic key immediately disarms and restores the full window.

---

## 8. Two-Hand Canvas Zoom and Pan

Canvas navigation (`CanvasNavigator` in `canvas_view.py`) supports fluid pinch zoom and pan:
- Both hands pinched simultaneously into ink surface.
- Midpoint tracking: $\mathbf{C} = \frac{1}{2}(\mathbf{p}_1 + \mathbf{p}_2)$ translates the canvas origin.
- Span tracking: $L = \|\mathbf{p}_1 - \mathbf{p}_2\|$ calculates scaling factor:
  $$s_{\text{new}} = s_{\text{old}} \cdot \frac{L_{\text{curr}}}{L_{\text{prev}}}$$
- Zoom range: clamped between $0.5\times$ and $4.0\times$.
- Caching: affine transformation uses cached `cv2.warpAffine` matrices; invalidated only on stroke commits.
- Reset: dedicated `1:1` UI button smoothly restores default scale and pan.

---

## 9. Shape Recognition and AI Fallback

Canvas mode identifies geometric primitives:
1. Contour extraction: computes largest contour area $A$ and perimeter $P$.
2. Metrics:
   $$\text{circularity} = \frac{4\pi A}{P^2},\qquad \text{solidity} = \frac{A}{A_{\text{convex\_hull}}},\qquad \text{aspect} = \frac{w}{h}$$
3. Douglas-Peucker simplification ($\varepsilon = 0.02\, P$) counts vertices $V$.
4. Classification hierarchy:
   - Circularity $> 0.70 \implies \text{circle}$
   - $V = 3 \implies \text{triangle}$
   - $V = 4 \land 0.8 \le \text{aspect} \le 1.2 \implies \text{square}$
   - $V = 4 \land \text{aspect} \text{ outside} [0.8, 1.2] \implies \text{rectangle}$
5. **AI fallback:** If confidence $< 0.70$ and user has opted into `ai_drawings_consent`, an ink-on-white inverted image is processed by Gemini (`AIDrawingAnalyzer`) in a background daemon thread.

---

## 10. Pictionary-Style AI Drawing Game

A complete game mode (`GameSession` in `game_mode.py` and `screens/game.py`):
- Word bank: 80 visual, everyday nouns with pre-compiled synonyms and typo-tolerant string distance (Levenshtein ratio $\ge 0.85$).
- State machine: `INTRO (3s) -> DRAWING (45s) -> GUESSING -> RESULT (4s) -> SUMMARY`.
- Scoring: $100\text{ pts}$ on first guess, $60\text{ pts}$ on second, $30\text{ pts}$ on third, plus a speed bonus of $\lfloor\text{time\_remaining} \times 2\rfloor$ points.
- Privacy & consent: before any game session, a consent modal gates network calls. If denied, the game runs in **Friend Mode**, presenting local judgment buttons (Correct / Skip) with zero external network traffic.
- Word leak protection: prompts sent to Gemini strictly exclude the target word to ensure unbiased model guesses.

---

## 11. Personal Gestures (Custom Poses)

Enables users to record custom hand poses and bind them to PC actions (`gesture_trainer.py`):
- Feature vector: 12-dimensional vector of joint angles and distances normalized by $S_{\text{hand}}$.
- Classification: nearest-neighbor Euclidean distance against recorded training centroids.
- Recognition threshold: distance $< 0.18$.
- Allowed actions: strictly constrained to safe media controls (`media_actions.ACTIONS`).

---

## 12. Voice Pipeline and Voice-Gesture Bridge

Dual-mode voice processing:

### A. Dedicated Voice Assistant (`voice_assistant.py`)
- Push-to-talk speech recognition via `SpeechRecognizer` (Google Web Speech with PyAudio/sounddevice fallback).
- Phrase classification: matches built-in exact verbs or routes to Gemini with `TOOL_SPECS` (`media_control`, `change_volume`, `set_volume`, `take_screenshot`, `web_search`, `open_application`).
- Confirmation gate: high-risk tools (`open_application`, `close`, `type`, `lock`) enforce mandatory spoken confirmation ("confirm").

### B. Voice-Gesture Bridge (`voice_bridge.py`)
- Triggered by holding the **Rock sign** for $0.6\text{ s}$ or pressing the **'V'** key on any non-voice screen.
- Screen-aware command grammar (`parse_command`): routes spoken phrases to the active screen (Canvas, Camera, Media, Game, Navigation). Refuses commands belonging to other screens.
- Isolated Gemini tools: free-form phrases fall back to Gemini via `BRIDGE_TOOL_SPECS` (`app_command`), strictly isolated and disjoint from OS-level control tools.
- Microphone ownership: entering the Voice Assistant mode automatically cancels bridge listening; bridge listening is blocked while Voice Assistant owns the microphone.

---

## 13. Idle Detection and Auto-Pause

When no hand is visible for $8.0\text{ s}$, the app drops processing to an idle loop ($\sim 4\text{ checks/s}$), reducing CPU utilization by $40\%\text{--}70\%$. Tracking resumes immediately upon hand detection.

---

## 14. Safety, Rate Limits, and Consent Gates

- **InputBackend:** Enforces mouse event rate limits ($120\text{ events/s}$), key press rate limits ($5\text{ presses/s}$), and an allow-list of safe navigation keys.
- **Global Panic Key (F12):** Asynchronously halts injected input and restores the main application window without requiring window focus.
- **Explicit Consent:** All drawing uploads to Google Gemini require explicit opt-in stored in `ai_drawings_consent`.
- **Zero Disk Audio:** Microphone audio is streamed for recognition and never written to persistent disk storage.
