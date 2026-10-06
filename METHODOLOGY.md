# Methodology

How the project turns webcam frames into gestures, how it smooths and maps your fingertip to the screen, how it recognizes a drawn shape, and how spoken commands are checked and run. Everything here is implemented in the Python files at the repository root.

[← Back to README](./README.md)

## Contents

1. [Hand tracking](#1-hand-tracking)
2. [Gesture rules](#2-gesture-rules)
3. [Cursor mapping and smoothing](#3-cursor-mapping-and-smoothing)
4. [Clicking and hovering](#4-clicking-and-hovering)
5. [Camera mode](#5-camera-mode)
6. [Shape recognition](#6-shape-recognition)
7. [Voice pipeline](#7-voice-pipeline)
8. [Limitations](#8-limitations)

---

## 1. Hand tracking

Landmarks come from MediaPipe Hands with these settings: one hand at most, detection confidence 0.7, tracking confidence 0.5 and model complexity 1. Each frame gives 21 landmarks with coordinates **normalized to the image**, so $x$ and $y$ are between 0 and 1 whatever the camera resolution. The capture size is requested as 1280 by 720.

A few indices are used throughout: wrist 0, thumb tip 4 (joint 3), index tip 8 (joint 6), middle tip 12 (joint 10), ring tip 16 (joint 14) and pinky tip 20 (joint 18).

A hand is ignored if it is too small to be reliable, which is when the wrist-to-middle-fingertip distance is under 0.02.

## 2. Gesture rules

Gestures are simple geometric rules on the landmarks.

**Finger up.** For the four fingers, a finger counts as up when its tip is *higher on screen* than its middle joint, so the tip's $y$ is smaller than the joint's $y$. For the thumb, the comparison is on $x$ and depends on whether it is a left or right hand.

**Pinch.** The distance between the thumb tip and the index tip, in normalized units:

$$d = \sqrt{(x_{\text{thumb}} - x_{\text{index}})^2 + (y_{\text{thumb}} - y_{\text{index}})^2}$$

A pinch is detected when $d < 0.04$. Its confidence rises as the fingers get closer:

$$\text{confidence} = \min\bigl(1,\ \max(0.5,\ 1 - d / 0.04)\bigr)$$

**Point.** The index finger is up and the middle, ring and pinky fingers are down, with a fixed confidence of 0.9.

**Priority.** Each frame is classified in order: pinch first, then point, otherwise "open hand" with confidence 0.5. The distance is not divided by hand size, so a pinch is easier to trigger when the hand is far from the camera and harder when it is very close.

**Stable gesture.** Before a gesture is treated as real, the same gesture must appear in the last 3 frames with confidence of at least 0.7, within a 2-second window.

## 3. Cursor mapping and smoothing

The index fingertip's normalized position is clamped to [0, 1] and scaled to the window:

$$x_{\text{screen}} = \mathrm{round}(x_{\text{norm}} \cdot W),\qquad y_{\text{screen}} = \mathrm{round}(y_{\text{norm}} \cdot H)$$

Jitter is reduced with exponential smoothing. Each new position is blended with the previous smoothed one:

$$p_t = \alpha\,x_t + (1 - \alpha)\,p_{t-1},\qquad \alpha = \max\!\left(0.1,\ \frac{0.3}{s}\right)$$

where $s$ is the window scale factor (1.0 at the default size). A smaller $\alpha$ means a steadier but slower cursor. The pinch threshold, the click cooldown and the icon hit areas also scale with $s$ so the interface works at other window sizes.

## 4. Clicking and hovering

**Click on release.** A click fires when a pinch **ends**, not when it starts, and only if the pinch lasted more than 0.1 seconds. After a click there is a cooldown of about 0.5 seconds (scaled with the window), so one pinch cannot fire twice and quick accidental pinches are ignored.

**Hover to activate.** Keeping the cursor over an icon for `HOVER_TIME` = 2 seconds activates it, with a progress ring drawn while you wait. The icon's hit area extends 20 pixels beyond its drawn size.

## 5. Camera mode

- **Position smoothing** uses a weighted average of the last three positions with weights 0.5, 0.3 and 0.2 (newest first).
- **Capture.** Holding the peace sign for 0.8 seconds starts a 3-second countdown, then a clean frame without the interface is saved to a timestamped folder `album/session_YYYYMMDD_HHMMSS/`, with a `session_info.txt` summary. Captures are at least 1 second apart.
- **Thumbs up** toggles continuous capture on a rising edge.

**Known bug.** The peace-sign test requires $|x_{\text{index}} - x_{\text{middle}}| > 30$, but the landmarks passed to this module are normalized (0 to 1). That value can never exceed 30, so the test is always false and capture by gesture never starts. Converting the landmarks to pixels, or changing the threshold to a normalized value such as 0.03, would fix it. Thumbs up is a pure $y$ comparison and is not affected.

## 6. Shape recognition

Canvas mode recognizes a finished drawing with OpenCV contour geometry, not machine learning. The pipeline is:

1. Convert the drawing layer to grayscale and find the external contours.
2. Take the **largest** contour by area $A$. If $A < 500$ pixels, return "small shape".
3. Compute these features, with $P$ the perimeter:

$$\text{circularity} = \frac{4\pi A}{P^2},\qquad \text{solidity} = \frac{A}{A_{\text{convex hull}}},\qquad \text{aspect} = \frac{w}{h}$$

   The contour is also simplified with the Douglas-Peucker algorithm using $\varepsilon = 0.02\,P$, and the number of remaining vertices $V$ is counted.

4. Apply these rules in order, and the first match wins:

| Order | Rule | Result | Confidence |
| :---: | :--- | :--- | :---: |
| 1 | circularity $> 0.7$ | circle | $\min(0.9,\ \text{circularity})$ |
| 2 | $V = 3$ | triangle | 0.8 |
| 3 | $V = 4$ and $0.8 \le \text{aspect} \le 1.2$ | square | 0.85 |
| 4 | $V = 4$ otherwise | rectangle | 0.8 |
| 5 | $V > 6$ and circularity $> 0.5$ | star | 0.7 |
| 6 | solidity $< 0.8$ | complex shape | 0.6 |
| 7 | anything else | polygon | 0.5 |

5. A result with confidence above 0.7 is shown immediately. Weaker results are shown as they are.

**Caching.** The canvas is hashed from the row indices of its first 100 drawn pixels, and an unchanged hash reuses the last result. Because the hash uses only the row numbers of the first 100 drawn pixels, two different drawings whose first 100 pixels fall on the same rows can collide and show a stale result.

**Disabled ML path.** A neural-network classifier using `torch` is present but commented out. Shape recognition is purely the rules above, so the project's `torch`, `torchvision` and `transformers` dependencies are not used.

Drawing itself is smoothed with a weighted average of the last two points (70% newest, 30% previous).

## 7. Voice pipeline

1. **Listen.** Speech is captured from the microphone with a timeout of 5 seconds and a phrase limit of 10 seconds (`voice_config.json`) and sent to Google's web speech-recognition service through the SpeechRecognition library (`recognize_google`), so your audio leaves the machine. The microphone is calibrated for ambient noise first.
2. **Sanitize.** Non-printable characters are removed and whitespace trimmed.
3. **Validate.** A command is treated as a PC command only if its **first word contains** one of an allow-list of verbs: `search`, `google`, `open`, `close`, `volume`, `mute`, `play`, `pause`, `next`, `previous`, `press`, `type`, `move`, `click`, `scroll`, `screenshot` and `lock`. Anything else goes to the language model.
4. **Run.** Matching is by substring on the rest of the phrase. For example `open notepad` starts Notepad from a small list of known names, and any other name is passed to the operating system as a program to launch. `close <name>` ends every process with that name. `set volume to N` accepts only whole numbers from 0 to 100.
5. **Ask.** Everything else is sent to Gemini (`gemini-1.5-flash`) with a short prompt. The same question asked again within 60 seconds returns the cached reply. Without a key, a set of canned replies is used.
6. **Speak.** Replies are read aloud with gTTS (with a cache), pyttsx3 or Windows SAPI.

Shutdown and restart methods exist in `system_controller.py` but are **not** in the allow-list, so they cannot be triggered by voice. Gemini's reply is only spoken and is never parsed into commands.

## 8. Limitations

- **Gesture thresholds are fixed** and were chosen by hand. They are in normalized units, so they behave differently depending on how far you sit from the camera and are not adapted to the user.
- **The peace-sign photo gesture cannot trigger** (§5).
- **Shape recognition is crude.** It recognizes a handful of clean shapes. Rough or open strokes usually come out as "polygon" or "complex shape", and its confidence values are fixed constants, not probabilities.
- **No confirmation for voice commands**, and speech-recognition mistakes can run the wrong command. See the README's Safety section.
- **Windows only** because of the volume, process and lock-screen code.
- **No evaluation** of gesture accuracy, latency or recognition quality has been recorded.
