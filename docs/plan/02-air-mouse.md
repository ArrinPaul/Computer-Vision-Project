# Feature 3: Desktop air mouse

Control the **real Windows cursor** with your hand: move, left click, drag, right click, scroll.

**Size:** large. **Depends on:** I1 (`01-hud-window-and-input.md`). R0 recommended.
**Risk level: high** (it moves the real mouse and clicks). Read "Safety" before writing code.

## User-facing behavior

* New menu tile **"Air mouse"**. Selecting it shrinks the app to a small always-on-top HUD
  (bottom-right, 320x180) showing the camera, the hand skeleton and a status line. The main
  interface disappears; the real desktop is usable.
* On entry the mouse is **disengaged**: the hand does nothing to the real cursor.
* **Engage (clutch):** hold an open palm for 1.0 s. The HUD turns green ("ENGAGED"). A short cue
  plays.
* **Disengage:** hold a closed fist for 0.7 s, or lose the hand for 0.5 s, or touch the physical
  mouse (see Safety), or press the panic key (F12).
* While engaged:
  * **Move:** index fingertip, mapped through the calibrated active area to the full primary
    screen, smoothed (One Euro).
  * **Left click:** pinch thumb + index and release quickly (< 0.35 s).
  * **Drag:** pinch and hold (>= 0.35 s) then move; releasing the pinch releases the button.
  * **Right click:** pinch thumb + **middle** finger and release.
  * **Scroll:** make a peace sign (index + middle up) and move the hand up/down; speed
    proportional to movement.
* **Exit the mode:** F12 (panic), or hold **two open palms** (both hands) for 1.5 s. Exiting
  restores the full window and releases every mouse button.

## Non-goals (v1)

* Multi-monitor (primary monitor only), keyboard input, double-click gesture (two quick clicks
  work), middle click, zoom gestures, scrolling horizontally.
* Controlling elevated (administrator) windows (Windows blocks injected input to them).
* Auto-calibration of the area; reuse the existing calibration (`settings.active_area`).

## Safety (all of these are requirements, each needs a test)

1. **Disengaged by default** on every entry. No event is sent while disengaged.
2. **Hand lost >= 0.5 s** -> `release_all()` and disengage. Also release on any exception and on mode
   exit (`finally`).
3. **Panic key F12** (global, via `foreground.key_is_down(PANIC_VK)`) exits the mode at once.
4. **User takeover detection:** after each `move_to(x, y)` remember the commanded position. If the
   real cursor (`cursor_pos()`) differs from it by more than 25 px for 3 consecutive frames, someone
   else is moving the mouse: disengage immediately and show "Mouse taken over".
5. **No click within 0.5 s of engaging**, and no click while the cursor is still moving fast
   (speed above a threshold) to avoid accidental clicks while traveling.
6. **Never sends keyboard events** (the `SafeInput` wrapper from I1 has no text input at all).
7. **Rate limit** from `SafeInput` (120 events/s).
8. **Click anchoring** (see below) so pinching does not move the target.
9. The mode must be impossible to enter if `InputBackend.available` is False; show a message instead.
10. Document in the README Safety section: what it can do, how to stop it (F12, fist, take the
    mouse), and that it cannot control admin windows.

## Design

### New files

* `air_mouse.py`: **pure logic**, no OS calls. Takes hands, a backend and `now`.
* `screens/air_mouse.py` (or a `_step_air_mouse` in `gesture_app.py` if R0 is not done): HUD view,
  mode entry/exit, wiring to `HudWindow` and the panic key.
* Changes: `interaction.PinchDetector` gets a `finger_tip` parameter (default `INDEX_TIP`=8) so a
  thumb-to-middle (12) detector can exist; `settings.py` gets optional keys (below); menu tile; help
  text; `main.py` forwards the panic key (see "Main loop").

### `AirMouse` API

```python
class AirMouse:
    def __init__(self, backend: InputBackend, area: ActiveArea, screen: Tuple[int, int],
                 click_max: float = 0.35, engage_hold: float = 1.0, release_hold: float = 0.7,
                 lost_after: float = 0.5, takeover_px: int = 25): ...
    state: str          # "disengaged" | "engaged"
    status: str         # short text for the HUD ("ENGAGED", "Hold palm to engage", "Mouse taken over", ...)
    def update(self, hands: List[HandState], now: float) -> None
    def stop(self) -> None            # release_all + disengage (idempotent)
    def wants_exit(self) -> bool      # two-palm exit gesture satisfied
```

Internals: a `PinchDetector` for thumb-index and one for thumb-middle **per tracked hand id**
(do not reuse the app's primary-hand `self.pinch`); a `CursorSmoother` tuned for screen pixels
(start with `min_cutoff=1.0, beta=0.007`; **tune on a real machine**, a 1920x1080 screen moves
about 1.5x more pixels per unit of hand movement than the 1280x720 UI).

### Gesture details

* **Primary hand** = the preferred hand if visible, else the most confident; keep following the
  same hand id (same rule as `GestureApp._primary_hand`).
* **Click vs drag:** on pinch start, `mouse_down("left")` is **deferred**; if the pinch ends within
  `click_max`, send a down+up (click). If it lasts longer, send `mouse_down` at the anchored position
  and then follow the hand until release (drag).
* **Click anchoring:** pinching changes the fingertip position. Keep a 150 ms history of the smoothed
  cursor; on pinch start use the position from ~120 ms earlier, and freeze the cursor at that
  position until the pinch has lasted `click_max` or the hand has moved more than 0.03 (normalized)
  since the start (then it is a drag).
* **Right click:** same logic with the thumb-middle detector; always a click, never a drag.
* **Scroll:** while the pose is PEACE, `scroll(clicks)` where `clicks = round(dy_normalized * gain)`
  accumulated with a remainder so slow movement still scrolls; cap at 5 clicks per call.
* **Palm engage / fist release:** use `hand.pose` (OPEN_PALM / CLOSED_FIST) held continuously; any
  other pose resets the timer. Require the pose to be absent for 0.3 s between engage and the next
  release (avoid engage-then-instant-release when a palm closes into a fist).
* **Exit:** two hands both OPEN_PALM for 1.5 s -> `wants_exit()`.

### HUD view

A compact 320x180 render (draw it at 640x360 and let the window scale): camera feed dimmed, hand
skeleton, big status text ("ENGAGED" green / "PAUSED" amber), a tiny legend ("palm = start, fist =
stop, F12 = exit"), the current mapped cursor as a dot. Reuse `hand_overlay`. Keep the per-frame
cost small.

### Main loop

`main.py` must, while the air-mouse mode is active: call `HudWindow.enter()` once, poll
`key_is_down(PANIC_VK)` each frame and call `app.stop_hud_mode()`, and **always** restore the window
in `finally`. Keep this behind an app-level API (`app.hud_mode_active`, `app.stop_hud_mode()`),
not scattered conditions in `main.py`.

### Settings (optional, validated in `settings.py`)

`air_mouse_gain` (float 0.5 to 2.0, default 1.0) scales cursor speed.
`air_mouse_scroll_gain` (default 1.0). Only add them if tuning needs them.

## Tasks (in order)

1. Extend `PinchDetector` with `finger_tip`; add tests; keep existing tests green.
2. Write `air_mouse.py` with tests using `FakeInput` (no GUI).
3. Add the screen/HUD wiring and the menu tile; app-level tests with `FakeInput` and a fake
   `HudWindow` (assert enter/leave calls and that `release_all` runs on exit and on exceptions).
4. Wire `main.py` (panic key poll, restore in `finally`).
5. Render the HUD to PNG (engaged and paused) and look at it.
6. README: feature row, gestures table, Safety paragraph, "HUD modes" paragraph.
7. Manual QA on a real machine using the checklist below; record results honestly.

## Tests (named, all with fakes and injected time)

* `test_no_events_while_disengaged` (move hand, pinch, peace: zero backend events).
* `test_palm_hold_engages_and_fist_hold_disengages`, `test_pose_flicker_resets_hold`.
* `test_mapping_corners`: hand at each corner of the active area -> corresponding screen corner;
  hand outside the area clamps.
* `test_click_is_down_up_at_anchored_position`; `test_click_not_sent_when_pinch_is_long_it_becomes_drag`;
  `test_drag_follows_hand_and_releases`.
* `test_pinch_shift_does_not_move_the_click_target` (fingertip jumps 40 px during the pinch; the click
  lands at the pre-pinch position).
* `test_right_click_uses_thumb_middle`; `test_scroll_with_peace_sign_accumulates_remainder`.
* `test_hand_lost_releases_buttons_and_disengages` (including mid-drag: a `mouse_up` must be sent).
* `test_user_takeover_disengages` (fake cursor position moved by "the user").
* `test_no_click_within_half_second_of_engaging`; `test_no_click_while_moving_fast`.
* `test_panic_stops_and_releases`; `test_exception_in_update_still_releases` (use try/finally in the
  screen code and test the screen).
* `test_two_palm_exit`.
* `test_rate_limit_applies` through `SafeInput`.
* `test_entry_refused_when_backend_unavailable`.
* Sabotage each safety rule above and confirm a test fails.
* Per-frame budget: `AirMouse.update` under 1 ms with 2 hands.

## Acceptance criteria

- [ ] Every Safety item has a passing test and a recorded sabotage check.
- [ ] All tests pass; the suite never touches the real OS.
- [ ] Rendered HUD images reviewed (engaged, paused, taken-over).
- [ ] README and in-app help text updated.
- [ ] **Manual QA by a human on a real machine** (cannot be done by an agent without a camera and a
      display): see checklist.

## Manual QA checklist (human)

1. Enter the mode: HUD appears bottom-right, desktop usable, nothing moves.
2. Engage with palm: cursor follows the hand; corners of the screen reachable after calibration.
3. Click a desktop icon 20 times: at least 18 land on the intended target (record the miss count).
4. Drag a window by its title bar; drop it; the button is released.
5. Right click opens a context menu; scroll a long web page with the peace sign.
6. Move the physical mouse: the mode disengages. Cover the camera: it disengages after 0.5 s.
7. F12 from inside another app exits and restores the window; no mouse button stays down.
8. Measure latency: hand movement to cursor movement feels under about 100 ms.

## Risks and open questions

* **Click accuracy is the make-or-break issue.** Anchoring may need tuning (history length, freeze
  time). Keep the numbers in one constants block.
* Fingertip jitter at 1920x1080 is more visible; tune `min_cutoff`/`beta`; consider a small dead zone
  (2 to 3 px) while stationary.
* Windows may show a SmartScreen/UAC overlay that ignores input: not controllable, documented.
* Open: add a visible on-screen cursor marker (a second cursor) while engaged? Default: no.
