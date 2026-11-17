# Feature 7: Presenter mode (slide-show control)

Change slides with hand gestures while another program (PowerPoint, Google Slides in a browser, a PDF
viewer) is in front.

**Size:** small to medium. **Depends on:** I1 (`01-hud-window-and-input.md`). R0 recommended.
**Risk level:** medium (sends real key presses to whatever window has focus).

## Why the original idea was dropped and what replaces it

The first idea was "swipe sends arrow keys". It cannot work as a normal screen of this app, because
keys go to the **focused** window, and while the app's own window is open and focused the keys go to
the app itself, not to the presentation.

Redesign: presenter mode runs as a small **always-on-top HUD that never takes focus** (infrastructure
I1). The presentation keeps focus; the HUD shows which window will receive the keys.

## User-facing behavior

* New menu tile **"Present"**. Selecting it shrinks the app to the HUD (bottom-right) and keeps focus
  on whatever window was in front.
* The HUD shows: "Keys go to: <foreground window title>", the armed/disarmed state, the last action,
  and a legend.
* **Arm / disarm:** hold a thumbs-up for 1.0 s. While disarmed, nothing is ever sent.
* While armed:
  * Swipe **right** -> next slide (`right` key). Swipe **left** -> previous slide (`left` key).
  * Hold a **closed fist** 0.8 s -> toggle black screen (`b`).
  * Hold an **open palm** 0.8 s -> toggle white screen (`w`).
  * Cooldown 0.8 s between any two keys.
* **Auto-disarm** after 30 s with no hand, or when the foreground window title is empty/unknown or
  is this app's own HUD.
* **Exit:** F12 (panic key), or hold both hands open for 1.5 s. Exiting restores the full window.

## Non-goals (v1)

* Starting or ending the slide show (`F5`, `Esc`): **excluded by default** because Esc ends a show
  by accident and F5 can start the wrong thing. Provide an opt-in setting (below) and nothing else.
* A laser pointer (the air mouse could provide this later), speaker notes, timers.
* Detecting which app is "a presentation": the user decides by focusing it.

## Safety (each needs a test)

1. **Armed gate:** no key is sent unless armed. Arming needs a deliberate 1 s thumbs-up.
2. **Key allow-list** (from `SafeInput` in I1): the presenter may only use keys from `ALLOWED_KEYS`
   (`right, left, up, down, pageup, pagedown, home, end, b, w, period`). A configuration or a bug
   that asks for any other key must raise/log and send nothing.
3. **Visible target:** the HUD always shows the foreground window title, so the user sees where keys
   will go. If the foreground window is the HUD/app itself or unknown, do not send keys and show
   "No target window".
4. **Cooldown 0.8 s** and the 5 keys/s limit of `SafeInput`.
5. **Auto-disarm** on no hand 30 s.
6. **Panic key F12** and always-restore-window in `finally`, as in 02.
7. Opt-in extras (default **off**): `presenter_allow_start_keys` (bool) adds `f5` and `esc` to the
   allowed list for this mode only. Validate in `settings.py`. Document the risk in the README.

## Design

* `presenter.py`: **pure logic**:

```python
class Presenter:
    def __init__(self, backend: InputBackend, target_title: Callable[[], str],
                 arm_hold=1.0, key_cooldown=0.8, hold=0.8, auto_disarm=30.0,
                 allow_start_keys=False): ...
    armed: bool
    last_action: str
    status: str
    def update(self, hands, events, now) -> None     # events: GestureEngine swipe events
    def stop(self) -> None
    def wants_exit(self) -> bool
```

* `screens/presenter.py` (or `_step_presenter`): HUD view, mode entry/exit, `HudWindow`, panic key.
* Swipe detection comes from `GestureEngine` events (`swipe_right`, `swipe_left`), exactly like
  `MediaMode` consumes them. Reuse `MediaMode`'s handling pattern and its swipe cooldown logic.
  Do **not** rely on the engine's two-hand events.
* Thumbs-up/fist/palm come from `hand.pose` (`HandPose.THUMBS_UP/CLOSED_FIST/OPEN_PALM`).
* Share the HUD enter/leave/panic plumbing with the air mouse screen (extract a small
  `HudMode` helper in I1 or the first of 02/03 to be built; coordinate in hand-off notes).

## Tasks

1. `presenter.py` + `tests/test_presenter.py` with `FakeInput` and a fake `target_title`.
2. Screen, menu tile, HUD render (PNG check), wiring to the panic key.
3. Settings key `presenter_allow_start_keys` with validation and tests.
4. README (feature row, gestures table, Safety paragraph, "HUD modes").
5. Manual QA (human): PowerPoint slide show, Google Slides in Chrome, a PDF viewer.

## Tests

* `test_nothing_sent_while_disarmed` (swipes, fist, palm: zero events).
* `test_thumbs_up_hold_arms_and_again_disarms`; short thumbs-up does nothing.
* `test_swipe_right_sends_right_and_left_sends_left_when_armed`.
* `test_cooldown_blocks_second_key`.
* `test_fist_hold_sends_b_once_per_hold`, `test_palm_hold_sends_w_once_per_hold`.
* `test_no_target_window_means_no_keys` (title "" or the HUD's own title).
* `test_auto_disarm_after_30s_without_hand`.
* `test_only_allowed_keys_can_be_sent` (try `esc`, `f5`, `enter`, `a` through the internal
  `_send`; none reach the backend). `test_start_keys_opt_in` (with the setting on, `f5`/`esc` allowed
  only if the mapping exists; verify the default mapping still never sends them from a swipe).
* `test_exit_gesture_and_panic_stop` and `test_stop_is_idempotent`.
* Sabotage: remove the armed check, the allow-list check, the target check; each fails a test.

## Acceptance criteria

- [ ] All Safety items tested and sabotage-checked.
- [ ] HUD render reviewed (armed, disarmed, no target).
- [ ] Full suite passes; no real keys in tests.
- [ ] README and help text updated.
- [ ] Manual QA by a human on a real machine recorded (which apps worked, which did not).

## Manual QA checklist (human)

1. Open a slide show in PowerPoint, enter presenter mode, arm: right swipe advances, left goes back;
   HUD shows the PowerPoint window title.
2. Same in a browser-based slide deck and a PDF viewer.
3. With Notepad focused, swipes only move the caret/arrows (harmless) and the HUD shows "Notepad".
4. Disarm: swipes do nothing. F12 exits; window restored.
5. 30 s with no hand: auto-disarm.

## Risks and open questions

* Some presentation apps ignore injected arrow keys from `SendInput`? (Rare; PowerPoint accepts
  them.) If a target needs `PageDown`, the allowed list already includes `pagedown/pageup`; consider a
  per-user mapping setting.
* Open: default swipe mapping `right/left` vs `pagedown/pageup`? Recommended `right/left`.
