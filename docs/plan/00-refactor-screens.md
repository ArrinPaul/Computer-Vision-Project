# R0: Split `gesture_app.py` into one file per screen

**Type:** pure refactor. **No behavior change.** **Size:** medium. **Do this first and alone** if more
than one agent will work on features afterwards. Skip it if a single agent will add features one at
a time and does not mind a long file.

## Why

`gesture_app.py` is 1,071 lines and holds every screen (menu, canvas, camera, media, gestures,
calibration, help, tutorial, voice wrapper) plus shared services. Every planned feature edits it
(a new menu tile, a new screen, canvas changes). Parallel agents would collide constantly.

## Goal

* `gesture_app.py` shrinks to the shared services, the mode registry and the per-frame loop.
* Each screen lives in its own file under `screens/`, behind a small common interface.
* Adding a screen later means: one new file, one registry line, one menu entry.

## Non-goals

* No new features, no visual changes, no renames of user-facing text.
* Do not touch `canvas_module_enhanced.py`, `media_mode.py`, `camera_mode.py`, `gesture_trainer.py`,
  `interaction.py` except for import paths if unavoidable.

## Target structure

```
gesture_app.py          GestureApp: services, registry, step(), open_mode(), handle_key(), cleanup()
screens/
  __init__.py           SCREENS registry helper
  base.py               Screen base class + FrameContext
  menu.py               MenuScreen        (+ footer buttons, tutorial overlay, help overlay hooks)
  canvas.py             CanvasScreen      (+ eraser, identify, ink cache)
  camera.py             CameraScreen
  media.py              MediaScreen
  gestures.py           GesturesScreen    (+ recording flow)
  calibrate.py          CalibrateScreen
  voice.py              VoiceScreen       (wraps LegacyModule)
ui_widgets.py           _draw_button, _draw_hint, _draw_toast, _draw_progress_bar, _blit, icon loading
```

### The interface

```python
@dataclass
class FrameContext:
    frame: np.ndarray          # camera frame for this tick (mirrored), not yet drawn on
    hands: List[HandState]     # all tracked hands (0..2)
    hand: Optional[HandState]  # the primary hand (app._primary_hand)
    cursor: Optional[Tuple[int, int]]   # smoothed pixel position, already through the active area
    pinching: bool             # primary hand pinch state
    events: List[GestureEvent] # from GestureEngine.detect_gestures(hands)
    now: float

class Screen:
    mode: str                  # "canvas", "media", ...
    def __init__(self, app: "GestureApp"): ...
    def buttons(self) -> List[Button]: ...        # for tests and the selector
    def on_enter(self) -> None: ...
    def on_leave(self) -> None: ...
    def step(self, ctx: FrameContext) -> np.ndarray: ...   # returns the frame to display; sets app._ui
```

`GestureApp` keeps: `settings, area, sound, selector, cursor/brush/eraser smoothers, pinch,
engine, actions, library, show_skeleton, idle, tutorial, help_open, calibrator`, the toast
(`_toast`, `_toast_msg`), `_cue`, `_back_to_menu`, `open_mode(mode)`, and the screen registry
`self.screens: Dict[str, Screen]`. Screens reach shared services through `self.app`.

## Compatibility requirement (important)

The existing 220 tests read and write these attributes of `GestureApp`. They must keep working,
either because the attribute still lives on `GestureApp`, or via a read/write `@property`
delegating to the screen that now owns it. **Do not change test files except to fix a
mechanical import path.**

`mode`, `handle_key`, `open_mode`, `step`, `cleanup`, `show_skeleton`, `idle`, `help_open`,
`tutorial` (+ `.finished`), `area` (+ `.as_tuple()`), `settings`, `sound`, `canvas` (the
`EnhancedCanvasModule`, with `.canvas`, `.current_tool`, `.set_brush_size`), `camera` (+ `.photos`,
`.counting_down`, ...), `media`, `recorder` (+ `.active`), `calibrator` (+ `.index`), `library`,
`actions`, `_ui`, `_ui_hand`, `_toast`, `_selected`, `_erasing`, `_eraser_pos`, `_ink_dirty`,
`_tutorial_box()`, `_help_lines()`, `_gesture_rows()`, and the button lists used by
`tests/app_harness.py::center`: `menu_buttons, footer_buttons, camera_buttons, canvas_buttons,
media_buttons, gesture_buttons, cancel_buttons, help_close`.

## Steps

1. Create `screens/base.py` and `ui_widgets.py`; move the pure drawing helpers
   (`_draw_button`, `_draw_hint`, `_draw_toast`, `_draw_progress_bar`, `_blit`, icon loading,
   `_make_media_icon`) with no logic changes.
2. Move one screen at a time, in this order, running the full test suite after each move:
   calibrate, gestures, media, camera, canvas, menu (+ help/tutorial overlays), voice.
   For each: copy the `_layout_X`, `_step_X`, helpers and action handlers into the class; replace
   `self.` references to app-level state with `self.app.`; keep method bodies identical otherwise.
3. Add compatibility properties on `GestureApp` for every attribute listed above that moved.
4. Reduce `GestureApp.step()` to: primary hand -> pinch/cursor -> engine events -> tutorial update
   -> `self.screens[self.mode].step(ctx)` -> skeleton -> cursor -> idle marker.
5. Update `tests/app_harness.py::center` only if a button list moved and a property is not enough.
6. Update `docs/plan/CONTEXT.md` section 4 ("How the app is structured") to describe the new
   pattern. Update the README "Project structure" block.

## Acceptance criteria

- [ ] `python -m pytest tests -q`: all 220 tests pass, unchanged (except mechanical imports).
- [ ] `FrameBudgetTests` still passes; per-frame cost is not measurably worse.
- [ ] `gesture_app.py` is under 400 lines; no screen file is over about 350 lines.
- [ ] Rendering each screen to PNG (use a synthetic hand, see CONTEXT section 5) is **pixel-identical
      or visually identical** to the pre-refactor render. Save before/after images in the hand-off.
- [ ] `python main.py` starts and runs 15 s without errors (the dev machine has a camera).
- [ ] No behavior, text, color or layout changes.
- [ ] `grep -rn "gesture_app" --include=*.py .` shows no import cycles (screens import
      `GestureApp` only under `TYPE_CHECKING`).

## Risks

* **Hidden coupling through private attributes** (`_ui`, `_ink_dirty`, `_erasing`...). Mitigation:
  move code mechanically, then fix failures one by one; do not "clean up" while moving.
* **Large diff.** Mitigation: one screen per commit; run the suite after each.
* **Merge conflicts with other agents.** Mitigation: nobody else edits `gesture_app.py` while R0 is
  open; announce the freeze.

## Hand-off notes to include

Which attributes needed compatibility properties; before/after screenshots; the new line counts;
anything you were unsure about.
