# Feature 5: Two-hand zoom and pan on the Canvas

Pinch with **both hands** and move them apart/together to zoom, and move them together to pan the
drawing, like a touch screen.

**Size:** medium to large. **Depends on:** R0 recommended (it edits the Canvas screen).
**Blocks:** 05 (the drawing game reuses the Canvas screen; build this first).

## Current behavior this feature changes

* `GestureApp._step_canvas` draws the camera feed dimmed, composites the cached ink (`_ink`,
  `_ink_mask`, rebuilt only when `_ink_dirty`) with `cv2.copyTo`, draws the toolbar and status line.
* One hand draws: pinch away from the toolbar (`self.pinch` is **one** `PinchDetector` for the primary
  hand). The brush point is the thumb/index midpoint mapped through the active area and
  `self.brush` (One Euro). `canvas.handle_gesture("pinch", (px/(W-1), py/(H-1)), {})` draws on the
  layer in **canvas pixels**; the canvas is the same size as the screen.
* An open palm erases (`_update_eraser`, radius `ERASER_RADIUS = 48` px, palm point = landmark 9).
* Save/Identify/Undo work on the raster.

## User-facing behavior

* Pinch with both hands at once (hold both pinches for 0.2 s) to start navigating.
* **Zoom:** the distance between the two pinch points scales the drawing; the point midway between
  the hands stays fixed under the hands (zoom about the hands).
* **Pan:** moving both hands together moves the drawing.
* Releasing either hand ends navigation. The remaining pinching hand does **not** start a stroke
  until it is released and pinched again.
* Range: **50% to 400%**. Panning is clamped so at least a quarter of the canvas stays visible.
* A **"1:1"** toolbar button resets zoom and pan. A zoom label ("Zoom 250%") shows in the status
  line. When zoomed, a thin rectangle shows the canvas bounds.
* While zoomed, new strokes land in the right place and keep their **on-screen** pen thickness
  (effective canvas thickness = `size / zoom`, minimum 1 px); the eraser radius scales the same way.
* Toolbar, buttons, cursor and hand skeleton are never zoomed. Saving and Identify use the full,
  unzoomed canvas.

## Non-goals

* Rotation, a minimap, non-uniform zoom, zooming the camera feed (only the "paper" zooms), saving the
  view, or making the canvas larger than the screen.
* Using the engine's `TWO_HAND_PINCH`/`TWO_HAND_SPREAD` events: they are discrete, cooldown-limited
  and unverified. Track the two hands' landmarks continuously instead.

## Design

### New file `canvas_view.py` (pure math + state machine, no OpenCV drawing)

```python
@dataclass
class View:
    scale: float = 1.0
    ox: float = 0.0      # screen position of canvas (0, 0)
    oy: float = 0.0
    def to_canvas(self, sx, sy) -> Tuple[float, float]       # (s - o) / scale
    def to_screen(self, cx, cy) -> Tuple[float, float]
    def zoomed_about(self, sx, sy, new_scale) -> "View"      # keeps the canvas point under (sx, sy) fixed
    def panned(self, dx, dy) -> "View"
    def clamped(self, width, height, min_scale=0.5, max_scale=4.0, keep=0.25) -> "View"
    def matrix(self) -> np.ndarray                           # 2x3 for cv2.warpAffine
    @property
    def identity(self) -> bool

class TwoHandNavigator:
    def __init__(self, hold=0.2, deadband_px=6, deadband_ratio=0.03): ...
    active: bool
    def update(self, points: Optional[Tuple[Tuple[float,float], Tuple[float,float]]],
               view: View, now: float) -> View:
        """points = the two pinch points in screen px, or None unless BOTH hands pinch.
        Returns the (possibly new) view."""
```

Navigator rules: start after `hold` seconds of continuous two-hand pinch; remember the start
distance `d0`, start midpoint `m0`, start view `v0`; each update `scale = v0.scale * d / d0`, then
choose `ox, oy` so the canvas point that was under `m0` at the start is under the **current** midpoint;
clamp. Smooth `d` and the midpoint with `OneEuroFilter`. Ignore changes below the dead band until
the first real movement. `points is None` ends navigation.

### Changes to existing code

* **Per-hand pinch state.** Add a small `PinchTracker` (dict `hand_id -> PinchDetector`) in
  `interaction.py`; remove entries for hands that disappear. The app's existing `self.pinch` keeps
  working for the primary hand (do not break the 220 tests); the tracker adds the second hand.
* **Pinch point** of a hand = midpoint of thumb tip and index tip, through `self.area.apply` and
  `_to_px` (same as the brush today), **not** smoothed per hand except by the navigator.
* **Drawing coordinates:** `canvas_point = view.to_canvas(screen_point)`; pass
  `canvas_point / (W-1, H-1)` to `handle_gesture`. Add to `EnhancedCanvasModule` a `view_scale`
  attribute (default 1.0) that `_draw_line` uses: `thickness = max(1, round(size / view_scale))`.
  Erase: `radius = max(2, round(ERASER_RADIUS / scale))` and convert the palm point to canvas space.
* **Rendering:** when `view.identity` keep the existing fast path. Otherwise
  `warped = cv2.warpAffine(self._ink, M, (W, H), flags=cv2.INTER_LINEAR)` and the same for the mask
  (threshold again after warping), then `cv2.copyTo`. **Cache** the warped result keyed by
  `(ink version, view)`; recompute only when the ink or the view changed. Budget: under about 6 ms
  per frame while navigating at 1280x720.
* **Stroke suppression:** if two hands are visible and both pinch, or navigation is active, no
  drawing and any in-progress stroke ends (`_end_stroke`). After navigation ends, set a lockout so the
  hand that is still pinching cannot draw until its pinch is released.
* **Toolbar:** add the `"1:1"` button after the size buttons (ids: `zoom_reset`). The toolbar ends near
  x=858 today and the colour swatches start near x=956; a 56 px button fits at x=868.
* **Help/hint text:** add "two hands pinch: zoom and pan" to the canvas hint and to `_help_lines`.

## Tasks

1. `canvas_view.py` with `tests/test_canvas_view.py` (math, then navigator).
2. `PinchTracker` in `interaction.py` with tests (per-hand state, hysteresis, cleanup of vanished ids).
3. `view_scale` support in `EnhancedCanvasModule._draw_line` (+ erase radius) with tests.
4. Wire navigation, stroke suppression, lockout, rendering cache and the `1:1` button into the Canvas
   screen. Keep single-hand behavior byte-for-byte identical when the view is identity (existing
   canvas tests must pass untouched).
5. Render PNGs: identity, 2.5x zoomed with the bounds rectangle, panned.
6. README (features, gestures table, help text, project structure).

## Tests

Math (`test_canvas_view.py`):
* `to_canvas(to_screen(p)) == p` for several views (round trip, tolerance 1e-6).
* `zoomed_about(point, k)`: the canvas point under `point` is unchanged; scale multiplies by `k`.
* Clamp: scale limited to [0.5, 4.0]; pan keeps >= 25% of the canvas on screen at extreme offsets.
* `matrix()` maps a known canvas point to the expected screen point.

Navigator:
* Starts only after 0.2 s of two-hand pinch; ends when either hand releases.
* Spreading hands 2x doubles the scale; the point under the starting midpoint stays under the
  midpoint as it moves (assert numerically).
* Moving both hands equally pans without changing scale.
* Dead band: tiny jitter changes nothing.
* `None` points mid-gesture ends navigation and returns the last view unchanged.

App level (`AppTestCase`, two hands with `hand_id` 0 and 1):
* Two-hand pinch zooms; single-hand drawing is suppressed during it (ink count unchanged).
* After release of one hand, the other does not draw until re-pinched.
* Draw while zoomed 2x about the screen centre: the stroke lands at the expected **canvas**
  coordinates (compute the expected pixels from `View.to_canvas`).
* Pen thickness on screen is constant: draw the same screen-space stroke at 1x and 2x and compare the
  rendered on-screen thickness.
* Eraser radius scales; `1:1` resets exactly to identity; undo/redo still work while zoomed.
* Save and Identify operate on the unzoomed raster (compare saved image to the canvas raster).
* Perf: `FrameBudgetTests`-style test: zoomed idle frame under 12 ms, navigating frame under 15 ms
  (generous for CI), and a test that the warp cache is reused when nothing changed (count warp calls).
* Sabotage: break the inverse mapping, the "zoom about the midpoint" rule, the stroke suppression and
  the lockout; each must fail a test.

## Acceptance criteria

- [ ] Two-hand pinch zooms and pans as described; `1:1` resets; limits enforced.
- [ ] Strokes and erasing land correctly at any zoom/pan; thickness constant on screen.
- [ ] Existing canvas tests pass unchanged; new tests as listed; sabotage checks recorded.
- [ ] No per-frame regression when the view is identity (budget test).
- [ ] Rendered images reviewed; README updated.
- [ ] Manual QA by a human with a real camera (see below).

## Manual QA (human)

1. Draw a circle, zoom in 3x with two hands, draw a small detail, zoom out: detail is where expected.
2. Zoom with one hand tilted/odd angles: the tracker may give unstable handedness/ids; note any
   flicker of navigation start/stop.
3. Accidental triggers: pinching with the second hand while drawing should not wreck the drawing.
4. Check that 50% zoom shows the canvas bounds and that panning cannot lose the canvas.

## Risks and open questions

* **Two-hand tracking quality**: one hand can occlude the other, ids can swap. Mitigation: require
  both pinches for 0.2 s; end navigation immediately if a hand id disappears; do not guess.
* **Raster pixelation** when zoomed in (the canvas is 1280x720). Acceptable for v1; a vector stroke
  store is a possible later upgrade and would also help the game. Do not build it now.
* Open: should the camera feed zoom too? Recommended no (the camera is only a backdrop).
