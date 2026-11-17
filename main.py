"""Entry point: webcam -> hand tracking -> GestureApp -> window.

Run from any folder:  python main.py
Keys:  Q or Esc = quit,  F = speed stats.  The app handles H (hand lines), L (preferred hand),
       M (sound), C (calibrate), T (tutorial), S (skip tutorial) and ? (help).
"""

import sys
import time

import cv2

from foreground import PANIC_VK, key_is_down
from gesture_app import GestureApp
from hand_tracker_enhanced import HandTrackerEnhanced
from idle import IdleGovernor
from perf import FrameStats

WINDOW = "Gesture Control"
TRACK_WIDTH = 640  # landmarks are normalized, so tracking can run on a smaller image


def main() -> int:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open the camera")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, first = cap.read()
    if not ok:
        print("Error: the camera returned no frames")
        cap.release()
        return 1
    height, width = first.shape[:2]

    tracker = HandTrackerEnhanced(max_hands=2, detection_con=0.7, track_con=0.6)
    app = GestureApp(width, height)
    stats = FrameStats()
    governor = IdleGovernor()
    hands = []
    show_stats = False

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, width, height)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)

            now = time.time()
            with stats.stage("track"):
                if governor.should_track(now):
                    small = frame
                    if width > TRACK_WIDTH:
                        small = cv2.resize(frame, (TRACK_WIDTH, int(height * TRACK_WIDTH / width)),
                                           interpolation=cv2.INTER_AREA)
                    _, hands = tracker.find_hands(small, draw=False)
                    governor.update(bool(hands), now)
                else:
                    hands = []  # idle: skip the costly tracking on most frames
            app.idle = governor.idle(now)
            with stats.stage("app"):
                if app.hud_mode_active and key_is_down(PANIC_VK):
                    app.stop_hud_mode()
                out = app.step(frame, hands, now)
            if show_stats:
                stats.draw(out)
            with stats.stage("show"):
                cv2.imshow(WINDOW, out)
                key = cv2.waitKey(1) & 0xFF
            stats.frame_done()

            if key in (ord("q"), ord("Q"), 27) or app.quit_requested:
                break
            if key in (ord("f"), ord("F")):
                show_stats = not show_stats
            elif key != 255:
                app.handle_key(key)  # h, l, m, c, t, s and ? are handled by the app
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        app.cleanup()
        tracker.cleanup()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
