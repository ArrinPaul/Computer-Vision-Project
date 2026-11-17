"""Manual QA script for HUD window, foreground tracking, and safe cursor movement.

Run manually on Windows to verify:
1. Window shrinks to bottom-right 320x180 HUD without stealing focus.
2. Foreground window titles print in real-time as you switch windows.
3. Cursor moves in a smooth circle for 3 seconds.
4. F12 key safely halts the test early and restores the window.
"""

import math
import sys
import time

import cv2
import numpy as np

from foreground import PANIC_VK, foreground_window_title, key_is_down
from hud_window import HudWindow
from input_backend import SafeInput, WindowsInput

WINDOW_TITLE = "HUD Manual QA Demo"


def main():
    if sys.platform != "win32":
        print("This demo requires Windows.")
        return 1

    print("=== HUD & Safe Input Manual QA Demo ===")
    print("Press F12 at ANY time to abort and restore window.\n")

    # 1. Create a sample window
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.putText(
        frame,
        "HUD Demo Window (Original 1280x720)",
        (200, 360),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 200),
        2,
    )
    cv2.imshow(WINDOW_TITLE, frame)
    cv2.waitKey(200)

    hud = HudWindow(WINDOW_TITLE)
    if not hud.available:
        print(f"Error: Window '{WINDOW_TITLE}' could not be located.")
        cv2.destroyAllWindows()
        return 1

    try:
        input_backend = WindowsInput()
        safe_input = SafeInput(input_backend)
    except Exception as e:
        print(f"Error initializing Windows input: {e}")
        cv2.destroyAllWindows()
        return 1

    try:
        print("[1/3] Shrinking window to bottom-right HUD (320x180)...")
        if not hud.enter(size=(320, 180), corner="bottom-right", margin=16):
            print("Failed to enter HUD mode.")
            return 1

        print("Window is now in HUD mode! Switch windows to verify title tracking.")
        start_time = time.time()
        last_print = 0.0

        # Run for 7 seconds checking foreground window title
        while time.time() - start_time < 7.0:
            if key_is_down(PANIC_VK):
                print(">>> F12 Panic key detected! Aborting.")
                return 0

            now = time.time()
            if now - last_print >= 1.0:
                last_print = now
                title = foreground_window_title()
                rem = 7.0 - (now - start_time)
                print(f"[{rem:.1f}s left] Foreground window: '{title}'")

            cv2.waitKey(20)

        # 2. Cursor movement test with countdown
        print("\n[2/3] Moving real cursor in a slow circle in 3 seconds...")
        for c in range(3, 0, -1):
            print(f"Starting in {c}... (press F12 to cancel)")
            t_end = time.time() + 1.0
            while time.time() < t_end:
                if key_is_down(PANIC_VK):
                    print(">>> F12 Panic key detected! Aborting.")
                    return 0
                cv2.waitKey(20)

        sw, sh = safe_input.screen_size()
        cx, cy = sw // 2, sh // 2
        radius = min(sw, sh) // 6
        circle_start = time.time()

        while time.time() - circle_start < 3.0:
            if key_is_down(PANIC_VK):
                print(">>> F12 Panic key detected during cursor motion! Aborting.")
                return 0
            t = (time.time() - circle_start) * 2 * math.pi / 3.0
            px = int(cx + radius * math.cos(t))
            py = int(cy + radius * math.sin(t))
            safe_input.move_to(px, py)
            time.sleep(0.01)

        print("[3/3] Cursor circle complete.")

    finally:
        print("\nRestoring window to original geometry and closing...")
        safe_input.release_all()
        hud.leave()
        cv2.destroyAllWindows()
        print("Done!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
