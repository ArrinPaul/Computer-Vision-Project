"""Tests for AirMouse logic, gesture controls, anchoring, and all 10 safety rules."""

import math
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from air_mouse import AirMouse
from calibration import ActiveArea
from hand_fixtures import make_hand_at, make_landmarks
from hand_tracker_enhanced import HandPose
from input_backend import FakeInput, SafeInput


class AirMouseTests(unittest.TestCase):
    def setUp(self):
        self.fake_backend = FakeInput(size=(1920, 1080))
        self.sim_time = 1000.0
        self.safe_input = SafeInput(
            self.fake_backend,
            time_fn=lambda: self.sim_time,
        )
        self.area = ActiveArea((0.1, 0.1, 0.9, 0.9))
        self.mouse = AirMouse(
            backend=self.safe_input,
            area=self.area,
            screen=(1920, 1080),
            click_max=0.35,
            engage_hold=1.0,
            release_hold=0.7,
            lost_after=0.5,
            takeover_px=25,
        )

    def test_disengaged_by_default_and_no_events_sent(self):
        self.assertEqual(self.mouse.state, "disengaged")
        hand = make_hand_at(0.5, 0.5, pose=HandPose.POINT)
        self.mouse.update([hand], self.sim_time)
        self.assertEqual(len(self.fake_backend.events), 0)

    def test_palm_hold_engages_and_fist_hold_disengages(self):
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)

        # 0.5s of palm: still disengaged
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 0.5
        self.mouse.update([palm], self.sim_time)
        self.assertEqual(self.mouse.state, "disengaged")

        # Reaching 1.0s: engages!
        self.sim_time += 0.55
        self.mouse.update([palm], self.sim_time)
        self.assertEqual(self.mouse.state, "engaged")
        self.assertEqual(self.mouse.status, "ENGAGED")

        # Now fist hold 0.7s to disengage
        fist = make_hand_at(0.5, 0.5, pose=HandPose.CLOSED_FIST)
        self.mouse.update([fist], self.sim_time)
        self.sim_time += 0.35
        self.mouse.update([fist], self.sim_time)
        self.assertEqual(self.mouse.state, "engaged")

        self.sim_time += 0.40
        self.mouse.update([fist], self.sim_time)
        self.assertEqual(self.mouse.state, "disengaged")

    def test_pose_flicker_resets_hold(self):
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        unknown = make_hand_at(0.5, 0.5, pose=HandPose.UNKNOWN)

        self.mouse.update([palm], self.sim_time)
        self.sim_time += 0.8
        self.mouse.update([palm], self.sim_time)

        # Flicker to UNKNOWN
        self.sim_time += 0.05
        self.mouse.update([unknown], self.sim_time)

        # Back to PALM: timer must reset
        self.sim_time += 0.05
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 0.5
        self.mouse.update([palm], self.sim_time)
        self.assertEqual(self.mouse.state, "disengaged")

    def test_mapping_corners(self):
        # Engage first
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)
        self.assertEqual(self.mouse.state, "engaged")

        # ActiveArea is (0.1, 0.1, 0.9, 0.9)
        # Point at top-left corner (0.1, 0.1)
        point_tl = make_hand_at(0.1, 0.1, pose=HandPose.POINT)
        for _ in range(5):  # settle smoother
            self.sim_time += 0.05
            self.mouse.update([point_tl], self.sim_time)
        self.assertLessEqual(self.fake_backend.cursor_pos()[0], 10)
        self.assertLessEqual(self.fake_backend.cursor_pos()[1], 10)

        # Point at bottom-right corner (0.9, 0.9)
        point_br = make_hand_at(0.9, 0.9, pose=HandPose.POINT)
        for _ in range(15):  # settle smoother
            self.sim_time += 0.05
            self.mouse.update([point_br], self.sim_time)
        self.assertGreaterEqual(self.fake_backend.cursor_pos()[0], 1900)
        self.assertGreaterEqual(self.fake_backend.cursor_pos()[1], 1070)

    def test_click_is_down_up_at_anchored_position(self):
        # Engage
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)

        # Wait >0.5s after engaging (Safety Rule 5)
        self.sim_time += 0.6
        still = make_hand_at(0.5, 0.5, pose=HandPose.POINT)
        self.mouse.update([still], self.sim_time)
        anchor_expected = self.fake_backend.cursor_pos()

        # Pinch thumb + index
        pinch = make_hand_at(0.5, 0.5, pinch=True, pose=HandPose.PINCH)
        self.sim_time += 0.1
        self.mouse.update([pinch], self.sim_time)

        # Release within click_max (<0.35s)
        self.sim_time += 0.1
        self.mouse.update([still], self.sim_time)

        down_events = [e for e in self.fake_backend.events if e[0] == "mouse_down"]
        up_events = [e for e in self.fake_backend.events if e[0] == "mouse_up"]
        self.assertEqual(len(down_events), 1)
        self.assertEqual(len(up_events), 1)
        self.assertEqual(down_events[0][1], ("left",))
        self.assertEqual(up_events[0][1], ("left",))

    def test_click_not_sent_when_pinch_is_long_it_becomes_drag(self):
        # Engage
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 0.6  # Safety delay

        still = make_hand_at(0.5, 0.5, pose=HandPose.POINT)
        self.mouse.update([still], self.sim_time)

        # Pinch and hold for >= 0.35s (drag)
        pinch1 = make_hand_at(0.5, 0.5, pinch=True, pose=HandPose.PINCH)
        self.sim_time += 0.1
        self.mouse.update([pinch1], self.sim_time)
        self.assertFalse(self.mouse._is_dragging)

        self.sim_time += 0.40  # 0.40s after pinch start >= click_max (0.35)
        self.mouse.update([pinch1], self.sim_time)
        self.assertTrue(self.mouse._is_dragging)

        # Move while dragging
        pinch2 = make_hand_at(0.6, 0.6, pinch=True, pose=HandPose.PINCH)
        self.sim_time += 0.1
        self.mouse.update([pinch2], self.sim_time)

        # Release drag
        self.sim_time += 0.1
        self.mouse.update([still], self.sim_time)
        self.assertFalse(self.mouse._is_dragging)

        # Exactly 1 down (at start of drag) and 1 up (at release of drag)
        down_events = [e for e in self.fake_backend.events if e[0] == "mouse_down"]
        up_events = [e for e in self.fake_backend.events if e[0] == "mouse_up"]
        self.assertEqual(len(down_events), 1)
        self.assertEqual(len(up_events), 1)

    def test_pinch_shift_does_not_move_the_click_target(self):
        # Engage
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 0.6  # Safety delay

        # Hand stationary at (0.5, 0.5) for several frames
        for _ in range(5):
            self.sim_time += 0.04
            hand = make_hand_at(0.5, 0.5, pose=HandPose.POINT)
            self.mouse.update([hand], self.sim_time)

        pre_pinch_pos = self.fake_backend.cursor_pos()

        # When pinching, the fingertip jumps slightly
        pinch_jump = make_hand_at(0.52, 0.52, pinch=True, pose=HandPose.PINCH)
        self.sim_time += 0.05
        self.mouse.update([pinch_jump], self.sim_time)

        # Release quickly (< 0.35s)
        self.sim_time += 0.05
        hand_released = make_hand_at(0.52, 0.52, pinch=False, pose=HandPose.POINT)
        self.mouse.update([hand_released], self.sim_time)

        # The click target should be anchored close to pre_pinch_pos
        last_move_before_down = None
        for i, (name, args) in enumerate(self.fake_backend.events):
            if name == "mouse_down":
                last_move_before_down = self.fake_backend.events[i - 1][1]
                break

        self.assertIsNotNone(last_move_before_down)
        dist = math.hypot(
            last_move_before_down[0] - pre_pinch_pos[0],
            last_move_before_down[1] - pre_pinch_pos[1],
        )
        self.assertLess(dist, 10.0)

    def test_right_click_uses_thumb_middle(self):
        # Engage
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 0.6  # Safety delay

        hand = make_hand_at(0.5, 0.5, pose=HandPose.POINT)
        self.mouse.update([hand], self.sim_time)

        # Construct hand landmarks with thumb-middle pinch
        # Landmark 4 (thumb) and 12 (middle) close together
        lm = make_landmarks(pinch=False)
        lm[4] = [0.5, 0.5, 0.0]
        lm[12] = [0.5, 0.5, 0.0]  # Middle tip touching thumb
        hand_rm = make_hand_at(0.5, 0.5, pose=HandPose.UNKNOWN)
        hand_rm.landmarks = lm

        self.sim_time += 0.1
        self.mouse.update([hand_rm], self.sim_time)

        # Release thumb-middle
        self.sim_time += 0.1
        self.mouse.update([hand], self.sim_time)

        down_events = [e for e in self.fake_backend.events if e[0] == "mouse_down"]
        up_events = [e for e in self.fake_backend.events if e[0] == "mouse_up"]
        self.assertEqual(len(down_events), 1)
        self.assertEqual(down_events[0][1], ("right",))
        self.assertEqual(len(up_events), 1)
        self.assertEqual(up_events[0][1], ("right",))

    def test_scroll_with_peace_sign_accumulates_remainder(self):
        # Engage
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 0.6

        peace1 = make_hand_at(0.5, 0.5, pose=HandPose.PEACE)
        self.sim_time += 0.05
        self.mouse.update([peace1], self.sim_time)

        # Move hand upward (y goes from 0.5 to 0.4)
        peace2 = make_hand_at(0.5, 0.4, pose=HandPose.PEACE)
        self.sim_time += 0.05
        self.mouse.update([peace2], self.sim_time)

        scrolls = [e for e in self.fake_backend.events if e[0] == "scroll"]
        self.assertGreaterEqual(len(scrolls), 1)
        # Scroll up is positive clicks
        self.assertGreater(scrolls[0][1][0], 0)

    def test_hand_lost_releases_buttons_and_disengages(self):
        # Engage and start a drag
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 0.6

        pinch = make_hand_at(0.5, 0.5, pinch=True, pose=HandPose.PINCH)
        self.sim_time += 0.1
        self.mouse.update([pinch], self.sim_time)
        self.sim_time += 0.40  # drag starts
        self.mouse.update([pinch], self.sim_time)
        self.assertTrue(self.mouse._is_dragging)

        # Hand disappears
        self.sim_time += 0.2
        self.mouse.update([], self.sim_time)
        self.assertEqual(self.mouse.state, "engaged")  # within 0.5s grace period

        # Exceeds 0.5s without hand
        self.sim_time += 0.35
        self.mouse.update([], self.sim_time)
        self.assertEqual(self.mouse.state, "disengaged")
        self.assertEqual(self.mouse.status, "Hand lost - paused")
        self.assertFalse(self.mouse._is_dragging)

    def test_user_takeover_disengages(self):
        # Engage
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 0.6

        hand = make_hand_at(0.5, 0.5, pose=HandPose.POINT)
        self.mouse.update([hand], self.sim_time)
        cmd_pos = self.fake_backend.cursor_pos()

        # Simulate user physically moving the mouse > 25px away for 3 consecutive frames
        for _ in range(3):
            self.sim_time += 0.05
            self.fake_backend.set_cursor_pos(cmd_pos[0] + 50, cmd_pos[1] + 50)
            self.mouse.update([hand], self.sim_time)

        self.assertEqual(self.mouse.state, "disengaged")
        self.assertEqual(self.mouse.status, "Mouse taken over")

    def test_no_click_within_half_second_of_engaging(self):
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)
        self.assertEqual(self.mouse.state, "engaged")

        # Pinch immediately after engage (<0.5s)
        self.sim_time += 0.1
        pinch = make_hand_at(0.5, 0.5, pinch=True, pose=HandPose.PINCH)
        self.mouse.update([pinch], self.sim_time)

        self.sim_time += 0.1
        point = make_hand_at(0.5, 0.5, pinch=False, pose=HandPose.POINT)
        self.mouse.update([point], self.sim_time)

        # No click should have been sent
        clicks = [e for e in self.fake_backend.events if e[0] == "mouse_down"]
        self.assertEqual(len(clicks), 0)

    def test_two_palm_exit(self):
        h1 = make_hand_at(0.3, 0.5, pose=HandPose.OPEN_PALM, hand_id=0)
        h2 = make_hand_at(0.7, 0.5, pose=HandPose.OPEN_PALM, hand_id=1)

        self.mouse.update([h1, h2], self.sim_time)
        self.sim_time += 1.0
        self.mouse.update([h1, h2], self.sim_time)
        self.assertFalse(self.mouse.wants_exit())

        self.sim_time += 0.6  # Total 1.6s >= 1.5s
        self.mouse.update([h1, h2], self.sim_time)
        self.assertTrue(self.mouse.wants_exit())


    def test_stop_is_idempotent(self):
        self.mouse.stop()
        self.mouse.stop()
        self.assertEqual(self.mouse.state, "disengaged")

    def test_rate_limit_applies_through_safe_input(self):
        # Engage
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        self.mouse.update([palm], self.sim_time)
        self.sim_time += 1.1
        self.mouse.update([palm], self.sim_time)

        # 500 hand updates in 1 second
        point = make_hand_at(0.5, 0.5, pose=HandPose.POINT)
        for i in range(500):
            self.sim_time = 1000.0 + (i / 500.0)
            self.mouse.update([point], self.sim_time)

        moves = [e for e in self.fake_backend.events if e[0] == "move_to"]
        self.assertLessEqual(len(moves), 125)

    def test_per_frame_budget(self):
        # 100 updates with 2 hands should take < 100ms total (< 1ms per update)
        h1 = make_hand_at(0.3, 0.5, pose=HandPose.POINT, hand_id=0)
        h2 = make_hand_at(0.7, 0.5, pose=HandPose.POINT, hand_id=1)
        t0 = time.perf_counter()
        for _ in range(100):
            self.mouse.update([h1, h2], self.sim_time)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.10)  # Average < 1ms


from app_harness import AppTestCase, H, W
from foreground import FakeForeground
from hud_window import FakeWindowBackend, HudWindow
from screens.base import AIR_MOUSE, MENU


class AirMouseAppTests(AppTestCase):
    def setUp(self):
        super().setUp()
        self.fake_input = FakeInput(size=(1920, 1080))
        self.fake_hud_backend = FakeWindowBackend(title="Gesture Control", screen_size=(1920, 1080))
        self.app.hud = HudWindow("Gesture Control", backend=self.fake_hud_backend)

        from screens.air_mouse import AirMouseScreen

        self.mouse = AirMouse(
            backend=self.fake_input,
            area=self.app.area,
            screen=(1920, 1080),
        )
        self.app.screens[AIR_MOUSE] = AirMouseScreen(self.app, mouse=self.mouse)

    def test_open_air_mouse_mode_and_hud_transition(self):
        self.assertEqual(self.app.mode, MENU)
        self.assertFalse(self.app.hud_mode_active)

        # Open Air mouse mode
        self.app.open_mode(AIR_MOUSE)
        self.assertEqual(self.app.mode, AIR_MOUSE)
        self.assertTrue(self.app.hud.active)
        self.assertTrue(self.app.hud_mode_active)

        # Verify HUD geometry: 320x180 at bottom-right
        rect = self.fake_hud_backend.get_rect(12345)
        self.assertEqual(rect, (1584, 884, 320, 180))

        # Leaving restores original window
        self.app.open_mode(MENU)
        self.assertEqual(self.app.mode, MENU)
        self.assertFalse(self.app.hud.active)
        self.assertFalse(self.app.hud_mode_active)
        rect = self.fake_hud_backend.get_rect(12345)
        self.assertEqual(rect, (100, 100, 1280, 720))

    def test_panic_key_stops_hud_mode_and_returns_to_menu(self):
        self.app.open_mode(AIR_MOUSE)
        self.assertTrue(self.app.hud_mode_active)

        # Trigger panic stop
        self.app.stop_hud_mode()
        self.assertEqual(self.app.mode, MENU)
        self.assertFalse(self.app.hud_mode_active)

    def test_hud_rendering_engaged_and_paused(self):
        self.app.open_mode(AIR_MOUSE)

        # Render paused frame
        out = self.step()
        self.assertEqual(out.shape, (H, W, 3))

        # Engage with palm and render engaged frame
        palm = make_hand_at(0.5, 0.5, pose=HandPose.OPEN_PALM)
        for _ in range(35):  # 1.1s of palm
            out = self.step(palm)
        self.assertEqual(self.mouse.state, "engaged")
        self.assertEqual(out.shape, (H, W, 3))


if __name__ == "__main__":
    unittest.main()
