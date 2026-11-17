"""Deterministic unit tests for slide-show presenter mode."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hand_fixtures import make_state
from hand_tracker_enhanced import HandPose
from hud_window import FakeWindowBackend, HudWindow
from input_backend import FakeInput, SafeInput
from presenter import Presenter
from screens.base import MENU, PRESENTER
from screens.presenter import PresenterScreen


class FakeEvent:
    def __init__(self, kind: str) -> None:
        self.gesture_type = kind


class PresenterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakeInput()
        self.sim_time = 100.0
        self.backend = SafeInput(self.fake, time_fn=lambda: self.sim_time)
        self.target_window = "PowerPoint Slide Show - [Pitch.pptx]"
        self.presenter = Presenter(
            backend=self.backend,
            target_title=lambda: self.target_window,
            arm_hold=1.0,
            key_cooldown=0.8,
            hold=0.8,
            auto_disarm=30.0,
            allow_start_keys=False,
        )

    def _update(self, hands, events, now: float) -> None:
        self.sim_time = now
        self.presenter.update(hands, events, now=now)

    def test_nothing_sent_while_disarmed(self) -> None:
        """When disarmed, swipes, fist, and palm produce zero key press events."""
        self.assertFalse(self.presenter.armed)

        # Swipes
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_right")], now=1.0)
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_left")], now=2.0)

        # Fist held for > 0.8s
        self._update([make_state(HandPose.CLOSED_FIST)], [], now=3.0)
        self._update([make_state(HandPose.CLOSED_FIST)], [], now=4.0)

        # Palm held for > 0.8s
        self._update([make_state(HandPose.OPEN_PALM)], [], now=5.0)
        self._update([make_state(HandPose.OPEN_PALM)], [], now=6.0)

        # Direct _send_key attempt while disarmed
        self.assertFalse(self.presenter._send_key("right", now=7.0))

        press_events = [e for e in self.fake.events if e[0] == "press"]
        self.assertEqual(press_events, [])

    def test_thumbs_up_hold_arms_and_again_disarms(self) -> None:
        """Holding thumbs-up for 1.0s toggles arm state; short holds do nothing."""
        # Short hold (0.5s) -> stays disarmed
        self._update([make_state(HandPose.THUMBS_UP)], [], now=1.0)
        self._update([make_state(HandPose.THUMBS_UP)], [], now=1.5)
        self.assertFalse(self.presenter.armed)

        # Reaching 1.0s -> arms
        self._update([make_state(HandPose.THUMBS_UP)], [], now=2.0)
        self.assertTrue(self.presenter.armed)
        self.assertEqual(self.presenter.last_action, "Armed")

        # Keeping thumbs-up does not immediately toggle back (needs release first)
        self._update([make_state(HandPose.THUMBS_UP)], [], now=2.5)
        self.assertTrue(self.presenter.armed)

        # Release pose to POINT
        self._update([make_state(HandPose.POINT)], [], now=3.0)
        self.assertTrue(self.presenter.armed)

        # Hold thumbs-up again for 1.0s -> disarms
        self._update([make_state(HandPose.THUMBS_UP)], [], now=4.0)
        self._update([make_state(HandPose.THUMBS_UP)], [], now=5.0)
        self.assertFalse(self.presenter.armed)
        self.assertEqual(self.presenter.last_action, "Disarmed")

    def _arm_presenter(self, start_t: float = 1.0) -> float:
        self._update([make_state(HandPose.THUMBS_UP)], [], now=start_t)
        self._update([make_state(HandPose.THUMBS_UP)], [], now=start_t + 1.0)
        self.assertTrue(self.presenter.armed)
        return start_t + 1.0

    def test_swipe_right_sends_right_and_left_sends_left_when_armed(self) -> None:
        """Swipe right sends 'right', swipe left sends 'left'."""
        t = self._arm_presenter(1.0)

        # Release thumbs up
        t += 0.5
        self._update([make_state(HandPose.POINT)], [], now=t)

        # Swipe right
        t += 0.5
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_right")], now=t)
        presses = [e for e in self.fake.events if e[0] == "press"]
        self.assertEqual(presses, [("press", ("right",))])

        # Wait past cooldown (0.8s) and swipe left
        t += 1.0
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_left")], now=t)
        presses = [e for e in self.fake.events if e[0] == "press"]
        self.assertEqual(presses, [("press", ("right",)), ("press", ("left",))])

    def test_cooldown_blocks_second_key(self) -> None:
        """A second key sent before key_cooldown (0.8s) is blocked."""
        t = self._arm_presenter(1.0)
        t += 0.5
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_right")], now=t)
        self.assertEqual(len([e for e in self.fake.events if e[0] == "press"]), 1)

        # Rapid second swipe 0.2s later -> dropped by cooldown
        t += 0.2
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_right")], now=t)
        self.assertEqual(len([e for e in self.fake.events if e[0] == "press"]), 1)

        # 0.9s later -> allowed
        t += 0.9
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_right")], now=t)
        self.assertEqual(len([e for e in self.fake.events if e[0] == "press"]), 2)

    def test_fist_hold_sends_b_once_per_hold(self) -> None:
        """Closed fist held 0.8s sends 'b' once, then waits for release."""
        t = self._arm_presenter(1.0)
        t += 0.5
        self._update([make_state(HandPose.POINT)], [], now=t)

        # Start holding fist
        t += 0.1
        self._update([make_state(HandPose.CLOSED_FIST)], [], now=t)
        # 0.4s later -> not yet triggered
        t += 0.4
        self._update([make_state(HandPose.CLOSED_FIST)], [], now=t)
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [])

        # 0.8s reached -> sends 'b'
        t += 0.5
        self._update([make_state(HandPose.CLOSED_FIST)], [], now=t)
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [("press", ("b",))])

        # Continuing to hold fist does NOT re-trigger 'b'
        t += 1.0
        self._update([make_state(HandPose.CLOSED_FIST)], [], now=t)
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [("press", ("b",))])

        # Release to POINT
        t += 0.5
        self._update([make_state(HandPose.POINT)], [], now=t)

        # Hold fist again past cooldown -> triggers second 'b'
        t += 1.0
        self._update([make_state(HandPose.CLOSED_FIST)], [], now=t)
        t += 0.85
        self._update([make_state(HandPose.CLOSED_FIST)], [], now=t)
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [("press", ("b",)), ("press", ("b",))])

    def test_palm_hold_sends_w_once_per_hold(self) -> None:
        """Single open palm held 0.8s sends 'w' once per hold."""
        t = self._arm_presenter(1.0)
        t += 0.5
        self._update([make_state(HandPose.POINT)], [], now=t)

        # Start palm
        t += 0.1
        self._update([make_state(HandPose.OPEN_PALM)], [], now=t)
        t += 0.4
        self._update([make_state(HandPose.OPEN_PALM)], [], now=t)
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [])

        # 0.8s hold reached -> sends 'w'
        t += 0.5
        self._update([make_state(HandPose.OPEN_PALM)], [], now=t)
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [("press", ("w",))])

        # Continuous hold does not repeat
        t += 1.0
        self._update([make_state(HandPose.OPEN_PALM)], [], now=t)
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [("press", ("w",))])

    def test_no_target_window_means_no_keys(self) -> None:
        """If target window is empty, whitespace, or the app's HUD, no keys are sent."""
        t = self._arm_presenter(1.0)
        t += 0.5
        self._update([make_state(HandPose.POINT)], [], now=t)

        # 1. Empty target window
        self.target_window = ""
        t += 0.5
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_right")], now=t)
        self.assertEqual(self.presenter.status, "No target window")
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [])

        # 2. Presenter HUD title as target
        self.target_window = "Presenter - HUD"
        t += 1.0
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_right")], now=t)
        self.assertEqual(self.presenter.status, "No target window")
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [])

        # 3. GestureApp as target
        self.target_window = "GestureApp - Mark 1"
        t += 1.0
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_right")], now=t)
        self.assertEqual(self.presenter.status, "No target window")
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [])

        # 4. Valid target restores sending
        self.target_window = "Google Slides - Presentation"
        t += 1.0
        self._update([make_state(HandPose.POINT)], [FakeEvent("swipe_right")], now=t)
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [("press", ("right",))])

    def test_auto_disarm_after_30s_without_hand(self) -> None:
        """30 seconds without any detected hand automatically disarms presenter."""
        t = self._arm_presenter(1.0)
        t += 0.5
        self._update([make_state(HandPose.POINT)], [], now=t)
        self.assertTrue(self.presenter.armed)

        # No hand for 10s -> still armed
        self._update([], [], now=t + 10.0)
        self.assertTrue(self.presenter.armed)

        # No hand reaches 30s -> auto disarms
        self._update([], [], now=t + 30.0)
        self.assertFalse(self.presenter.armed)
        self.assertEqual(self.presenter.status, "Auto-disarmed (no hand)")
        self.assertEqual(self.presenter.last_action, "Auto-disarm")

    def test_only_allowed_keys_can_be_sent(self) -> None:
        """Internal _send_key rejects any key outside ALLOWED_KEYS."""
        t = self._arm_presenter(1.0)
        t += 0.5
        self.sim_time = t

        # Disallowed keys: 'enter', 'a', 'esc', 'f5' (when allow_start_keys=False)
        self.assertFalse(self.presenter._send_key("enter", now=t))
        self.assertFalse(self.presenter._send_key("a", now=t))
        self.assertFalse(self.presenter._send_key("esc", now=t))
        self.assertFalse(self.presenter._send_key("f5", now=t))

        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [])

        # Allowed keys from ALLOWED_KEYS
        self.assertTrue(self.presenter._send_key("right", now=t))
        self.assertEqual([e for e in self.fake.events if e[0] == "press"], [("press", ("right",))])

    def test_start_keys_opt_in(self) -> None:
        """With allow_start_keys=True, f5 and esc are accepted by _send_key, but default swipe still only sends right/left."""
        pres = Presenter(
            backend=self.backend,
            target_title=lambda: self.target_window,
            allow_start_keys=True,
        )
        pres.armed = True

        # 'f5' and 'esc' are allowed
        self.sim_time = 1.0
        self.assertTrue(pres._send_key("f5", now=1.0))
        self.sim_time = 2.0
        self.assertTrue(pres._send_key("esc", now=2.0))

        # Arbitrary disallowed keys still rejected
        self.sim_time = 3.0
        self.assertFalse(pres._send_key("space", now=3.0))
        self.sim_time = 4.0
        self.assertFalse(pres._send_key("ctrl", now=4.0))

    def test_exit_gesture_and_panic_stop(self) -> None:
        """Two open palms held 1.5s sets wants_exit=True and stops."""
        h1 = make_state(HandPose.OPEN_PALM, hand_id=0)
        h2 = make_state(HandPose.OPEN_PALM, hand_id=1)

        self._arm_presenter(1.0)
        self._update([h1, h2], [], now=3.0)
        self.assertFalse(self.presenter.wants_exit())

        # 1.0s elapsed -> not yet
        self._update([h1, h2], [], now=4.0)
        self.assertFalse(self.presenter.wants_exit())

        # 1.5s elapsed -> exits and disarms
        self._update([h1, h2], [], now=4.5)
        self.assertTrue(self.presenter.wants_exit())
        self.assertFalse(self.presenter.armed)

    def test_stop_is_idempotent(self) -> None:
        """stop() can be called multiple times without error and resets state safely."""
        self._arm_presenter(1.0)
        self.presenter.stop()
        self.assertFalse(self.presenter.armed)
        self.assertEqual(self.presenter.status, "Hold thumbs-up to arm")

        # Second call does not crash
        self.presenter.stop()
        self.assertFalse(self.presenter.armed)


from app_harness import AppTestCase, H, W


class PresenterAppTests(AppTestCase):
    def setUp(self):
        super().setUp()
        self.fake_input = FakeInput(size=(1920, 1080))
        self.fake_hud_backend = FakeWindowBackend(title="Gesture Control", screen_size=(1920, 1080))
        self.app.hud = HudWindow("Gesture Control", backend=self.fake_hud_backend)
        self.presenter = Presenter(
            backend=self.fake_input,
            target_title=lambda: "Google Slides - Presentation",
            arm_hold=0.5,
            key_cooldown=0.2,
        )
        self.app.screens[PRESENTER] = PresenterScreen(self.app, presenter=self.presenter)

    def test_menu_tile_opens_presenter(self):
        self.assertEqual(self.app.mode, MENU)
        tile_labels = [b.label for b in self.app.menu_buttons]
        self.assertIn("Present", tile_labels)

        # Activate Presenter mode
        self.app.open_mode(PRESENTER)
        self.assertEqual(self.app.mode, PRESENTER)
        self.assertTrue(self.app.hud.active)
        self.assertTrue(self.app.hud_mode_active)

    def test_hud_geometry_and_exit_back_to_menu(self):
        self.app.open_mode(PRESENTER)
        rect = self.fake_hud_backend.get_rect(12345)
        self.assertEqual(rect, (1584, 884, 320, 180))

        # Panic stop returns to menu and restores window
        self.app.stop_hud_mode()
        self.assertEqual(self.app.mode, MENU)
        self.assertFalse(self.app.hud.active)
        self.assertFalse(self.app.hud_mode_active)
        self.assertEqual(self.fake_hud_backend.get_rect(12345), (100, 100, 1280, 720))

    def test_hud_rendering_armed_and_disarmed(self):
        self.app.open_mode(PRESENTER)

        # Disarmed frame
        out = self.step()
        self.assertEqual(out.shape, (H, W, 3))

        # Thumbs-up arms presenter
        thumbs_up = make_state(HandPose.THUMBS_UP)
        for _ in range(20):  # 0.6s
            out = self.step(thumbs_up)
        self.assertTrue(self.presenter.armed)
        self.assertEqual(out.shape, (H, W, 3))


if __name__ == "__main__":
    unittest.main()
