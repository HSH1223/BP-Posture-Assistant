import math
import unittest

from session_controller import (
    MANUAL_ITEMS, POSTURE_GUIDANCE, READINESS_POLICY, SessionController, SessionSettings,
)


def ready_controller():
    controller = SessionController()
    for now in (0, 0.5, 1, 1.5, 2):
        controller.update("PASS", now, installation_confirmed=True)
    return controller


class TestSessionController(unittest.TestCase):
    def test_unconfirmed_installation_is_initializing(self):
        controller = SessionController()
        snapshot = controller.update("PASS", 0, installation_confirmed=False)
        self.assertEqual(snapshot.state, "INITIALIZING")
        self.assertEqual(snapshot.manual_count, 0)

    def test_automatic_pass_alone_reaches_ready_after_two_seconds(self):
        controller = SessionController()
        for now in (0, 0.5, 1, 1.5, 1.99):
            snapshot = controller.update("PASS", now, installation_confirmed=True)
            self.assertEqual(snapshot.state, "POSTURE_CHECK")
        snapshot = controller.update("PASS", 2, installation_confirmed=True)
        self.assertEqual(snapshot.state, "READY")
        self.assertEqual(snapshot.remaining_sec, 0)

    def test_guidance_does_not_create_manual_confirmations(self):
        controller = ready_controller()
        self.assertEqual(len(POSTURE_GUIDANCE), 3)
        self.assertEqual(controller.manual_confirmations, {})
        self.assertEqual(controller.drain_events(), ())
        snapshot = controller.snapshot(2)
        self.assertEqual((snapshot.manual_count, snapshot.manual_total), (0, 0))
        self.assertIsNone(snapshot.next_manual_item)
        self.assertEqual(READINESS_POLICY, "AUTO_THREE_PASS_GUIDANCE_ONLY_V2")

    def test_legacy_manual_actions_cannot_complete_guidance(self):
        controller = SessionController()
        for key, _ in MANUAL_ITEMS:
            self.assertFalse(controller.toggle_manual(key, 0))
        self.assertEqual(controller.manual_confirmations, {})
        self.assertEqual(controller.drain_events(), ())
        self.assertEqual(controller.state, "INITIALIZING")

    def test_legacy_manual_actions_cannot_override_nonpass(self):
        for status in ("FAIL", "UNKNOWN", "CHECKING"):
            with self.subTest(status=status):
                controller = SessionController()
                for key, _ in MANUAL_ITEMS:
                    controller.toggle_manual(key, 0)
                for now in (0, 0.5, 1, 1.5, 2, 2.5):
                    snapshot = controller.update(status, now, installation_confirmed=True)
                self.assertEqual(snapshot.state, "POSTURE_CHECK")
                self.assertEqual(snapshot.auto_status, status)
                self.assertEqual(snapshot.held_sec, 0)
                self.assertEqual(controller.drain_events(), ())

    def test_every_nonpass_releases_ready(self):
        for status in ("FAIL", "UNKNOWN", "CHECKING"):
            with self.subTest(status=status):
                controller = ready_controller()
                snapshot = controller.update(status, 2.1, installation_confirmed=True)
                self.assertEqual(snapshot.state, "POSTURE_CHECK")
                self.assertEqual(snapshot.auto_status, status)
                self.assertEqual(snapshot.held_sec, 0)
                self.assertEqual(controller.drain_events(), ())

    def test_recovery_requires_a_whole_new_hold(self):
        controller = ready_controller()
        controller.update("CHECKING", 2.1, installation_confirmed=True)
        for now in (2.2, 2.7, 3.2, 3.7):
            self.assertNotEqual(controller.update("PASS", now, installation_confirmed=True).state, "READY")
        self.assertEqual(controller.update("PASS", 4.2, installation_confirmed=True).state, "READY")

    def test_legacy_manual_action_does_not_release_or_restart_ready(self):
        controller = ready_controller()
        self.assertFalse(controller.toggle_manual("RIGHT_FOOT", 2.1))
        self.assertEqual(controller.state, "READY")
        self.assertEqual(controller.update("PASS", 2.1, installation_confirmed=True).state, "READY")

    def test_installation_reset_restarts_automatic_hold_without_manual_events(self):
        controller = ready_controller()
        self.assertTrue(controller.reset(2.1, "CAMERA_LOSS"))
        self.assertEqual(controller.state, "INITIALIZING")
        self.assertEqual(controller.manual_confirmations, {})
        self.assertEqual(controller.drain_events(), ())
        self.assertEqual(controller.update("PASS", 2.1, installation_confirmed=True).held_sec, 0)

    def test_installation_loss_releases_ready(self):
        controller = ready_controller()
        snapshot = controller.update("PASS", 2.1, installation_confirmed=False)
        self.assertEqual(snapshot.state, "INITIALIZING")
        self.assertFalse(controller.start_measurement(2.1))

    def test_long_processing_gap_restarts_ready_hold(self):
        controller = ready_controller()
        snapshot = controller.update("PASS", 5, installation_confirmed=True)
        self.assertEqual(snapshot.state, "POSTURE_CHECK")
        self.assertEqual(snapshot.held_sec, 0)

    def test_short_gaps_do_not_restart_hold(self):
        controller = ready_controller()
        self.assertEqual(controller.update("PASS", 2.5, installation_confirmed=True).state, "READY")

    def test_returned_legacy_mapping_cannot_change_state(self):
        controller = ready_controller()
        values = controller.manual_confirmations
        values["RIGHT_FOOT"] = True
        self.assertEqual(controller.manual_confirmations, {})
        self.assertEqual(controller.drain_events(), ())

    def test_invalid_settings_and_status(self):
        for value in (0, -1, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                SessionSettings(ready_sec=value)
        with self.assertRaises(ValueError):
            SessionSettings(max_update_gap_sec=0)
        with self.assertRaises(ValueError):
            SessionController().update("INVALID", 0, installation_confirmed=True)

    def test_invalid_time_and_unknown_manual_item(self):
        controller = SessionController()
        controller.update("PASS", 1, installation_confirmed=True)
        for now in (math.nan, -1, True, 0.9):
            with self.assertRaises(ValueError):
                controller.reset(now)
        with self.assertRaises(ValueError):
            controller.update("PASS", 1, installation_confirmed=True)
        with self.assertRaises(ValueError):
            controller.toggle_manual("UNKNOWN_ITEM", 1)

    def test_custom_ready_duration(self):
        controller = SessionController(SessionSettings(ready_sec=0.5))
        controller.update("PASS", 0, installation_confirmed=True)
        self.assertEqual(controller.update("PASS", 0.5, installation_confirmed=True).state, "READY")


if __name__ == "__main__":
    unittest.main()
