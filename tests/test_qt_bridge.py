import unittest
from unittest.mock import patch
import sqlite3

import numpy as np

from qt_bridge import UiBridge


class TestUiBridge(unittest.TestCase):
    def poll(self, bridge, **overrides):
        return bridge.poll(**{
            "delay_ms": 1,
            "selection_token": None, "click_callback": lambda *args: None,
            "can_confirm": False, "simulation": None, "timestamp_sec": 1., **overrides,
        })

    def test_initial_installation_confirmation_waits_for_valid_references(self):
        bridge = UiBridge(confirm_installation=True)
        self.assertEqual(self.poll(bridge), 255)
        self.assertEqual(self.poll(bridge, can_confirm=True), ord("i"))
        self.assertEqual(self.poll(bridge, can_confirm=True), 255)

    def test_setup_preview_never_confirms_installation(self):
        bridge = UiBridge(setup_only=True, confirm_installation=True)
        self.assertEqual(self.poll(bridge, can_confirm=True), 255)
        bridge.key("s", 0)
        self.assertEqual(self.poll(bridge), 255)

    def test_stop_has_priority_over_queued_actions(self):
        bridge = UiBridge()
        bridge.key("s", 0)
        bridge.stop()
        self.assertEqual(self.poll(bridge), ord("q"))

    def test_commands_from_previous_installation_are_discarded(self):
        bridge = UiBridge()
        bridge.reset_commands()
        bridge.key("s", 0)
        self.assertEqual(self.poll(bridge), 255)
        bridge.key("s", bridge.generation)
        self.assertEqual(self.poll(bridge), ord("s"))

    def test_legacy_manual_commands_are_ignored(self):
        bridge = UiBridge()
        bridge._post("MANUAL", ("RIGHT_FOOT", True), 0)
        self.assertEqual(self.poll(bridge), 255)
        self.assertFalse(hasattr(bridge, "manual"))

    def test_legacy_number_keys_are_ignored(self):
        bridge = UiBridge()
        for key in "1234567":
            bridge.key(key, 0)
            self.assertEqual(self.poll(bridge), 255)

    def test_click_requires_current_frozen_selection_token(self):
        bridge = UiBridge()
        received = []
        bridge.click(100, 200, 1, 0)
        self.poll(bridge, selection_token=2, click_callback=lambda *args: received.append(args))
        self.assertEqual(received, [])
        bridge.click(100, 200, 2, 0)
        self.poll(bridge, selection_token=2, click_callback=lambda *args: received.append(args))
        self.assertEqual(received, [(100, 200)])

    def test_frame_mailbox_keeps_only_latest_owned_copy(self):
        bridge = UiBridge()
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        bridge.publish(image, {"state": "POSTURE_CHECK", "logging_error": False})
        image.fill(10)
        bridge.publish(image, {"state": "READY", "logging_error": False})
        image.fill(20)
        shown, state = bridge.take()
        self.assertTrue(np.all(shown == 10))
        self.assertEqual(state["state"], "READY")
        self.assertIsNone(bridge.take())

    def test_queue_is_bounded(self):
        bridge = UiBridge()
        for _ in range(1000):
            bridge.key("o", 0)
        self.assertEqual(len(bridge._commands), 32)

    def test_slow_processing_is_stale(self):
        bridge = UiBridge(clock=lambda: 2.)
        self.assertTrue(bridge.sample_stale(1.))
        self.assertFalse(bridge.sample_stale(1.8))

    def test_slider_updates_request_a_whole_new_sample(self):
        class Source:
            def adjust(self, *args):
                self.args = args
        source = Source()
        bridge = UiBridge()
        bridge.adjust("foot_lift", .1, 0)
        self.poll(bridge, simulation=source)
        self.assertEqual(source.args, ("foot_lift", .1, 1.))
        self.assertTrue(bridge.consume_resample())
        self.assertFalse(bridge.consume_resample())

    def test_preview_cannot_apply_slider_updates(self):
        bridge = UiBridge(setup_only=True)
        bridge.adjust("foot_lift", .1, 0)
        self.poll(bridge)
        self.assertFalse(bridge.consume_resample())

    def test_summary_read_failure_never_reuses_previous_session_result(self):
        bridge = UiBridge()
        bridge._summary_id = "previous"
        bridge._summary = {"warning_count": 0}
        with patch("qt_bridge.read_summary", side_effect=sqlite3.OperationalError("read failed")):
            bridge.publish(np.zeros((2, 2, 3), dtype=np.uint8), {
                "state": "COMPLETED", "session_id": "new", "database_path": "unused.db",
                "logging_error": False,
            })
        _, state = bridge.take()
        self.assertIsNone(state["summary"])
        self.assertIn("summary_error", state)


if __name__ == "__main__":
    unittest.main()
