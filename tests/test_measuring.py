from types import SimpleNamespace
import unittest

import app
from feet_evaluator import FeetResult
from session_controller import SessionController


def ready():
    controller = SessionController()
    for now in (0, 0.5, 1, 1.5, 2):
        controller.update("PASS", now, installation_confirmed=True)
    return controller


def result(status="PASS", message="항목 안내"):
    return SimpleNamespace(status=status, reason="TEST", message=message)


def foot(status="PASS"):
    return FeetResult(status, "LEFT_FOOT", "왼발 위치")


class TestMeasurementStates(unittest.TestCase):
    def test_start_requires_ready(self):
        controller = SessionController()
        self.assertFalse(controller.start_measurement(0))
        self.assertEqual(controller.state, "INITIALIZING")
        controller.update("PASS", 0.1, installation_confirmed=True)
        self.assertFalse(controller.start_measurement(0.1))

    def test_fresh_ready_can_start(self):
        controller = ready()
        self.assertTrue(controller.start_measurement(2.1))
        self.assertEqual(controller.state, "MEASURING")
        self.assertEqual(controller.start_confirmed_at, 2.1)
        self.assertIsNone(controller.end_confirmed_at)

    def test_old_ready_is_not_start_permission(self):
        controller = ready()
        self.assertFalse(controller.start_measurement(3))
        self.assertEqual(controller.state, "POSTURE_CHECK")
        self.assertIsNone(controller.start_confirmed_at)

    def test_new_failure_releases_ready_before_start(self):
        controller = ready()
        controller.update("FAIL", 2.1, installation_confirmed=True)
        self.assertFalse(controller.start_measurement(2.1))

    def test_errors_and_camera_loss_do_not_end_measurement(self):
        controller = ready()
        controller.start_measurement(2)
        for now, status, confirmed in (
            (2.1, "FAIL", True), (2.2, "UNKNOWN", True),
            (2.3, "CHECKING", True), (5, "UNKNOWN", False),
        ):
            value = controller.update(status, now, installation_confirmed=confirmed)
            self.assertEqual(value.state, "MEASURING")
            self.assertEqual(value.manual_count, 0)
        self.assertAlmostEqual(value.measurement_elapsed_sec, 3)
        self.assertIsNone(controller.end_confirmed_at)

    def test_repeated_start_does_not_restart_clock(self):
        controller = ready()
        controller.start_measurement(2)
        self.assertFalse(controller.start_measurement(3))
        self.assertEqual(controller.start_confirmed_at, 2)

    def test_reset_locked_and_legacy_confirmation_ignored_during_measurement(self):
        controller = ready()
        controller.start_measurement(2)
        self.assertFalse(controller.reset(2.1))
        self.assertFalse(controller.toggle_manual("RIGHT_FOOT", 2.1))
        self.assertFalse(controller.new_session(2.1))
        self.assertEqual(controller.state, "MEASURING")
        self.assertEqual(controller.manual_confirmations, {})
        self.assertEqual(controller.drain_events(), ())

    def test_end_requires_user_confirmation_and_freezes_duration(self):
        controller = ready()
        controller.start_measurement(2)
        controller.update("FAIL", 4, installation_confirmed=True)
        self.assertTrue(controller.complete_measurement(5))
        self.assertEqual(controller.state, "COMPLETED")
        self.assertEqual(controller.end_confirmed_at, 5)
        value = controller.update("UNKNOWN", 10, installation_confirmed=False)
        self.assertEqual(value.state, "COMPLETED")
        self.assertEqual(value.auto_status, "FAIL")
        self.assertEqual(value.measurement_elapsed_sec, 3)
        self.assertFalse(controller.complete_measurement(11))
        self.assertEqual(controller.end_confirmed_at, 5)

    def test_end_allowed_when_camera_unavailable(self):
        controller = ready()
        controller.start_measurement(2)
        controller.update("UNKNOWN", 4, installation_confirmed=False)
        self.assertTrue(controller.complete_measurement(4))
        self.assertEqual(controller.snapshot(4).state, "COMPLETED")

    def test_end_outside_measurement_is_ignored(self):
        controller = ready()
        self.assertFalse(controller.complete_measurement(2))
        self.assertEqual(controller.state, "READY")

    def test_new_session_does_not_reuse_old_confirmations(self):
        controller = ready()
        controller.start_measurement(2)
        controller.complete_measurement(3)
        self.assertTrue(controller.new_session(4))
        value = controller.snapshot(4)
        self.assertEqual(value.state, "INITIALIZING")
        self.assertEqual(value.manual_count, 0)
        self.assertEqual(value.measurement_elapsed_sec, 0)
        self.assertIsNone(controller.start_confirmed_at)
        self.assertIsNone(controller.end_confirmed_at)


class TestMeasuringGuidance(unittest.TestCase):
    def test_normal_guidance(self):
        text = app.select_measurement_guidance(result(), result(), foot(), result())
        self.assertIn("움직이거나 말하지", text)

    def test_height_error_never_orders_chair_adjustment(self):
        text = app.select_measurement_guidance(
            result("FAIL", "의자를 올리고 커프에서 팔을 빼세요."),
            result(), foot(), result(),
        )
        self.assertIn("오류", text)
        self.assertNotIn("의자를", text)
        self.assertNotIn("팔을 빼", text)
        self.assertIn("종료 후", text)

    def test_motion_error_is_a_measurement_error(self):
        self.assertEqual(
            app.measurement_status(result(), result(), foot(), result("FAIL"),
                                   installation_confirmed=True), "FAIL",
        )

    def test_warmup_is_checking_not_pass(self):
        self.assertEqual(
            app.measurement_status(result(), result(), foot(), result("CHECKING"),
                                   installation_confirmed=True), "CHECKING",
        )

    def test_camera_and_calibration_failure_are_unknown(self):
        for condition in (
            {"frame_available": False}, {"reference_available": False},
            {"cuff_reference_available": False}, {"installation_confirmed": False},
        ):
            self.assertEqual(
                app.measurement_status(
                    result(), result(), foot(), result(),
                    **{"installation_confirmed": True, **condition},
                ), "UNKNOWN",
            )

    def test_known_error_is_visible_with_another_unknown(self):
        self.assertEqual(
            app.measurement_status(result("FAIL"), result(), foot(), result("UNKNOWN"),
                                   installation_confirmed=True), "FAIL",
        )

    def test_unknown_input_does_not_claim_normal(self):
        self.assertEqual(
            app.measurement_status(result(), result(), foot(), result("INVALID"),
                                   installation_confirmed=True), "UNKNOWN",
        )
        text = app.select_measurement_guidance(
            result(), result(), foot(), result(), frame_available=False,
        )
        self.assertIn("할 수 없습니다", text)


if __name__ == "__main__":
    unittest.main()
