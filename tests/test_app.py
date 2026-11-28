import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import app
from feet_evaluator import FeetResult


def result(status="PASS", reason="OK", message="항목 안내"):
    return SimpleNamespace(status=status, reason=reason, message=message)


def left(status="PASS"):
    return FeetResult(status, "LEFT_FOOT", "왼발을 지지면에 놓아주세요.")


class TestAutomaticStatus(unittest.TestCase):
    def evaluate(self, height=None, trunk=None, feet=None, **conditions):
        return app.automatic_status(
            height or result(), trunk or result(), feet or left(),
            installation_confirmed=conditions.pop("installation_confirmed", True),
            **conditions,
        )

    def test_all_three_must_pass(self):
        self.assertEqual(self.evaluate(), "PASS")
        for name in ("height", "trunk", "feet"):
            for status in ("FAIL", "UNKNOWN", "CHECKING"):
                with self.subTest(name=name, status=status):
                    item = left(status) if name == "feet" else result(status)
                    self.assertEqual(self.evaluate(**{name: item}), status)

    def test_known_fail_remains_visible_with_other_unknown(self):
        self.assertEqual(
            self.evaluate(height=result("UNKNOWN"), feet=left("FAIL")), "FAIL"
        )

    def test_invalid_installation_blocks_automatic_pass(self):
        for conditions in (
            {"installation_confirmed": False}, {"frame_available": False},
            {"reference_available": False}, {"selecting_reference": True},
        ):
            with self.subTest(conditions=conditions):
                self.assertEqual(self.evaluate(**conditions), "UNKNOWN")

    def test_missing_or_wrong_scope_feet_blocks_pass(self):
        for feet in (None, result()):
            self.assertEqual(
                app.automatic_status(
                    result(), result(), feet, installation_confirmed=True,
                ), "UNKNOWN",
            )

    def test_unknown_status_is_not_pass(self):
        self.assertEqual(self.evaluate(height=result("INVALID")), "UNKNOWN")


class TestGuidance(unittest.TestCase):
    def guide(self, height=None, trunk=None, feet=None, **conditions):
        return app.select_guidance(
            height or result(), trunk or result(),
            conditions.pop("installation_confirmed", True),
            feet or left(), **conditions,
        )

    def test_tilted_trunk_suppresses_chair_instruction(self):
        self.assertEqual(
            self.guide(
                height=result("FAIL", "RAISE_CHAIR", "의자를 올려주세요."),
                trunk=result("FAIL", "TILTED", "상체를 바로 세워주세요."),
            ), "상체를 바로 세워주세요.",
        )

    def test_unknown_trunk_suppresses_chair_instruction(self):
        self.assertEqual(
            self.guide(
                height=result("FAIL", "LOWER_CHAIR", "의자를 낮춰주세요."),
                trunk=result("UNKNOWN", message="상체 검출을 확인하세요."),
            ), "상체 검출을 확인하세요.",
        )

    def test_chair_directions_include_arm_removal(self):
        for reason, message in (
            ("RAISE_CHAIR", "의자를 올려주세요."),
            ("LOWER_CHAIR", "의자를 낮춰주세요."),
        ):
            text = self.guide(height=result("FAIL", reason, message))
            self.assertIn("커프에서 팔을 빼", text)
            self.assertIn(message, text)

    def test_chair_and_lifted_foot_include_support_and_help(self):
        text = self.guide(height=result("FAIL"), feet=left("FAIL"))
        self.assertIn("발받침", text)
        self.assertIn("함께 맞출 수 없으면 도움", text)

    def test_left_foot_fail_is_not_hidden_by_height_checking(self):
        self.assertEqual(
            self.guide(height=result("CHECKING"), feet=left("FAIL")),
            left("FAIL").message.replace("왼발", "발"),
        )

    def test_missing_height_and_left_foot_are_not_called_ready(self):
        self.assertEqual(
            self.guide(height=result("UNKNOWN", message="높이 확인 불가")),
            "높이 확인 불가",
        )
        self.assertEqual(self.guide(feet=left("UNKNOWN")), left("UNKNOWN").message.replace("왼발", "발"))

    def test_camera_reference_and_confirmation_messages(self):
        for conditions, fragment in (
            ({"frame_available": False}, "카메라"),
            ({"selecting_reference": True}, "두 기준점"),
            ({"reference_available": False}, "기준선"),
            ({"installation_confirmed": False}, "설치 상태"),
        ):
            self.assertIn(fragment, self.guide(**conditions))

    def test_all_pass_retains_guidance_without_claiming_support_was_verified(self):
        text = self.guide()
        self.assertIn("발 위치", text)
        self.assertIn("자세 안내", text)
        self.assertNotIn("왼발", text)
        self.assertNotIn("오른발", text)
        self.assertNotIn("직접 확인", text)
        self.assertNotIn("준비되었습니다", text)

    def test_main_defaults_to_ten_degrees(self):
        with TemporaryDirectory() as directory:
            with patch.dict(sys.modules, {"config": SimpleNamespace(SETTINGS_DIR=Path(directory))}), patch.object(
                sys, "argv", ["app.py"]
            ), patch.object(app, "run_camera_check") as run:
                self.assertEqual(app.main(), 0)
        self.assertEqual(run.call_args.args[1].limit_deg, 10.0)
        self.assertEqual(run.call_args.args[2].tolerance_ratio, 0.05)

    def test_main_uses_saved_values_and_only_explicit_cli_overrides(self):
        from posture_settings import default_factories, defaults, save_settings, load_settings
        with TemporaryDirectory() as directory:
            path = Path(directory) / "posture_settings.json"
            parameters = defaults(default_factories())
            parameters["trunk"]["limit_deg"] = 5.
            parameters["camera_health"]["frozen_sec"] = 3.
            save_settings(path, parameters)
            with patch.dict(sys.modules, {"config": SimpleNamespace(SETTINGS_DIR=Path(directory))}):
                with patch.object(sys, "argv", ["app.py"]), patch.object(app, "run_camera_check") as run:
                    self.assertEqual(app.main(), 0)
                    self.assertEqual(run.call_args.args[1].limit_deg, 5.)
                    self.assertEqual(run.call_args.kwargs["camera_health_settings"].frozen_sec, 3.)
                with patch.object(sys, "argv", ["app.py", "--trunk-limit-deg", "7"]), patch.object(app, "run_camera_check") as run:
                    self.assertEqual(app.main(), 0)
                    self.assertEqual(run.call_args.args[1].limit_deg, 7.)
                    self.assertEqual(load_settings(path).parameters["trunk"]["limit_deg"], 5.)

    def test_bad_settings_block_main_before_camera_start(self):
        with TemporaryDirectory() as directory:
            (Path(directory) / "posture_settings.json").write_text("invalid JSON", encoding="utf-8")
            with patch.dict(sys.modules, {"config": SimpleNamespace(SETTINGS_DIR=Path(directory))}), patch.object(
                sys, "argv", ["app.py"]
            ), patch.object(app, "run_camera_check") as run, patch.object(app.traceback, "print_exc"):
                self.assertEqual(app.main(), 1)
                run.assert_not_called()


class TestPatientGuide(unittest.TestCase):
    def test_minimal_guide_draws_only_reference_lines_and_evaluated_points(self):
        import cv2
        import numpy as np
        from calibration import SupportLine
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        height = SimpleNamespace(status="PASS", heart_xy=(.55, .4))
        trunk = SimpleNamespace(status="FAIL", shoulder_xy=(.65, .25), hip_xy=(.55, .7))
        feet = FeetResult("PASS", "SUPPORTED", "", points_xy=((29, .6, .9), (31, .8, .9)))
        # Patient guides must not print coordinates, joint IDs, angles, or English labels.
        with patch.object(cv2, "putText", side_effect=AssertionError("Patient guide printed technical labels")):
            app.draw_patient_guide(image, height, trunk, feet,
                                   cuff_point=(.7, .4), support_line=SupportLine((.1, .9), (.95, .9)))
        self.assertTrue(np.array_equal(image[round(.4*359), 10], (0, 180, 255)))
        self.assertTrue(np.array_equal(image[round(.4*359), round(.55*639)], (255, 150, 0)))
        self.assertTrue(np.array_equal(image[round(.25*359), round(.65*639)], (60, 60, 230)))
        self.assertTrue(np.array_equal(image[round(.9*359), round(.6*639)], (80, 200, 80)))
        # Vertical baseline extends through the hip rather than tilting with the trunk.
        self.assertTrue(np.any(image[round(.25*359):round(.7*359), round(.55*639)] == 220))

    def test_missing_geometry_does_not_show_previous_body_or_heart(self):
        import numpy as np
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        app.draw_patient_guide(image, SimpleNamespace(heart_xy=None),
                               SimpleNamespace(shoulder_xy=None, hip_xy=None),
                               FeetResult("UNKNOWN", "MISSING", ""))
        self.assertFalse(image.any())

    def test_invalid_points_are_not_drawn(self):
        import numpy as np
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        app.draw_patient_guide(image, SimpleNamespace(heart_xy=(float("nan"), .4)),
                               SimpleNamespace(shoulder_xy=(2, .3), hip_xy=(.5, .7)),
                               FeetResult("UNKNOWN", "MISSING", "", points_xy=((29, -1., .9),)),
                               cuff_point=(float("inf"), .4))
        self.assertFalse(image.any())


if __name__ == "__main__":
    unittest.main()
