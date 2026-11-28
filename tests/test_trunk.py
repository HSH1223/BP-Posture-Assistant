# tests/test_trunk.py
import math
import unittest

from app import automatic_status, select_guidance
from feet_evaluator import FeetResult
from posture_evaluator import (
    HeightEvaluator,
    HeightResult,
    Landmark2D,
)
from trunk_evaluator import (
    TrunkEvaluator,
    TrunkResult,
    TrunkSettings,
)


HIP = Landmark2D(0.4, 0.8, 0.9, 0.9)


def observe(engine, now, shoulder_x=0.4, **changes):
    arguments = dict(
        shoulder=Landmark2D(
            shoulder_x, 0.3, 0.9, 0.9
        ),
        hip=HIP,
        image_width=640,
        image_height=360,
        timestamp_sec=now,
        installation_confirmed=True,
    )
    arguments.update(changes)
    return engine.update(**arguments)


def settle(engine, shoulder_x=0.4, **changes):
    result = None
    for now in (0.0, 0.5, 1.0):
        result = observe(
            engine,
            now,
            shoulder_x,
            **changes,
        )
    return result


class TestTrunkEvaluator(unittest.TestCase):
    def test_upright_requires_one_second(self):
        engine = TrunkEvaluator()

        self.assertEqual(
            observe(engine, 0).status,
            "CHECKING",
        )
        self.assertEqual(
            observe(engine, 0.5).status,
            "CHECKING",
        )

        result = observe(engine, 1)
        self.assertEqual(result.status, "PASS")
        self.assertAlmostEqual(result.angle_deg, 0)

    def test_aspect_ratio_changes_the_angle(self):
        wide = settle(
            TrunkEvaluator(),
            0.5,
        )
        narrow = settle(
            TrunkEvaluator(),
            0.5,
            image_width=360,
            image_height=640,
        )

        expected = math.degrees(
            math.atan2(
                0.1 * 640,
                0.5 * 360,
            )
        )

        self.assertAlmostEqual(
            wide.angle_deg,
            expected,
        )
        self.assertEqual(wide.status, "FAIL")
        self.assertEqual(narrow.status, "PASS")

    def test_default_limit_is_ten_degrees(self):
        self.assertEqual(TrunkSettings().limit_deg, 10.0)

    def test_ten_degree_boundary_is_inclusive(self):
        dx = math.tan(math.radians(10)) * (0.5 * 360) / 640
        result = settle(TrunkEvaluator(), 0.4 + dx)

        self.assertAlmostEqual(result.angle_deg, 10)
        self.assertEqual(result.status, "PASS")

    def test_angles_on_either_side_of_default_limit(self):
        for angle, expected in ((9.999, "PASS"), (10.001, "FAIL"), (15, "FAIL")):
            for direction in (-1, 1):
                with self.subTest(angle=angle, direction=direction):
                    dx = math.tan(math.radians(angle)) * (0.5 * 360) / 640
                    result = settle(TrunkEvaluator(), 0.4 + direction * dx)
                    self.assertAlmostEqual(result.angle_deg, angle)
                    self.assertEqual(result.status, expected)

    def test_configured_limit_boundary_is_inclusive(self):
        # 15°는 기본값이 아니라 사용자가 지정한 설정값으로 검증합니다.
        for limit in (5, 12, 15):
            for offset, expected in ((0, "PASS"), (0.001, "FAIL")):
                with self.subTest(limit=limit, offset=offset):
                    angle = limit + offset
                    dx = math.tan(math.radians(angle)) * (0.5 * 360) / 640
                    result = settle(
                        TrunkEvaluator(TrunkSettings(limit_deg=limit)),
                        0.4 + dx,
                    )
                    self.assertAlmostEqual(result.angle_deg, angle)
                    self.assertEqual(result.status, expected)

    def test_both_lean_directions_are_evaluated(self):
        left = settle(
            TrunkEvaluator(),
            0.3,
        )
        right = settle(
            TrunkEvaluator(),
            0.5,
        )

        self.assertAlmostEqual(
            left.angle_deg,
            right.angle_deg,
        )
        self.assertEqual(left.status, "FAIL")
        self.assertEqual(right.status, "FAIL")

    def test_missing_joint_clears_old_pass_and_coordinates(self):
        engine = TrunkEvaluator()
        settle(engine)

        missing = observe(
            engine,
            1.1,
            shoulder=None,
        )

        self.assertEqual(
            missing.status,
            "CHECKING",
        )
        self.assertIsNone(missing.angle_deg)
        self.assertIsNone(missing.shoulder_xy)

        self.assertEqual(
            observe(
                engine,
                1.6,
                shoulder=None,
            ).status,
            "UNKNOWN",
        )

    def test_low_presence_is_unavailable(self):
        engine = TrunkEvaluator()
        hidden = Landmark2D(
            0.4, 0.3, 0.9, 0.49
        )

        observe(
            engine,
            0,
            shoulder=hidden,
        )

        self.assertEqual(
            observe(
                engine,
                0.5,
                shoulder=hidden,
            ).status,
            "UNKNOWN",
        )

    def test_recovery_requires_one_second(self):
        engine = TrunkEvaluator(
            TrunkSettings(ema_alpha=1)
        )
        settle(engine, 0.5)

        self.assertEqual(
            observe(engine, 1.1).status,
            "CHECKING",
        )

        observe(engine, 1.6)

        self.assertEqual(
            observe(engine, 2.1).status,
            "PASS",
        )

    def test_gap_and_setup_confirmation(self):
        engine = TrunkEvaluator()
        settle(engine)

        self.assertEqual(
            observe(engine, 3).status,
            "CHECKING",
        )

        result = observe(
            engine,
            3.1,
            installation_confirmed=False,
        )

        self.assertEqual(
            result.reason,
            "INSTALLATION_UNCONFIRMED",
        )

    def test_invalid_geometry_dimensions_timestamp_settings(self):
        result = observe(
            TrunkEvaluator(),
            0,
            hip=Landmark2D(
                0.4, 0.31, 0.9, 0.9
            ),
        )
        self.assertEqual(result.status, "UNKNOWN")

        with self.assertRaises(ValueError):
            observe(
                TrunkEvaluator(),
                0,
                image_width=0,
            )

        engine = TrunkEvaluator()
        observe(engine, 0)

        with self.assertRaises(ValueError):
            observe(engine, 0)

        for limit in (0, 90, math.nan):
            with self.assertRaises(ValueError):
                TrunkSettings(limit_deg=limit)

    def test_height_can_align_while_trunk_fails(self):
        height_engine = HeightEvaluator()
        trunk_engine = TrunkEvaluator()

        shoulder = Landmark2D(
            0.5, 0.3, 0.9, 0.9
        )

        for now in (0.0, 0.5, 1.0):
            height = height_engine.update(
                shoulder,
                HIP,
                (0.7, 0.475),
                now,
                marker_status="DETECTED",
                installation_confirmed=True,
            )
            trunk = observe(
                trunk_engine,
                now,
                shoulder_x=0.5,
            )

        self.assertEqual(height.status, "PASS")
        self.assertEqual(trunk.status, "FAIL")

        self.assertIn(
            "상체",
            select_guidance(
                height, trunk, True,
                FeetResult("PASS", "LEFT_SUPPORTED", "왼발 지지 확인"),
            ),
        )

    def test_trunk_guidance_precedes_chair_adjustment(self):
        height = HeightResult(
            "FAIL",
            "RAISE_CHAIR",
            "의자를 올려주세요.",
        )
        trunk = TrunkResult(
            "FAIL",
            "TILTED",
            "상체를 바로 세우세요.",
        )

        self.assertEqual(
            select_guidance(
                height, trunk, True,
                FeetResult("PASS", "LEFT_SUPPORTED", "왼발 지지 확인"),
            ),
            trunk.message,
        )

    def test_two_passes_without_feet_evaluation_do_not_pass(self):
        height = HeightResult("PASS", "ALIGNED", "높이 정상")
        trunk = TrunkResult("PASS", "UPRIGHT", "상체 정상")

        self.assertEqual(
            select_guidance(height, trunk, True),
            "발 위치 자동 평가 연결을 확인하세요.",
        )
        self.assertEqual(
            automatic_status(
                height, trunk, None, installation_confirmed=True,
            ),
            "UNKNOWN",
        )

    def test_three_passes_retain_guidance_without_manual_confirmation(self):
        height = HeightResult("PASS", "ALIGNED", "높이 정상")
        trunk = TrunkResult("PASS", "UPRIGHT", "상체 정상")
        feet = FeetResult("PASS", "LEFT_SUPPORTED", "왼발 지지 확인")

        message = select_guidance(height, trunk, True, feet)
        self.assertIn("발 위치", message)
        self.assertIn("자세 안내", message)
        self.assertNotIn("왼발", message)
        self.assertNotIn("오른발", message)
        self.assertNotIn("직접 확인", message)
        self.assertNotIn("자세가 준비되었습니다", message)


if __name__ == "__main__":
    unittest.main()