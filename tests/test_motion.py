import math
import unittest

from motion_evaluator import MotionEvaluator, MotionSettings
from posture_evaluator import Landmark2D


def points(dx=0, dy=0):
    return {
        index: Landmark2D(
            0.5 + dx, y + dy, 0.9, 0.9
        )
        for index, y in (
            (11, 0.25),
            (23, 0.65),
            (25, 0.8),
            (27, 0.95),
        )
    }


def observe(
    engine,
    now,
    body=None,
    width=640,
    height=360,
    measuring=True,
    confirmed=True,
):
    return engine.update(
        points() if body is None else body,
        width,
        height,
        now,
        measuring=measuring,
        installation_confirmed=confirmed,
    )


def steady(engine=None, start=0, body=None):
    engine = engine or MotionEvaluator()
    result = None

    for index in range(6):
        result = observe(
            engine,
            start + index * 0.5,
            body,
        )

    return engine, result


class TestMotionEvaluator(unittest.TestCase):
    def test_disabled_does_not_claim_pass(self):
        result = observe(
            MotionEvaluator(), 0, measuring=False
        )
        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(result.reason, "NOT_MEASURING")
        self.assertEqual(result.window_count, 0)

    def test_installation_confirmation_is_required(self):
        result = observe(
            MotionEvaluator(), 0, confirmed=False
        )
        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(
            result.reason, "INSTALLATION_UNCONFIRMED"
        )

    def test_initial_history_and_pass_hold(self):
        engine = MotionEvaluator()

        for now in (0, 0.5, 1, 1.5, 2):
            self.assertEqual(
                observe(engine, now).status,
                "CHECKING",
            )

        result = observe(engine, 2.5)
        self.assertEqual(result.status, "PASS")
        self.assertEqual(result.reason, "STILL")
        self.assertEqual(result.motion_ratio, 0)

    def test_mean_pixel_displacement_divided_by_torso(self):
        engine = MotionEvaluator()
        observe(engine, 0)

        result = observe(
            engine, 0.5, points(dx=0.01)
        )

        self.assertAlmostEqual(
            result.motion_ratio,
            (0.01 * 640) / (0.4 * 360),
        )
        self.assertEqual(
            result.used_ids, (11, 23, 25, 27)
        )
        self.assertTrue(result.sampled)

    def test_raw_motion_is_not_ema_smoothed(self):
        engine = MotionEvaluator()
        observe(engine, 0)

        result = observe(
            engine, 0.5, points(dx=0.01)
        )

        self.assertGreater(
            result.motion_ratio, 0.04
        )
        self.assertEqual(
            result.exceed_count, 1
        )

    def test_two_of_three_votes_with_fail_hold(self):
        engine = MotionEvaluator()
        result = None

        for index, dx in enumerate(
            (0, 0.02, 0.04, 0.04, 0.06, 0.08)
        ):
            result = observe(
                engine,
                index * 0.5,
                points(dx=dx),
            )

            if index == 3:
                self.assertEqual(
                    result.status, "CHECKING"
                )
                self.assertEqual(
                    result.exceed_count, 2
                )

        self.assertEqual(result.status, "FAIL")
        self.assertEqual(result.reason, "MOVEMENT")
        self.assertEqual(result.exceed_count, 2)

    def test_one_of_three_exceeds_does_not_fail(self):
        engine = MotionEvaluator()

        for index, dx in enumerate(
            (0, 0.02, 0.02, 0.02, 0.04, 0.04)
        ):
            result = observe(
                engine,
                index * 0.5,
                points(dx=dx),
            )

        self.assertEqual(result.status, "PASS")
        self.assertEqual(result.exceed_count, 1)

    def test_frames_inside_interval_do_not_add_votes(self):
        engine = MotionEvaluator()

        for index in range(5):
            result = observe(
                engine, index / 10
            )
            self.assertFalse(result.sampled)
            self.assertEqual(
                result.window_count, 0
            )

        result = observe(engine, 0.5)
        self.assertTrue(result.sampled)
        self.assertEqual(result.window_count, 1)

        result = observe(engine, 0.6)
        self.assertFalse(result.sampled)
        self.assertEqual(result.window_count, 1)

    def test_resolution_scaling_does_not_change_ratio(self):
        ratios = []

        for width, height in (
            (640, 360),
            (1280, 720),
        ):
            engine = MotionEvaluator()
            observe(
                engine, 0,
                width=width, height=height,
            )

            result = observe(
                engine, 0.5,
                points(dx=0.01),
                width, height,
            )
            ratios.append(result.motion_ratio)

        self.assertAlmostEqual(*ratios)

    def test_equal_pixel_horizontal_and_vertical_displacements_match(self):
        ratios = []

        for body in (
            points(dx=0.01),
            points(dy=6.4 / 360),
        ):
            engine = MotionEvaluator()
            observe(engine, 0)
            ratios.append(
                observe(engine, 0.5, body).motion_ratio
            )

        self.assertAlmostEqual(*ratios)

    def test_threshold_boundary_is_not_exceeded(self):
        engine = MotionEvaluator()
        observe(engine, 0)

        result = observe(
            engine, 0.5,
            points(dx=0.04 * 144 / 640),
        )

        self.assertAlmostEqual(
            result.motion_ratio, 0.04
        )
        self.assertEqual(result.exceed_count, 0)

    def test_three_joints_are_sufficient(self):
        body = points()
        del body[27]

        _, result = steady(body=body)

        self.assertEqual(result.status, "PASS")
        self.assertEqual(
            result.used_ids, (11, 23, 25)
        )

    def test_two_joints_become_unknown(self):
        body = points()
        del body[25]
        del body[27]

        engine = MotionEvaluator()

        self.assertEqual(
            observe(engine, 0, body).status,
            "CHECKING",
        )

        result = observe(engine, 0.5, body)
        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(
            result.reason, "INSUFFICIENT_JOINTS"
        )

    def test_torso_endpoints_are_required_for_normalization(self):
        body = points()
        del body[11]

        engine = MotionEvaluator()
        observe(engine, 0, body)

        result = observe(engine, 0.5, body)
        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(
            result.reason,
            "TORSO_LANDMARKS_MISSING",
        )

    def test_arm_and_right_side_landmarks_are_not_read(self):
        class LeftBodyOnly(dict):
            def get(self, key, default=None):
                if key not in (11, 23, 25, 27):
                    raise AssertionError(
                        "Unexpected joint was read"
                    )
                return super().get(key, default)

        _, result = steady(
            body=LeftBodyOnly(points())
        )
        self.assertEqual(result.status, "PASS")

    def test_low_confidence_points_cannot_form_pairs(self):
        body = points()
        body[25] = Landmark2D(
            0.5, 0.8, 0.59, 0.9
        )
        body[27] = Landmark2D(
            0.5, 0.95, 0.9, 0.49
        )

        _, result = steady(body=body)

        self.assertEqual(result.status, "UNKNOWN")
        self.assertIsNone(result.motion_ratio)

    def test_missing_frame_immediately_discards_cached_pass_and_votes(self):
        engine, _ = steady()

        result = observe(engine, 2.6, {})

        self.assertEqual(result.status, "CHECKING")
        self.assertIsNone(result.motion_ratio)
        self.assertEqual(result.window_count, 0)
        self.assertEqual(result.points_xy, ())

        self.assertEqual(
            observe(engine, 3.1, {}).status,
            "UNKNOWN",
        )

    def test_recovery_requires_fresh_history(self):
        engine, _ = steady()
        observe(engine, 2.6, {})

        for now in (
            2.7, 3.2, 3.7, 4.2, 4.7
        ):
            self.assertEqual(
                observe(engine, now).status,
                "CHECKING",
            )

        self.assertEqual(
            observe(engine, 5.2).status,
            "PASS",
        )

    def test_stopping_and_restarting_clears_history(self):
        engine, _ = steady()

        observe(
            engine, 2.6, measuring=False
        )

        result = observe(engine, 10)

        self.assertEqual(result.status, "CHECKING")
        self.assertEqual(result.window_count, 0)

    def test_camera_time_gap_does_not_reuse_pass(self):
        engine, _ = steady()

        result = observe(engine, 3.1)

        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(
            result.reason, "TIMESTAMP_GAP"
        )
        self.assertEqual(result.window_count, 0)

    def test_old_comparison_is_rejected(self):
        engine = MotionEvaluator(
            MotionSettings(unknown_sec=1)
        )
        observe(engine, 0)

        result = observe(engine, 0.8)

        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(
            result.reason, "COMPARISON_TOO_OLD"
        )

    def test_frame_size_change_requires_reset(self):
        engine, _ = steady()

        result = observe(
            engine, 2.6,
            width=1280, height=720,
        )

        self.assertEqual(
            result.reason,
            "FRAME_SIZE_CHANGED_RESET_R",
        )
        self.assertEqual(
            observe(engine, 2.7).status,
            "UNKNOWN",
        )

        engine.reset()

        self.assertEqual(
            observe(engine, 0).status,
            "CHECKING",
        )

    def test_tiny_torso_does_not_claim_still(self):
        body = points()
        body[23] = Landmark2D(
            0.5, 0.26, 0.9, 0.9
        )

        result = observe(
            MotionEvaluator(), 0, body
        )

        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(
            result.reason,
            "TORSO_SCALE_UNCERTAIN",
        )

    def test_input_mapping_changes_do_not_mutate_reference_snapshot(self):
        engine = MotionEvaluator()
        body = points()
        observe(engine, 0, body)

        body[11] = Landmark2D(
            0.9, 0.25, 0.9, 0.9
        )

        self.assertEqual(
            observe(engine, 0.5).motion_ratio,
            0,
        )

    def test_changing_joint_set_cannot_keep_old_pass(self):
        first = points()
        del first[27]

        engine, _ = steady(body=first)

        second = points()
        del second[25]

        result = observe(
            engine, 2.6, second
        )

        self.assertEqual(result.status, "CHECKING")
        self.assertEqual(
            result.reason, "JOINT_SET_CHANGED"
        )
        self.assertEqual(result.window_count, 0)

    def test_persistent_pairing_failure_becomes_unknown(self):
        engine = MotionEvaluator()

        for index in range(7):
            body = points()
            del body[
                25 if index % 2 else 27
            ]

            result = observe(
                engine, index / 10, body
            )

        self.assertEqual(result.status, "UNKNOWN")
        self.assertEqual(
            result.reason, "JOINT_SET_CHANGED"
        )

    def test_fail_recovers_after_fresh_normal_votes_and_hold(self):
        engine = MotionEvaluator()

        for index in range(6):
            result = observe(
                engine,
                index * 0.5,
                points(dx=index * 0.01),
            )

        self.assertEqual(result.status, "FAIL")

        for now in (3, 3.5, 4, 4.5):
            result = observe(
                engine,
                now,
                points(dx=0.05),
            )

        self.assertEqual(result.status, "PASS")

    def test_invalid_settings_dimensions_and_times(self):
        for change in (
            {"interval_sec": 0},
            {"max_interval_sec": 0.4},
            {"threshold_ratio": math.nan},
            {"visibility_min": True},
            {"min_valid_joints": 2},
            {"window_size": 0},
            {"exceed_votes": 4},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    MotionSettings(**change)

        engine = MotionEvaluator()
        observe(engine, 0)

        for now in (
            0, -1, math.nan, True
        ):
            with self.assertRaises(ValueError):
                observe(engine, now)

        with self.assertRaises(ValueError):
            observe(
                MotionEvaluator(), 0, width=0
            )


if __name__ == "__main__":
    unittest.main()