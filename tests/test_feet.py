import math
import unittest

from feet_evaluator import (
    FeetEvaluator,
    FeetSettings,
    SupportLine,
)
from posture_evaluator import Landmark2D


FLOOR = SupportLine(
    (0.1, 0.9), (0.9, 0.9)
)


def feet(left_y=0.89):
    return {
        29: Landmark2D(
            0.3, left_y, 0.9, 0.9
        ),
        31: Landmark2D(
            0.4, left_y, 0.9, 0.9
        ),
    }


def observe(
    engine,
    now,
    points=None,
    line=FLOOR,
    confirmed=True,
):
    return engine.update(
        feet() if points is None else points,
        line,
        now,
        installation_confirmed=confirmed,
    )


def settle(
    engine,
    points=None,
    line=FLOOR,
    start=0,
):
    result = None

    for delta in (0, 0.5, 1.0):
        result = observe(
            engine,
            start + delta,
            points,
            line,
        )

    return result


class TestSupportLine(unittest.TestCase):
    def test_slope_and_reversed_point_order(self):
        forward = SupportLine(
            (0.1, 0.8), (0.9, 0.9)
        )
        reverse = SupportLine(
            (0.9, 0.9), (0.1, 0.8)
        )

        self.assertAlmostEqual(
            forward.y_at(0.5), 0.85
        )
        self.assertAlmostEqual(
            reverse.y_at(0.5), 0.85
        )

    def test_no_extrapolation_outside_selected_segment(self):
        self.assertIsNone(
            FLOOR.y_at(0.05)
        )
        self.assertIsNone(
            FLOOR.y_at(0.95)
        )

    def test_invalid_points_and_surface_are_rejected(self):
        for first, second, kind in (
            (
                (0.4, 0.8),
                (0.41, 0.9),
                "FLOOR",
            ),
            (
                (-0.1, 0.9),
                (0.9, 0.9),
                "FLOOR",
            ),
            (
                (0.1, 0.9),
                (0.9, math.nan),
                "FLOOR",
            ),
            (
                (0.1, 0.9),
                (0.9, 0.9),
                "UNKNOWN",
            ),
        ):
            with self.subTest(
                first=first,
                second=second,
                kind=kind,
            ):
                with self.assertRaises(ValueError):
                    SupportLine(
                        first, second, kind
                    )


class TestFeetEvaluator(unittest.TestCase):
    def test_pass_requires_two_left_points_and_one_second(self):
        engine = FeetEvaluator()

        self.assertEqual(
            observe(engine, 0).status,
            "CHECKING",
        )
        self.assertEqual(
            observe(engine, 0.5).status,
            "CHECKING",
        )

        result = observe(engine, 1)

        self.assertEqual(
            result.status, "PASS"
        )
        self.assertEqual(
            (
                result.left_observed,
                result.right_observed,
            ),
            (2, 0),
        )

    def test_left_foot_lift(self):
        result = settle(
            FeetEvaluator(),
            feet(left_y=0.7),
        )

        self.assertEqual(
            result.status, "FAIL"
        )
        self.assertEqual(
            result.left_status, "FAIL"
        )
        self.assertEqual(
            result.right_status, "UNKNOWN"
        )

    def test_one_missing_toe_prevents_pass(self):
        points = feet()
        del points[31]

        result = settle(
            FeetEvaluator(), points
        )

        self.assertEqual(
            result.status, "UNKNOWN"
        )
        self.assertEqual(
            result.left_observed, 1
        )

    def test_missing_points_do_not_reuse_old_coordinates(self):
        engine = FeetEvaluator()
        settle(engine)

        points = feet()
        del points[31]

        result = observe(
            engine, 1.1, points
        )

        self.assertEqual(
            result.status, "CHECKING"
        )
        self.assertNotIn(
            31,
            [item[0] for item in result.points_xy],
        )
        self.assertEqual(
            observe(engine, 1.6, points).status,
            "UNKNOWN",
        )

    def test_recovery_restarts_pass_timer(self):
        engine = FeetEvaluator()
        settle(engine)

        observe(engine, 1.1, {})

        self.assertEqual(
            observe(engine, 1.2).status,
            "CHECKING",
        )

        observe(engine, 1.7)

        self.assertEqual(
            observe(engine, 2.2).status,
            "PASS",
        )

    def test_points_outside_reference_segment_are_unknown(self):
        points = feet()

        points[29] = Landmark2D(
            0.95, 0.89, 0.9, 0.9
        )

        result = settle(
            FeetEvaluator(), points
        )

        self.assertEqual(
            result.status, "UNKNOWN"
        )
        self.assertEqual(
            result.reason,
            "OUTSIDE_SUPPORT_REFERENCE",
        )

    def test_points_far_below_reference_are_not_auto_passed(self):
        result = settle(
            FeetEvaluator(),
            feet(left_y=0.97),
        )

        self.assertEqual(
            result.status, "UNKNOWN"
        )
        self.assertEqual(
            result.reason,
            "SUPPORT_LINE_MISMATCH",
        )

    def test_footrest_uses_its_own_support_reference(self):
        engine = FeetEvaluator()
        lifted = feet(left_y=0.73)

        self.assertEqual(
            settle(engine, lifted).status,
            "FAIL",
        )

        footrest = SupportLine(
            (0.1, 0.74),
            (0.9, 0.74),
            "FOOTREST",
        )

        self.assertEqual(
            observe(
                engine, 1.1, lifted, footrest
            ).status,
            "CHECKING",
        )

        observe(
            engine, 1.6, lifted, footrest
        )

        self.assertEqual(
            observe(
                engine, 2.1, lifted, footrest
            ).status,
            "PASS",
        )

    def test_missing_reference_or_setup_blocks_pass(self):
        self.assertEqual(
            observe(
                FeetEvaluator(),
                0,
                line=None,
            ).reason,
            "SUPPORT_LINE_MISSING",
        )

        self.assertEqual(
            observe(
                FeetEvaluator(),
                0,
                confirmed=False,
            ).reason,
            "INSTALLATION_UNCONFIRMED",
        )

    def test_low_confidence_blocks_pass(self):
        points = feet()

        points[31] = Landmark2D(
            0.7, 0.89, 0.59, 0.9
        )

        self.assertEqual(
            settle(
                FeetEvaluator(), points
            ).status,
            "UNKNOWN",
        )

    def test_tolerance_boundaries_are_inclusive(self):
        for y in (0.85, 0.95):
            with self.subTest(y=y):
                self.assertEqual(
                    settle(
                        FeetEvaluator(), feet(y)
                    ).status,
                    "PASS",
                )

    def test_reference_change_restarts_stability(self):
        engine = FeetEvaluator()
        settle(engine)

        changed = SupportLine(
            (0.1, 0.9),
            (0.9, 0.9),
            "FOOTREST",
        )

        self.assertEqual(
            observe(
                engine, 1.1, line=changed
            ).status,
            "CHECKING",
        )

    def test_signal_gap_restarts_stability(self):
        engine = FeetEvaluator()
        settle(engine)

        self.assertEqual(
            observe(engine, 3).status,
            "CHECKING",
        )

    def test_fail_to_pass_restarts_stability(self):
        engine = FeetEvaluator(
            FeetSettings(ema_alpha=1)
        )

        settle(
            engine, feet(left_y=0.7)
        )

        self.assertEqual(
            observe(engine, 1.1).status,
            "CHECKING",
        )

        observe(engine, 1.6)

        self.assertEqual(
            observe(engine, 2.1).status,
            "PASS",
        )

    def test_invalid_settings_and_timestamp_are_rejected(self):
        for kwargs in (
            {"tolerance_ratio": 0},
            {"tolerance_ratio": math.nan},
            {"visibility_min": True},
        ):
            with self.assertRaises(ValueError):
                FeetSettings(**kwargs)

        engine = FeetEvaluator()
        observe(engine, 0)

        with self.assertRaises(ValueError):
            observe(engine, 0)

    def test_right_foot_noise_is_ignored(self):
        baseline = FeetEvaluator()
        noisy = FeetEvaluator()

        for now, y in (
            (0, 0.9),
            (0.5, 0.2),
            (1, math.nan),
        ):
            points = {
                **feet(),
                30: Landmark2D(
                    0.99, y, 0.1, 0.1
                ),
                32: Landmark2D(
                    0.99, y, 0.1, 0.1
                ),
            }

            self.assertEqual(
                observe(baseline, now),
                observe(noisy, now, points),
            )

    def test_scope_does_not_claim_right_foot_pass(self):
        result = settle(FeetEvaluator())

        self.assertEqual(
            result.status, "PASS"
        )
        self.assertEqual(
            result.evaluation_scope,
            "LEFT_FOOT_ONLY",
        )
        self.assertEqual(
            result.right_status, "UNKNOWN"
        )
        self.assertEqual(
            result.right_observed, 0
        )
        self.assertEqual(
            {p[0] for p in result.points_xy},
            {29, 31},
        )

    def test_missing_left_heel_blocks_pass(self):
        points = feet()
        del points[29]

        self.assertEqual(
            settle(
                FeetEvaluator(), points
            ).status,
            "UNKNOWN",
        )

    def test_right_points_cannot_replace_missing_left_points(self):
        points = {
            30: Landmark2D(
                0.3, 0.89, 0.9, 0.9
            ),
            32: Landmark2D(
                0.4, 0.89, 0.9, 0.9
            ),
        }

        self.assertEqual(
            settle(
                FeetEvaluator(), points
            ).status,
            "UNKNOWN",
        )

    def test_known_lift_with_partial_left_observation(self):
        points = feet(left_y=0.7)
        del points[31]

        result = settle(
            FeetEvaluator(), points
        )

        self.assertEqual(
            result.status, "FAIL"
        )
        self.assertEqual(
            result.reason,
            "LEFT_FOOT_LIFTED_PARTIAL",
        )

    def test_right_landmarks_are_never_read(self):
        class LeftOnlyMapping(dict):
            def get(self, key, default=None):
                if key not in (29, 31):
                    raise AssertionError(
                        "Right landmark was accessed"
                    )

                return super().get(key, default)

        self.assertEqual(
            settle(
                FeetEvaluator(),
                LeftOnlyMapping(feet()),
            ).status,
            "PASS",
        )


if __name__ == "__main__":
    unittest.main()