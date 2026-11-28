# tests/test_posture.py
import math
import unittest

from landmark_filter import TimeAdjustedEMA
from posture_evaluator import (
    HeightEvaluator,
    HeightSettings,
    Landmark2D,
)


SHOULDER = Landmark2D(0.4, 0.3, 0.9, 0.9)
HIP = Landmark2D(0.4, 0.8, 0.9, 0.9)


def observe(engine, now, cuff_y=0.475, **changes):
    arguments = dict(
        shoulder=SHOULDER,
        hip=HIP,
        cuff_xy=(0.7, cuff_y),
        timestamp_sec=now,
        marker_status="DETECTED",
        installation_confirmed=True,
    )
    arguments.update(changes)
    return engine.update(**arguments)


def settle(engine, cuff_y=0.475):
    result = None
    for now in (0.0, 0.5, 1.0):
        result = observe(engine, now, cuff_y)
    return result


class TestEMA(unittest.TestCase):
    def test_first_sample_and_reset(self):
        smoother = TimeAdjustedEMA()
        self.assertEqual(
            smoother.update((0, 0), 0),
            (0, 0),
        )
        smoother.update((1, 1), 0.1)
        smoother.reset()
        self.assertEqual(
            smoother.update((0.2, 0.3), 1),
            (0.2, 0.3),
        )

    def test_time_correction_at_15_and_30_fps(self):
        values = []

        for fps in (15, 30):
            smoother = TimeAdjustedEMA()
            smoother.update((0, 0), 0)

            for index in range(1, fps + 1):
                result = smoother.update(
                    (1, 1),
                    index / fps,
                )

            values.append(result[0])

        self.assertAlmostEqual(
            values[0],
            values[1],
            places=12,
        )
        self.assertAlmostEqual(
            values[0],
            1 - 0.6 ** 15,
            places=12,
        )

    def test_invalid_timestamp_and_coordinate(self):
        smoother = TimeAdjustedEMA()
        smoother.update((0, 0), 0)

        with self.assertRaises(ValueError):
            smoother.update((1, 1), 0)

        with self.assertRaises(ValueError):
            smoother.update((math.nan, 1), 1)


class TestHeightEvaluator(unittest.TestCase):
    def test_pass_requires_one_second(self):
        engine = HeightEvaluator()

        self.assertEqual(
            observe(engine, 0).status,
            "CHECKING",
        )
        self.assertEqual(
            observe(engine, 0.5).status,
            "CHECKING",
        )
        self.assertEqual(
            observe(engine, 1).status,
            "PASS",
        )

    def test_heart_below_marker_means_raise_chair(self):
        result = settle(
            HeightEvaluator(),
            cuff_y=0.35,
        )
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(result.reason, "RAISE_CHAIR")
        self.assertGreater(result.ratio, 0)

    def test_heart_above_marker_means_lower_chair(self):
        result = settle(
            HeightEvaluator(),
            cuff_y=0.60,
        )
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(result.reason, "LOWER_CHAIR")
        self.assertLess(result.ratio, 0)

    def test_both_tolerance_boundaries_are_inclusive(self):
        for cuff_y in (0.425, 0.525):
            with self.subTest(cuff_y=cuff_y):
                self.assertEqual(
                    settle(
                        HeightEvaluator(),
                        cuff_y,
                    ).status,
                    "PASS",
                )

    def test_missing_joint_does_not_reuse_old_pass(self):
        engine = HeightEvaluator()
        settle(engine)

        result = observe(
            engine,
            1.1,
            shoulder=None,
        )
        self.assertEqual(result.status, "CHECKING")
        self.assertIsNone(result.heart_xy)

        self.assertEqual(
            observe(
                engine,
                1.6,
                shoulder=None,
            ).status,
            "UNKNOWN",
        )

    def test_low_confidence_is_unavailable(self):
        engine = HeightEvaluator()
        hidden = Landmark2D(
            0.4,
            0.3,
            0.59,
            0.9,
        )

        observe(engine, 0, shoulder=hidden)

        self.assertEqual(
            observe(
                engine,
                0.5,
                shoulder=hidden,
            ).status,
            "UNKNOWN",
        )

    def test_unknown_marker_is_immediately_unknown(self):
        result = observe(
            HeightEvaluator(),
            0,
            marker_status="UNKNOWN",
            cuff_xy=None,
        )
        self.assertEqual(result.status, "UNKNOWN")
        self.assertIsNone(result.cuff_xy)

    def test_installation_and_parameters_are_required(self):
        result = observe(
            HeightEvaluator(),
            0,
            installation_confirmed=False,
        )
        self.assertEqual(
            result.reason,
            "INSTALLATION_UNCONFIRMED",
        )

        for settings in (
            HeightSettings(heart_alpha=None),
            HeightSettings(tolerance_ratio=None),
        ):
            self.assertEqual(
                observe(
                    HeightEvaluator(settings),
                    0,
                ).reason,
                "SETTINGS_UNCONFIGURED",
            )

    def test_degenerate_torso_is_unknown(self):
        result = observe(
            HeightEvaluator(),
            0,
            hip=Landmark2D(
                0.4,
                0.31,
                0.9,
                0.9,
            ),
        )
        self.assertEqual(
            result.reason,
            "TORSO_GEOMETRY_UNCERTAIN",
        )
        self.assertEqual(result.status, "UNKNOWN")

    def test_direction_change_restarts_stabilization(self):
        engine = HeightEvaluator(
            HeightSettings(ema_alpha=1)
        )
        settle(engine, 0.35)

        self.assertEqual(
            observe(
                engine,
                1.1,
                0.60,
            ).status,
            "CHECKING",
        )

        observe(engine, 1.6, 0.60)
        result = observe(engine, 2.1, 0.60)

        self.assertEqual(result.status, "FAIL")
        self.assertEqual(result.reason, "LOWER_CHAIR")

    def test_gap_resets_stability_and_filters(self):
        engine = HeightEvaluator()
        settle(engine)

        result = observe(engine, 3)

        self.assertEqual(result.status, "CHECKING")

    def test_fresh_valid_data_is_required_after_missing(self):
        engine = HeightEvaluator(
            HeightSettings(ema_alpha=1)
        )
        settle(engine)
        observe(engine, 1.1, hip=None)

        self.assertEqual(
            observe(engine, 1.2).status,
            "CHECKING",
        )

        observe(engine, 1.7)

        self.assertEqual(
            observe(engine, 2.2).status,
            "PASS",
        )

    def test_invalid_values_are_rejected_or_unavailable(self):
        for settings in (
            {"heart_alpha": 1.1},
            {"tolerance_ratio": -1},
            {"visibility_min": True},
        ):
            with self.assertRaises(ValueError):
                HeightSettings(**settings)

        result = observe(
            HeightEvaluator(),
            0,
            cuff_xy=(math.nan, 0.5),
            marker_status="UNKNOWN",
        )
        self.assertEqual(result.status, "UNKNOWN")

        engine = HeightEvaluator()
        observe(engine, 0)

        with self.assertRaises(ValueError):
            observe(engine, 0)


if __name__ == "__main__":
    unittest.main()