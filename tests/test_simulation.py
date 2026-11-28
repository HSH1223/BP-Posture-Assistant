import unittest
from unittest.mock import patch

from feet_evaluator import FeetEvaluator
from motion_evaluator import MotionEvaluator
from simulation import (
    SCENARIOS, SIMULATION_FLOOR, SimulationSource, cuff_point, make_sample,
)


class TestSimulation(unittest.TestCase):
    def test_scenarios_supply_coordinates_without_judgment_states(self):
        for scenario in SCENARIOS:
            sample = make_sample(scenario, 1)
            self.assertFalse(hasattr(sample, "status"))
            if sample.landmarks is not None:
                self.assertEqual(len(sample.landmarks), 33)
                for index in (11, 23, 25, 27, 29, 31):
                    point = sample.landmarks[index]
                    self.assertTrue(0 <= point.x <= 1 and 0 <= point.y <= 1)

    def test_raise_lower_inputs_are_on_opposite_sides_of_cuff(self):
        alpha = .35
        reference_y = cuff_point(alpha)[1]
        for scenario, expected_sign in (("HEART_LOW", 1), ("HEART_HIGH", -1)):
            points = make_sample(scenario, 0).landmarks
            proxy_y = points[11].y + alpha * (points[23].y - points[11].y)
            self.assertGreater((proxy_y - reference_y) * expected_sign, 0)

    def test_trunk_tilt_keeps_height_proxy_but_changes_trunk_direction(self):
        normal = make_sample("NORMAL", 0).landmarks
        tilted = make_sample("TRUNK_TILT", 0).landmarks
        self.assertEqual(normal[11].y, tilted[11].y)
        self.assertEqual(normal[23].y, tilted[23].y)
        self.assertNotEqual(tilted[11].x, tilted[23].x)

    def test_lifted_foot_keeps_upper_body_at_normal_height(self):
        normal = make_sample("NORMAL", 0).landmarks
        lifted = make_sample("FOOT_LIFTED", 0).landmarks
        self.assertEqual(normal[11], lifted[11])
        self.assertEqual(normal[23], lifted[23])
        self.assertLess(lifted[29].y, SIMULATION_FLOOR.y_at(lifted[29].x))

    def test_normal_feet_pass_existing_evaluator(self):
        evaluator = FeetEvaluator()
        for index in range(31):
            sample = make_sample("NORMAL", index / 15)
            value = evaluator.update(
                {i: sample.landmarks[i] for i in evaluator.FOOT_IDS},
                SIMULATION_FLOOR, index / 15, installation_confirmed=True,
            )
        self.assertEqual(value.status, "PASS")

    def test_lifted_foot_fails_existing_evaluator(self):
        evaluator = FeetEvaluator()
        for index in range(31):
            sample = make_sample("FOOT_LIFTED", index / 15)
            value = evaluator.update(
                {i: sample.landmarks[i] for i in evaluator.FOOT_IDS},
                SIMULATION_FLOOR, index / 15, installation_confirmed=True,
            )
        self.assertEqual(value.status, "FAIL")

    def test_still_motion_passes_existing_evaluator(self):
        evaluator = MotionEvaluator()
        for index in range(61):
            sample = make_sample("NORMAL", index / 15)
            value = evaluator.update(
                {i: sample.landmarks[i] for i in evaluator.JOINT_IDS},
                640, 360, index / 15, measuring=True, installation_confirmed=True,
            )
        self.assertEqual(value.status, "PASS")

    def test_movement_fails_existing_evaluator(self):
        evaluator = MotionEvaluator()
        values = []
        for index in range(91):
            sample = make_sample("MOVING", index / 15)
            value = evaluator.update(
                {i: sample.landmarks[i] for i in evaluator.JOINT_IDS},
                640, 360, index / 15, measuring=True, installation_confirmed=True,
            )
            values.append(value.status)
        self.assertIn("FAIL", values)

    def test_missing_pose_and_low_confidence_remain_distinct(self):
        self.assertIsNone(make_sample("POSE_MISSING", 0).landmarks)
        points = make_sample("LOW_CONFIDENCE", 0).landmarks
        self.assertIsNotNone(points)
        self.assertFalse(points[11].usable(.6, .5))

    def test_reference_loss_and_installation_change_are_explicit(self):
        self.assertFalse(make_sample("CUFF_MISSING", 0).cuff_available)
        self.assertFalse(make_sample("FLOOR_MISSING", 0).floor_available)
        self.assertFalse(make_sample("INSTALLATION_CHANGED", 0).installation_valid)
        self.assertFalse(make_sample("CAMERA_LOSS", 0).frame_available)

    def test_source_never_opens_a_real_camera(self):
        import cv2
        source = SimulationSource(640, 360, .35, clock=lambda: 1.)
        with patch.object(cv2, "VideoCapture", side_effect=AssertionError("Real camera opened")):
            self.assertTrue(source.open(1, 1400))
            success, image = source.read()
            self.assertTrue(success)
            self.assertEqual(image.shape, (360, 640, 3))
            source.release()
            self.assertEqual(source.read(), (False, None))

    def test_disconnection_and_recovery_keep_synthetic_references(self):
        source = SimulationSource(640, 360, .35, clock=lambda: 2.)
        reference = source.cuff_point
        source.open()
        source.select("CAMERA_LOSS", 1)
        self.assertEqual(source.read(), (False, None))
        source.select("NORMAL", 2)
        self.assertTrue(source.read()[0])
        self.assertEqual(source.cuff_point, reference)
        self.assertEqual(source.support_line, SIMULATION_FLOOR)
        source.release()

    def test_scenario_change_is_applied_to_the_next_whole_sample(self):
        source = SimulationSource(640, 360, .35, clock=lambda: 1.)
        source.open()
        source.read()
        previous = source.sample
        source.select("FOOT_LIFTED", 1)
        self.assertIs(source.sample, previous)
        source.read()
        self.assertLess(source.sample.landmarks[29].y, previous.landmarks[29].y)
        source.release()

    def test_invalid_scenario_and_time_are_rejected(self):
        with self.assertRaises(ValueError):
            make_sample("OTHER", 0)
        for now in (True, -.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                make_sample("NORMAL", now)

    def test_custom_controls_change_inputs_without_accumulating(self):
        source = SimulationSource(640, 360, .35, clock=lambda: 2.)
        source.open()
        source.adjust("torso_dy", -.10, 1)
        source.adjust("shoulder_dx", .10, 1)
        source.adjust("foot_lift", .12, 1)
        source.read()
        first = source.sample.landmarks
        self.assertAlmostEqual(first[11].y, .15)
        self.assertAlmostEqual(first[11].x, .80)
        self.assertAlmostEqual(first[29].y, .78)
        source.read()
        self.assertEqual(first[29].y, source.sample.landmarks[29].y)
        source.release()

    def test_preset_scenario_clears_previous_slider_inputs(self):
        source = SimulationSource(640, 360, .35, clock=lambda: 2.)
        source.adjust("foot_lift", .12, 1)
        source.select("NORMAL", 2)
        self.assertTrue(all(value == 0 for value in source.controls.values()))

    def test_invalid_adjustment_does_not_change_the_source(self):
        source = SimulationSource(640, 360, .35, clock=lambda: 2.)
        for name, value, when in (("foot_lift", -.1, 1), ("torso_dy", .5, 1),
                                   ("other", .1, 1), ("foot_lift", .1, True)):
            with self.assertRaises(ValueError):
                source.adjust(name, value, when)
        self.assertEqual(source.scenario, "NORMAL")
        self.assertTrue(all(value == 0 for value in source.controls.values()))


if __name__ == "__main__":
    unittest.main()
