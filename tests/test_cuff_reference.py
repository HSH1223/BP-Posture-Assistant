import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import app
from calibration import (
    SupportLine,
    load_support_line,
    save_support_line,
    load_cuff_point,
    save_cuff_point,
)
from feet_evaluator import FeetResult


CONTEXT = {
    "camera_index": 1,
    "camera_backend": 1400,
    "capture_size": [1280, 720],
    "analysis_size": [640, 360],
}


class TestCuffReference(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

        self.path = (
            Path(self.directory.name)
            / "posture_settings.json"
        )

    def test_missing_reference_is_not_created(self):
        self.assertIsNone(
            load_cuff_point(self.path, CONTEXT)
        )
        self.assertFalse(self.path.exists())

    def test_normalized_point_round_trip_and_source(self):
        save_cuff_point(
            self.path, (0.5, 0.4), CONTEXT
        )

        self.assertEqual(
            load_cuff_point(self.path, CONTEXT),
            (0.5, 0.4),
        )

        data = json.loads(
            self.path.read_text(encoding="utf-8")
        )

        self.assertEqual(
            data["cuff_reference"]["source"],
            "MANUAL_CLICK",
        )

    def test_cuff_and_floor_preserve_each_other(self):
        line = SupportLine(
            (0.1, 0.9), (0.9, 0.9)
        )

        self.path.write_text(
            json.dumps({
                "trunk": {"limit_deg": 10}
            })
        )

        save_support_line(
            self.path, line, CONTEXT
        )
        save_cuff_point(
            self.path, (0.5, 0.4), CONTEXT
        )

        self.assertEqual(
            load_support_line(self.path, CONTEXT),
            line,
        )

        save_support_line(
            self.path, line, CONTEXT
        )

        self.assertEqual(
            load_cuff_point(self.path, CONTEXT),
            (0.5, 0.4),
        )

        data = json.loads(
            self.path.read_text(encoding="utf-8")
        )

        self.assertEqual(
            data["trunk"],
            {"limit_deg": 10},
        )

    def test_delete_cuff_keeps_floor(self):
        line = SupportLine(
            (0.1, 0.9), (0.9, 0.9)
        )

        save_support_line(
            self.path, line, CONTEXT
        )
        save_cuff_point(
            self.path, (0.5, 0.4), CONTEXT
        )
        save_cuff_point(
            self.path, None, CONTEXT
        )

        self.assertIsNone(
            load_cuff_point(self.path, CONTEXT)
        )
        self.assertEqual(
            load_support_line(self.path, CONTEXT),
            line,
        )

    def test_camera_or_image_change_rejects_saved_reference(self):
        save_cuff_point(
            self.path, (0.5, 0.4), CONTEXT
        )

        for change in (
            {"camera_index": 0},
            {"camera_backend": 700},
            {"capture_size": [1920, 1080]},
            {"analysis_size": [1280, 720]},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    load_cuff_point(
                        self.path,
                        {**CONTEXT, **change},
                    )

    def test_invalid_point_never_overwrites_good_reference(self):
        save_cuff_point(
            self.path, (0.5, 0.4), CONTEXT
        )
        original = self.path.read_bytes()

        for point in (
            (),
            (0.5,),
            (0.5, 0.4, 0.3),
            "ab",
            (True, 0.5),
            (math.nan, 0.5),
            (0.5, math.inf),
            (-0.1, 0.5),
            (0.5, 1.1),
        ):
            with self.subTest(point=point):
                with self.assertRaises(ValueError):
                    save_cuff_point(
                        self.path, point, CONTEXT
                    )

                self.assertEqual(
                    self.path.read_bytes(),
                    original,
                )

    def test_invalid_saved_reference_is_rejected(self):
        for change in (
            {"version": True},
            {"version": 2},
            {"source": "HSV"},
            {"point": None},
            {"point": [0.5]},
            {"point": [0.5, math.nan]},
        ):
            save_cuff_point(
                self.path, (0.5, 0.4), CONTEXT
            )

            data = json.loads(
                self.path.read_text(encoding="utf-8")
            )
            data["cuff_reference"].update(change)

            self.path.write_text(
                json.dumps(data),
                encoding="utf-8",
            )

            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    load_cuff_point(
                        self.path, CONTEXT
                    )

    def test_corrupt_json_is_not_overwritten(self):
        self.path.write_text(
            "broken json", encoding="utf-8"
        )

        with self.assertRaises(ValueError):
            load_cuff_point(
                self.path, CONTEXT
            )

        with self.assertRaises(ValueError):
            save_cuff_point(
                self.path, (0.5, 0.4), CONTEXT
            )

        self.assertEqual(
            self.path.read_text(encoding="utf-8"),
            "broken json",
        )

    def test_missing_cuff_blocks_automatic_pass(self):
        good = SimpleNamespace(
            status="PASS",
            message="정상",
            reason="OK",
        )
        foot = FeetResult(
            "PASS",
            "LEFT_FOOT_IN_RANGE",
            "왼발 정상",
        )

        self.assertEqual(
            app.automatic_status(
                good,
                good,
                foot,
                installation_confirmed=True,
                cuff_reference_available=False,
            ),
            "UNKNOWN",
        )

        self.assertIn(
            "커프 중심점",
            app.select_guidance(
                good,
                good,
                True,
                foot,
                cuff_reference_available=False,
            ),
        )

    def test_cuff_selection_instruction_is_one_click(self):
        good = SimpleNamespace(
            status="PASS",
            message="정상",
            reason="OK",
        )
        foot = FeetResult(
            "PASS",
            "LEFT_FOOT_IN_RANGE",
            "왼발 정상",
        )

        text = app.select_guidance(
            good,
            good,
            False,
            foot,
            selecting_reference=True,
            selection_mode="CUFF",
        )

        self.assertIn(
            "한 번 클릭", text
        )


if __name__ == "__main__":
    unittest.main()