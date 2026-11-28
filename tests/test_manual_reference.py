import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from calibration import (
    SupportLine,
    load_support_line,
    save_support_line,
)
from feet_evaluator import FeetEvaluator
from posture_evaluator import Landmark2D


CONTEXT = {
    "camera_index": 1,
    "camera_backend": 1400,
    "capture_size": [1280, 720],
    "analysis_size": [640, 360],
}

LINE = SupportLine(
    (0.1, 0.9), (0.9, 0.9)
)


class TestManualReference(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

        self.path = (
            Path(self.directory.name)
            / "settings"
            / "posture_settings.json"
        )

    def write(self, data):
        self.path.parent.mkdir(
            parents=True, exist_ok=True
        )
        self.path.write_text(
            json.dumps(data), encoding="utf-8"
        )

    def test_missing_reference_is_not_created(self):
        self.assertIsNone(
            load_support_line(self.path, CONTEXT)
        )
        self.assertFalse(self.path.exists())

    def test_floor_and_footrest_round_trip(self):
        for kind in ("FLOOR", "FOOTREST"):
            line = SupportLine(
                (0.1, 0.8), (0.9, 0.9), kind
            )

            save_support_line(
                self.path, line, CONTEXT
            )

            self.assertEqual(
                load_support_line(self.path, CONTEXT),
                line,
            )

    def test_other_settings_are_preserved(self):
        self.write({
            "trunk": {"limit_deg": 10},
            "mode": "CAMERA",
        })

        save_support_line(
            self.path, LINE, CONTEXT
        )

        data = json.loads(
            self.path.read_text(encoding="utf-8")
        )

        self.assertEqual(
            data["trunk"], {"limit_deg": 10}
        )
        self.assertEqual(
            data["mode"], "CAMERA"
        )

    def test_reset_removes_only_reference(self):
        self.write({
            "trunk": {"limit_deg": 10}
        })

        save_support_line(
            self.path, LINE, CONTEXT
        )
        save_support_line(
            self.path, None, CONTEXT
        )

        self.assertIsNone(
            load_support_line(self.path, CONTEXT)
        )

        self.assertEqual(
            json.loads(
                self.path.read_text(encoding="utf-8")
            ),
            {"trunk": {"limit_deg": 10}},
        )

    def test_camera_or_resolution_change_requires_new_reference(self):
        save_support_line(
            self.path, LINE, CONTEXT
        )

        for change in (
            {"camera_index": 0},
            {"camera_backend": 700},
            {"capture_size": [1920, 1080]},
            {"analysis_size": [1280, 720]},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    load_support_line(
                        self.path,
                        {**CONTEXT, **change},
                    )

    def test_corrupt_json_is_not_overwritten(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            "broken json", encoding="utf-8"
        )

        with self.assertRaises(ValueError):
            load_support_line(
                self.path, CONTEXT
            )

        with self.assertRaises(ValueError):
            save_support_line(
                self.path, LINE, CONTEXT
            )

        self.assertEqual(
            self.path.read_text(encoding="utf-8"),
            "broken json",
        )

    def test_invalid_saved_reference_is_rejected(self):
        for change in (
            {"version": 2},
            {"version": True},
            {"kind": "UNKNOWN"},
            {
                "points": [
                    [0.4, 0.9],
                    [0.41, 0.9],
                ]
            },
            {
                "points": [
                    [-0.1, 0.9],
                    [0.9, 0.9],
                ]
            },
            {"points": [[0.1, 0.9]]},
        ):
            save_support_line(
                self.path, LINE, CONTEXT
            )

            data = json.loads(
                self.path.read_text(encoding="utf-8")
            )

            data["feet_reference"].update(change)
            self.write(data)

            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    load_support_line(
                        self.path, CONTEXT
                    )

    def test_invalid_context_is_rejected(self):
        for change in (
            {"camera_index": True},
            {"capture_size": [0, 720]},
            {"analysis_size": [640, 480]},
        ):
            with self.assertRaises(ValueError):
                save_support_line(
                    self.path,
                    LINE,
                    {**CONTEXT, **change},
                )

    def test_loaded_reference_does_not_replace_installation_confirmation(self):
        save_support_line(
            self.path, LINE, CONTEXT
        )

        line = load_support_line(
            self.path, CONTEXT
        )

        points = {
            index: Landmark2D(
                x, 0.89, 0.9, 0.9
            )
            for index, x in (
                (29, 0.3),
                (31, 0.4),
                (30, 0.6),
                (32, 0.7),
            )
        }

        evaluator = FeetEvaluator()

        result = evaluator.update(
            points,
            line,
            0,
            installation_confirmed=False,
        )

        self.assertEqual(
            result.status, "UNKNOWN"
        )
        self.assertEqual(
            result.reason,
            "INSTALLATION_UNCONFIRMED",
        )

        for now in (0.1, 0.6, 1.1):
            result = evaluator.update(
                points,
                line,
                now,
                installation_confirmed=True,
            )

        self.assertEqual(
            result.status, "PASS"
        )


if __name__ == "__main__":
    unittest.main()