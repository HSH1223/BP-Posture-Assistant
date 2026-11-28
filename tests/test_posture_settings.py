from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from calibration import save_cuff_point
from camera_health import CameraHealthSettings
from database import SessionLogger
from feet_evaluator import FeetSettings
from motion_evaluator import MotionSettings
from posture_settings import (
    MONITOR_MODE, SETTINGS_KEY, SettingsError, defaults, load_settings, save_settings,
)
from session_controller import SessionSettings


@dataclass(frozen=True)
class HeightParameters:
    heart_alpha: float = .35
    tolerance_ratio: float = .10


@dataclass(frozen=True)
class TrunkParameters:
    limit_deg: float = 10.


def factories():
    return {"height": HeightParameters, "trunk": TrunkParameters, "feet": FeetSettings,
            "motion": MotionSettings, "session": SessionSettings, "camera_health": CameraHealthSettings}


class TestPostureSettings(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "settings" / "posture_settings.json"
        self.factories = factories()

    def load(self, **kwargs):
        return load_settings(self.path, factories=self.factories, **kwargs)

    def save(self, parameters=None, **kwargs):
        return save_settings(self.path, defaults(self.factories) if parameters is None else parameters,
                             factories=self.factories, **kwargs)

    def write(self, value):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(value), encoding="utf-8")

    def test_absent_file_uses_existing_defaults_without_writing(self):
        bundle = self.load()
        self.assertEqual(bundle.parameters["trunk"]["limit_deg"], 10.)
        self.assertEqual(bundle.parameters["height"]["heart_alpha"], .35)
        self.assertEqual(bundle.revision, 0)
        self.assertEqual(bundle.origin, "DEFAULT")
        self.assertFalse(self.path.exists())

    def test_metadata_records_guidance_only_readiness_policy(self):
        from session_controller import READINESS_POLICY
        metadata = self.load().metadata
        self.assertEqual(metadata["readiness_policy"], READINESS_POLICY)
        self.assertIs(metadata["manual_confirmation_required"], False)

    def test_settings_save_preserves_calibration_and_unrelated_values(self):
        root = {"cuff_reference": {"point": [.5, .4]}, "feet_reference": {"version": 1}, "other": [1, 2]}
        self.write(root)
        self.save()
        current = json.loads(self.path.read_text(encoding="utf-8"))
        for name, value in root.items():
            self.assertEqual(current[name], value)

    def test_changed_value_roundtrips_and_has_revision_and_hash(self):
        parameters = defaults(self.factories)
        parameters["trunk"]["limit_deg"] = 5.
        self.save(parameters)
        bundle = self.load()
        self.assertEqual(bundle.construct()["trunk"].limit_deg, 5.)
        self.assertEqual(bundle.revision, 1)
        self.assertEqual(len(bundle.metadata["parameter_hash"]), 64)
        self.assertEqual(bundle.origin, "SAVED")

    def test_invalid_numbers_and_types_do_not_change_saved_file(self):
        self.save()
        before = self.path.read_bytes()
        for group, name, value in (
            ("trunk", "limit_deg", True), ("trunk", "limit_deg", float("nan")),
            ("motion", "window_size", 3.), ("feet", "ema_alpha", 0),
            ("height", "heart_alpha", 2), ("session", "ready_sec", 0),
        ):
            parameters = self.load().parameters
            parameters[group][name] = value
            with self.assertRaises(SettingsError):
                self.save(parameters)
            self.assertEqual(self.path.read_bytes(), before)

    def test_motion_cross_field_validation_is_reused(self):
        parameters = defaults(self.factories)
        parameters["motion"]["window_size"] = 1
        parameters["motion"]["exceed_votes"] = 2
        with self.assertRaises(SettingsError):
            self.save(parameters)

    def test_unknown_groups_and_keys_are_rejected(self):
        for parameters in ({"new_group": {}}, {"trunk": {"limit_degrees": 5}}):
            with self.assertRaises(SettingsError):
                self.save(parameters)

    def test_malformed_json_is_not_replaced_by_defaults(self):
        self.path.parent.mkdir()
        for content in ('{', '[]', '{"limit":NaN}', '{"a":1,"a":2}'):
            self.path.write_text(content, encoding="utf-8")
            with self.assertRaises(SettingsError):
                self.load()
            self.assertEqual(self.path.read_text(encoding="utf-8"), content)

    def test_unsupported_schema_mode_and_revision_are_rejected(self):
        baseline = {"schema_version": 1, "revision": 1, "monitor_mode": MONITOR_MODE, "parameters": {}}
        for field, value in (("schema_version", 2), ("schema_version", True),
                             ("monitor_mode", "HSV"), ("revision", 0), ("revision", True)):
            self.write({SETTINGS_KEY: dict(baseline, **{field: value})})
            with self.assertRaises(SettingsError):
                self.load()

    def test_saved_invalid_value_blocks_startup(self):
        self.save()
        root = json.loads(self.path.read_text(encoding="utf-8"))
        root[SETTINGS_KEY]["parameters"]["trunk"]["limit_deg"] = -1
        self.write(root)
        with self.assertRaises(SettingsError):
            self.load()

    def test_partial_parameter_record_uses_defined_defaults(self):
        self.write({SETTINGS_KEY: {"schema_version": 1, "revision": 1, "monitor_mode": MONITOR_MODE,
                                 "parameters": {"trunk": {"limit_deg": 5.}}}})
        bundle = self.load()
        self.assertEqual(bundle.parameters["trunk"]["limit_deg"], 5.)
        self.assertEqual(bundle.parameters["session"]["ready_sec"], 2.)

    def test_cli_override_changes_only_the_requested_value_without_saving(self):
        self.save()
        before = self.path.read_bytes()
        bundle = self.load(overrides={"trunk": {"limit_deg": 7.}})
        self.assertEqual(bundle.construct()["trunk"].limit_deg, 7.)
        self.assertEqual(bundle.parameters["session"]["ready_sec"], 2.)
        self.assertEqual(bundle.origin, "CLI_OVERRIDE")
        self.assertEqual(self.path.read_bytes(), before)

    def test_unknown_cli_option_cannot_be_silently_ignored(self):
        with self.assertRaises(SettingsError):
            self.load(overrides={"trunk": {"unknown": 1}})

    def test_runtime_parameters_are_copied_and_unchanged_by_future_saves(self):
        self.save()
        running = self.load()
        edited = running.parameters
        edited["trunk"]["limit_deg"] = 5.
        self.save(edited)
        self.assertEqual(running.construct()["trunk"].limit_deg, 10.)
        self.assertEqual(self.load().construct()["trunk"].limit_deg, 5.)
        edited["trunk"]["limit_deg"] = 3.
        self.assertEqual(self.load().construct()["trunk"].limit_deg, 5.)

    def test_atomic_replace_failure_preserves_original_and_cleans_temporary_file(self):
        self.save()
        before = self.path.read_bytes()
        with patch("posture_settings.os.replace", side_effect=PermissionError("test locked file")):
            with self.assertRaises(PermissionError):
                self.save()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])

    def test_revision_conflict_does_not_overwrite_newer_values(self):
        first = self.save()
        parameters = first.parameters
        parameters["trunk"]["limit_deg"] = 5.
        self.save(parameters, expected_revision=1)
        with self.assertRaises(SettingsError):
            self.save(first.parameters, expected_revision=1)
        self.assertEqual(self.load().parameters["trunk"]["limit_deg"], 5.)

    def test_save_uses_latest_calibration_when_only_reference_was_changed(self):
        self.save()
        root = json.loads(self.path.read_text(encoding="utf-8"))
        root["cuff_reference"] = {"point": [.5, .7]}
        self.write(root)
        self.save(expected_revision=1)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["cuff_reference"]["point"], [.5, .7])

    def test_calibration_writer_preserves_evaluation_settings(self):
        self.save()
        before = json.loads(self.path.read_text(encoding="utf-8"))[SETTINGS_KEY]
        save_cuff_point(self.path, (.5, .4), {"camera_index": 1, "camera_backend": 1400,
                                             "capture_size": [1280, 720], "analysis_size": [640, 360]})
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))[SETTINGS_KEY], before)

    def test_invalid_settings_do_not_create_parent_directory(self):
        with self.assertRaises(SettingsError):
            self.save({"trunk": {"limit_deg": 0}})
        self.assertFalse(self.path.parent.exists())

    def test_new_database_session_records_new_config_without_changing_previous_row(self):
        logger = SessionLogger(Path(self.directory.name) / "data", "SIMULATION", {"trunk": 10}, 0)
        value = SimpleNamespace(status="PASS", reason="TEST")
        try:
            logger.update(1, "MEASURING", {"TRUNK": value}, camera_available=True, installation_confirmed=True)
            logger.update(2, "COMPLETED", {"TRUNK": value}, camera_available=True, installation_confirmed=True)
            logger.new_session(3, config_snapshot={"trunk": 5})
        finally:
            logger.close(4)
        with closing(sqlite3.connect(logger.path)) as connection:
            rows = connection.execute("SELECT config_snapshot,settings_version FROM sessions ORDER BY rowid").fetchall()
        self.assertEqual([json.loads(row[0])["trunk"] for row in rows], [10, 5])
        self.assertNotEqual(rows[0][1], rows[1][1])


if __name__ == "__main__":
    unittest.main()
