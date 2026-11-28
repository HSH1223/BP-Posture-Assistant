from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from database import SessionLogger
from session_controller import ManualEvent


@contextmanager
def db_connection(path):
    """트랜잭션 정리 후 연결도 닫아 Windows 파일 잠금을 해제합니다."""
    connection = sqlite3.connect(path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def checks(status="PASS"):
    return {item: SimpleNamespace(status=status, reason="TEST")
            for item in ("HEIGHT", "TRUNK", "LEFT_FOOT", "MOTION")}


class TestDatabase(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.now = 100.0
        self.loggers = []
        self.addCleanup(self.close_loggers)
        self.log = self.create()

    def close_loggers(self):
        for logger in self.loggers:
            try:
                logger.close(self.now)
            except sqlite3.ProgrammingError:
                pass

    def create(self, mode="CAMERA", config=None):
        logger = SessionLogger(
            self.folder,
            mode,
            config or {"trunk_limit_deg": 10},
            self.now,
            utc_now=datetime(2026, 11, 25, tzinfo=timezone.utc),
        )
        self.loggers.append(logger)
        return logger

    def update(self, offset, phase="MEASURING", values=None, **kwargs):
        self.now = 100 + offset
        self.log.update(
            self.now,
            phase,
            checks() if values is None else values,
            **{
                "camera_available": True,
                "installation_confirmed": True,
                **kwargs,
            },
        )

    def rows(self, table, logger=None):
        with db_connection((logger or self.log).path) as connection:
            connection.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in connection.execute(
                    f"SELECT * FROM {table} ORDER BY rowid"
                )
            ]

    def events(self, item, status=None):
        return [
            row for row in self.rows("posture_events")
            if row["item"] == item
            and (status is None or row["judgment_status"] == status)
        ]

    def test_modes_use_separate_files_and_record_sources(self):
        simulation = self.create("SIMULATION")
        self.assertEqual(self.log.path.name, "posture.db")
        self.assertEqual(simulation.path.name, "simulation.db")
        self.assertEqual(self.rows("sessions")[0]["source_mode"], "CAMERA")
        self.assertEqual(
            self.rows("sessions", simulation)[0]["source_mode"],
            "SIMULATION",
        )

    def test_invalid_mode_does_not_create_a_directory(self):
        with self.assertRaises(ValueError):
            SessionLogger(self.folder / "unused", "OTHER", {}, 100)
        self.assertFalse((self.folder / "unused").exists())

    def test_continuous_failure_is_one_interval(self):
        values = checks()
        values["HEIGHT"].status = "FAIL"
        for n in range(101):
            self.update(n / 10, values=values)
        self.update(10.1, "COMPLETED", values)
        failure, = self.events("HEIGHT", "FAIL")
        self.assertEqual(failure["duration_ms"], 10100)
        self.assertEqual(failure["resolution"], "USER_CONFIRMED_END")
        self.assertEqual(self.rows("sessions")[0]["warning_count"], 1)

    def test_unknown_is_not_counted_as_a_failure(self):
        self.update(0, values=checks("UNKNOWN"))
        self.update(1, "COMPLETED", checks("UNKNOWN"))
        self.assertEqual(self.rows("sessions")[0]["warning_count"], 0)
        self.assertEqual(
            self.events("HEIGHT")[0]["judgment_status"], "UNKNOWN"
        )

    def test_changed_status_closes_previous_interval(self):
        self.update(0, values=checks("FAIL"))
        self.update(1)
        rows = self.events("TRUNK")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["duration_ms"], 1000)
        self.assertEqual(rows[0]["resolution"], "STATUS_CHANGED")
        self.assertIsNone(rows[1]["ended_at"])

    def test_phase_boundary_is_recorded(self):
        self.update(0, "POSTURE_CHECK")
        self.update(1, "READY")
        self.update(2)
        rows = self.events("HEIGHT")
        self.assertEqual(
            [row["phase"] for row in rows],
            ["POSTURE_CHECK", "READY", "MEASURING"],
        )
        self.assertEqual(rows[0]["resolution"], "PHASE_CHANGED")

    def test_motion_is_not_logged_before_measurement(self):
        self.update(0, "POSTURE_CHECK")
        self.assertEqual(self.events("MOTION"), [])
        self.update(1)
        self.assertEqual(len(self.events("MOTION")), 1)

    def test_manual_confirmation_is_separate_from_automatic_status(self):
        event = ManualEvent(100, "RIGHT_FOOT", True, "USER")
        self.update(
            0, "POSTURE_CHECK", checks("UNKNOWN"),
            manual_events=(event,),
        )
        row, = self.rows("manual_events")
        self.assertEqual(row["item"], "RIGHT_FOOT")
        self.assertEqual(row["confirmed"], 1)
        self.assertEqual(
            self.events("LEFT_FOOT")[0]["judgment_status"], "UNKNOWN"
        )

    def test_manual_revocation_source_is_preserved(self):
        self.update(
            0, "POSTURE_CHECK",
            manual_events=(
                ManualEvent(100, "ARM_SUPPORT", False, "AUTO_UNKNOWN"),
            ),
        )
        self.assertEqual(
            self.rows("manual_events")[0]["source"], "AUTO_UNKNOWN"
        )

    def test_confirmation_times_use_utc_and_monotonic_duration(self):
        self.update(2)
        self.update(5, "COMPLETED")
        row, = self.rows("sessions")
        self.assertEqual(
            row["measuring_started_at"],
            "2026-11-25T00:00:02.000+00:00",
        )
        self.assertEqual(
            row["ended_at"], "2026-11-25T00:00:05.000+00:00"
        )
        self.assertEqual(row["monitoring_duration_sec"], 3)
        self.assertEqual(row["end_reason"], "USER_CONFIRMED_END")

    def test_program_exit_is_interrupted_not_completed(self):
        self.update(0)
        self.log.close(102)
        row, = self.rows("sessions")
        self.assertEqual(row["session_status"], "INTERRUPTED")
        self.assertEqual(row["end_reason"], "PROGRAM_EXIT")
        self.assertEqual(row["monitoring_duration_sec"], 2)

    def test_error_does_not_automatically_end_a_session(self):
        self.update(0)
        self.update(2, values=checks("FAIL"))
        row, = self.rows("sessions")
        self.assertEqual(row["session_status"], "MEASURING")
        self.assertIsNone(row["ended_at"])

    def test_end_without_measurement_is_rejected(self):
        with self.assertRaises(ValueError):
            self.update(0, "COMPLETED")
        self.assertEqual(self.rows("posture_events"), [])

    def test_new_session_has_new_id_and_no_copied_manual_events(self):
        self.update(0)
        self.update(1, "COMPLETED")
        old_id = self.log.session_id
        self.log.new_session(102)
        self.now = 102
        self.assertNotEqual(old_id, self.log.session_id)
        self.assertEqual(len(self.rows("sessions")), 2)
        self.assertEqual(self.rows("manual_events"), [])

    def test_completed_record_is_frozen(self):
        self.update(0)
        self.update(1, "COMPLETED")
        before = self.rows("sessions")
        self.update(10, "COMPLETED", checks("FAIL"))
        self.assertEqual(before, self.rows("sessions"))

    def test_calibration_snapshot_and_content_version(self):
        first = {
            "cuff_point": [.5, .4],
            "support": [[.1, .9], [.9, .9]],
        }
        self.update(
            0, "POSTURE_CHECK", calibration_snapshot=first
        )
        row = self.rows("sessions")[0]
        self.assertEqual(
            json.loads(row["calibration_snapshot"]), first
        )
        self.assertEqual(len(row["calibration_version"]), 64)
        self.update(
            1, "POSTURE_CHECK",
            calibration_snapshot={"cuff_point": [.5, .3]},
        )
        self.assertNotEqual(
            row["calibration_version"],
            self.rows("sessions")[0]["calibration_version"],
        )

    def test_settings_hash_is_stable_for_key_order(self):
        first = self.create("SIMULATION", {"a": 1, "b": 2})
        first.close(100)
        second = self.create("SIMULATION", {"b": 2, "a": 1})
        rows = self.rows("sessions", second)
        self.assertEqual(
            rows[0]["settings_version"], rows[1]["settings_version"]
        )

    def test_calibration_cannot_change_during_measurement(self):
        self.update(0, calibration_snapshot={"cuff": .4})
        with self.assertRaises(ValueError):
            self.update(1, calibration_snapshot={"cuff": .5})
        self.assertEqual(
            json.loads(self.rows("sessions")[0]["calibration_snapshot"]),
            {"cuff": .4},
        )

    def test_camera_gap_overrides_pass_and_has_duration(self):
        self.update(0)
        self.update(1, camera_available=False)
        self.update(3, installation_confirmed=False)
        self.update(4, "COMPLETED", installation_confirmed=False)
        self.assertEqual(
            self.rows("sessions")[0]["monitoring_gap_sec"], 2
        )
        rows = self.events("HEIGHT")
        self.assertEqual(
            [row["judgment_status"] for row in rows],
            ["PASS", "UNKNOWN"],
        )
        self.assertEqual(
            self.events("CAMERA_SIGNAL", "UNKNOWN")[0]["reason"],
            "SIGNAL_LOST",
        )

    def test_geometry_reason_is_distinct_from_signal_loss(self):
        self.update(
            0,
            camera_available=False,
            camera_reason="CAPTURE_SIZE_CHANGED",
        )
        self.assertEqual(
            self.events("CAMERA_SIGNAL")[0]["reason"],
            "CAPTURE_SIZE_CHANGED",
        )

    def test_failed_transaction_does_not_change_in_memory_intervals(self):
        self.update(0)
        invalid = ManualEvent(200, "RIGHT_FOOT", True, "USER")
        with self.assertRaises(ValueError):
            self.update(
                1, values=checks("FAIL"), manual_events=(invalid,)
            )
        self.assertEqual(len(self.events("HEIGHT")), 1)
        self.assertIsNone(self.events("HEIGHT")[0]["ended_at"])
        self.update(2, values=checks("FAIL"))
        self.assertEqual(len(self.events("HEIGHT", "FAIL")), 1)

    def test_existing_unrecognized_database_is_preserved(self):
        folder = self.folder / "old"
        folder.mkdir()
        with db_connection(folder / "posture.db") as connection:
            connection.execute("CREATE TABLE legacy (value TEXT)")
            connection.execute("INSERT INTO legacy VALUES ('preserve')")
        with self.assertRaises(sqlite3.DatabaseError):
            SessionLogger(folder, "CAMERA", {}, 100)
        with db_connection(folder / "posture.db") as connection:
            self.assertEqual(
                connection.execute("SELECT value FROM legacy").fetchone()[0],
                "preserve",
            )
            self.assertEqual(
                connection.execute("PRAGMA user_version").fetchone()[0],
                0,
            )

    def test_invalid_time_and_status_are_rejected(self):
        for now in (True, float("nan"), 99):
            with self.assertRaises(ValueError):
                self.log.update(
                    now, "READY", checks(),
                    camera_available=True,
                    installation_confirmed=True,
                )
        with self.assertRaises(ValueError):
            self.update(0, values=checks("INVALID"))

    def test_swapped_mode_database_is_rejected(self):
        self.log.close(100)
        shutil.copyfile(self.log.path, self.folder / "simulation.db")
        with self.assertRaises(sqlite3.DatabaseError):
            self.create("SIMULATION")
        with db_connection(self.folder / "simulation.db") as connection:
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0],
                1,
            )

    def test_sqlite_error_rolls_back_interval_changes(self):
        self.update(0)
        with db_connection(self.log.path) as connection:
            connection.execute(
                """CREATE TRIGGER reject_event
                BEFORE INSERT ON posture_events
                BEGIN
                    SELECT RAISE(ABORT, 'test write failure');
                END"""
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.update(1, values=checks("FAIL"))
        self.assertEqual(len(self.events("HEIGHT")), 1)
        self.assertIsNone(self.events("HEIGHT")[0]["ended_at"])
        with db_connection(self.log.path) as connection:
            connection.execute("DROP TRIGGER reject_event")
        self.update(2, values=checks("FAIL"))
        self.assertEqual(
            self.events("HEIGHT")[0]["duration_ms"], 2000
        )


if __name__ == "__main__":
    unittest.main()