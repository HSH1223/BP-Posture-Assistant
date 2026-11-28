"""개인정보·영상 없이 세션과 판정 상태 구간을 SQLite에 기록합니다."""

from datetime import datetime, timedelta, timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import uuid


DB_NAMES = {"CAMERA": "posture.db", "SIMULATION": "simulation.db"}
STATUSES = {"PASS", "FAIL", "UNKNOWN", "CHECKING"}
PHASES = {"INITIALIZING", "POSTURE_CHECK", "READY", "MEASURING", "COMPLETED"}
ITEMS = {"HEIGHT", "TRUNK", "LEFT_FOOT", "MOTION"}
SCHEMA_VERSION = 1
APPLICATION_ID = 1112559666

SCHEMA = (
    """CREATE TABLE sessions (
        session_id TEXT PRIMARY KEY, source_mode TEXT NOT NULL,
        started_at TEXT NOT NULL, measuring_started_at TEXT, ended_at TEXT,
        session_status TEXT NOT NULL, end_reason TEXT,
        monitoring_duration_sec REAL NOT NULL DEFAULT 0,
        warning_count INTEGER NOT NULL DEFAULT 0,
        monitoring_gap_sec REAL NOT NULL DEFAULT 0,
        config_snapshot TEXT NOT NULL, settings_version TEXT NOT NULL,
        calibration_snapshot TEXT NOT NULL, calibration_version TEXT NOT NULL,
        last_seen_at TEXT NOT NULL, last_seen_offset_sec REAL NOT NULL DEFAULT 0,
        measuring_started_offset_sec REAL
    )""",
    """CREATE TABLE posture_events (
        event_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions,
        phase TEXT NOT NULL, event_type TEXT NOT NULL, item TEXT NOT NULL,
        judgment_status TEXT NOT NULL, reason TEXT NOT NULL,
        started_at TEXT NOT NULL, ended_at TEXT,
        start_offset_sec REAL NOT NULL, end_offset_sec REAL,
        duration_ms INTEGER, resolution TEXT
    )""",
    """CREATE TABLE manual_events (
        event_id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions,
        occurred_at TEXT NOT NULL, offset_sec REAL NOT NULL,
        item TEXT NOT NULL, confirmed INTEGER NOT NULL CHECK(confirmed IN (0,1)),
        source TEXT NOT NULL
    )""",
    "CREATE INDEX posture_session ON posture_events(session_id, phase, item)",
    "CREATE INDEX manual_session ON manual_events(session_id)",
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _version(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _time(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("Invalid monotonic timestamp.")
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid monotonic timestamp.")
    return float(value)


class SessionLogger:
    """생성한 스레드에서만 사용합니다. 시간 인자는 perf_counter 계열입니다."""

    def __init__(self, data_dir, source_mode, config_snapshot, timestamp_sec,
                 *, utc_now=None):
        if source_mode not in DB_NAMES:
            raise ValueError("source_mode must be CAMERA or SIMULATION.")
        self.source_mode = source_mode
        self.path = Path(data_dir) / DB_NAMES[source_mode]
        self._origin = _time(timestamp_sec)
        self._utc_origin = utc_now or datetime.now(timezone.utc)
        if self._utc_origin.tzinfo is None:
            raise ValueError("utc_now must include a timezone.")
        self._config = _json(config_snapshot)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, timeout=0.25)
        try:
            self._db.execute("PRAGMA foreign_keys=ON")
            self._initialize()
            self._closed = True
            self._last = self._origin
            self._open = {}
            self.new_session(timestamp_sec)
        except BaseException:
            self._db.close()
            raise

    def _initialize(self):
        tables = {row[0] for row in self._db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )}
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        app_id = self._db.execute("PRAGMA application_id").fetchone()[0]
        if tables:
            if (version != SCHEMA_VERSION or app_id != APPLICATION_ID
                    or not {"sessions", "posture_events", "manual_events"} <= tables):
                raise sqlite3.DatabaseError("Existing database schema is unsupported; no tables were replaced.")
            for table, columns in {
                "sessions": {"session_id", "source_mode", "calibration_version", "last_seen_offset_sec"},
                "posture_events": {"judgment_status", "start_offset_sec", "resolution"},
                "manual_events": {"occurred_at", "source", "confirmed"},
            }.items():
                existing = {row[1] for row in self._db.execute(f"PRAGMA table_info({table})")}
                if not columns <= existing:
                    raise sqlite3.DatabaseError("Existing database columns are unsupported.")
            if self._db.execute(
                "SELECT 1 FROM sessions WHERE source_mode<>? LIMIT 1", (self.source_mode,),
            ).fetchone():
                raise sqlite3.DatabaseError("Database source mode does not match the requested mode.")
            return
        if version or app_id:
            raise sqlite3.DatabaseError("Existing database identifier is unsupported.")
        with self._db:
            self._db.execute("BEGIN")
            for statement in SCHEMA:
                self._db.execute(statement)
            self._db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self._db.execute(f"PRAGMA application_id={APPLICATION_ID}")

    def _stamp(self, now):
        return (self._utc_origin + timedelta(seconds=now - self._origin)).isoformat(timespec="milliseconds")

    def _check_time(self, timestamp_sec):
        now = _time(timestamp_sec)
        if now < self._last:
            raise ValueError("Logger time must not move backwards.")
        return now

    def new_session(self, timestamp_sec, *, config_snapshot=None):
        now = self._check_time(timestamp_sec)
        if not self._closed:
            raise ValueError("Finish the current session before starting another.")
        config = self._config if config_snapshot is None else _json(config_snapshot)
        session_id = uuid.uuid4().hex
        calibration = _json({})
        with self._db:
            self._db.execute(
                """INSERT INTO sessions
                (session_id, source_mode, started_at, session_status, config_snapshot,
                 settings_version, calibration_snapshot, calibration_version, last_seen_at)
                VALUES (?,?,?,'INITIALIZING',?,?,?,?,?)""",
                (session_id, self.source_mode, self._stamp(now), config,
                 _version(config), calibration, _version(calibration), self._stamp(now)),
            )
        self.session_id = session_id
        self._config = config
        self._session_start = self._last = self._heartbeat = now
        self._phase = "INITIALIZING"
        self._calibration = calibration
        self._measuring_start = None
        self._open = {}
        self._closed = False
        return session_id

    def _end_interval(self, entry, now, resolution):
        event_id, status, began, phase = entry
        self._db.execute(
            """UPDATE posture_events SET ended_at=?, end_offset_sec=?,
            duration_ms=?, resolution=? WHERE event_id=?""",
            (self._stamp(now), now - self._session_start,
             round((now - began) * 1000), resolution, event_id),
        )

    def update(self, timestamp_sec, phase, results, *, camera_available,
               installation_confirmed, camera_reason="SIGNAL_LOST",
               manual_events=(), calibration_snapshot=None):
        now = self._check_time(timestamp_sec)
        if self._closed:
            return
        if phase not in PHASES or not set(results) <= ITEMS:
            raise ValueError("Invalid phase or evaluation item.")
        if any(value.status not in STATUSES for value in results.values()):
            raise ValueError("Invalid judgment status.")
        calibration = self._calibration if calibration_snapshot is None else _json(calibration_snapshot)
        effective_phase = self._phase if phase == "COMPLETED" else phase
        if phase == "COMPLETED" and self._phase != "MEASURING":
            raise ValueError("Only a measuring session can complete.")
        if self._measuring_start is not None and calibration != self._calibration:
            raise ValueError("Calibration must stay fixed during a measurement.")
        channels = {}
        for item, result in results.items():
            if item == "MOTION" and effective_phase != "MEASURING":
                continue
            available = camera_available and installation_confirmed
            channels[item] = (
                result.status if available else "UNKNOWN",
                result.reason if available else (
                    camera_reason if not camera_available else "INSTALLATION_UNCONFIRMED"
                ),
            )
        channels["CAMERA_SIGNAL"] = (
            "PASS" if camera_available else "UNKNOWN",
            "AVAILABLE" if camera_available else camera_reason,
        )
        opened = dict(self._open)
        measuring_start = self._measuring_start
        with self._db:
            for item, entry in tuple(opened.items()):
                if (item not in channels or entry[1] != channels[item][0]
                        or entry[3] != effective_phase):
                    self._end_interval(entry, now, "PHASE_CHANGED" if entry[3] != effective_phase else "STATUS_CHANGED")
                    del opened[item]
            for item, (status, reason) in channels.items():
                if item in opened:
                    continue
                cursor = self._db.execute(
                    """INSERT INTO posture_events
                    (session_id,phase,event_type,item,judgment_status,reason,started_at,start_offset_sec)
                    VALUES (?,?,?,?,?,?,?,?)""",
                    (self.session_id, effective_phase,
                     "CAMERA_SIGNAL" if item == "CAMERA_SIGNAL" else "POSTURE_STATUS",
                     item, status, reason, self._stamp(now), now - self._session_start),
                )
                opened[item] = (cursor.lastrowid, status, now, effective_phase)
            for event in manual_events:
                when = _time(event.timestamp_sec)
                if not self._session_start <= when <= now or type(event.confirmed) is not bool:
                    raise ValueError("Invalid manual event.")
                self._db.execute(
                    """INSERT INTO manual_events
                    (session_id,occurred_at,offset_sec,item,confirmed,source) VALUES (?,?,?,?,?,?)""",
                    (self.session_id, self._stamp(when), when - self._session_start,
                     event.item, int(event.confirmed), event.source),
                )
            if phase == "MEASURING" and measuring_start is None:
                measuring_start = now
                self._db.execute(
                    "UPDATE sessions SET measuring_started_at=?, measuring_started_offset_sec=? WHERE session_id=?",
                    (self._stamp(now), now - self._session_start, self.session_id),
                )
            changed = opened != self._open or phase != self._phase or calibration != self._calibration
            if changed or manual_events or now - self._heartbeat >= 1:
                self._db.execute(
                    """UPDATE sessions SET session_status=?,last_seen_at=?,last_seen_offset_sec=?,
                    calibration_snapshot=?,calibration_version=? WHERE session_id=?""",
                    (phase, self._stamp(now), now - self._session_start,
                     calibration, _version(calibration), self.session_id),
                )
            if phase == "COMPLETED":
                self._finish(now, opened, measuring_start, "COMPLETED", "USER_CONFIRMED_END")
        if changed or manual_events or now - self._heartbeat >= 1:
            self._heartbeat = now
        self._open = {} if phase == "COMPLETED" else opened
        self._closed = phase == "COMPLETED"
        self._phase, self._last = phase, now
        self._calibration, self._measuring_start = calibration, measuring_start

    def _finish(self, now, opened, measuring_start, status, reason):
        for entry in opened.values():
            self._end_interval(entry, now, reason)
        warnings, = self._db.execute(
            """SELECT COUNT(*) FROM posture_events WHERE session_id=? AND phase='MEASURING'
            AND event_type='POSTURE_STATUS' AND judgment_status='FAIL'""", (self.session_id,),
        ).fetchone()
        gap, = self._db.execute(
            """SELECT COALESCE(SUM(end_offset_sec-start_offset_sec),0) FROM posture_events
            WHERE session_id=? AND phase='MEASURING' AND item='CAMERA_SIGNAL'
            AND judgment_status='UNKNOWN'""", (self.session_id,),
        ).fetchone()
        self._db.execute(
            """UPDATE sessions SET session_status=?,end_reason=?,ended_at=?,
            monitoring_duration_sec=?,warning_count=?,monitoring_gap_sec=?,
            last_seen_at=?,last_seen_offset_sec=? WHERE session_id=?""",
            (status, reason, self._stamp(now),
             0 if measuring_start is None else now - measuring_start, warnings, gap,
             self._stamp(now), now - self._session_start, self.session_id),
        )

    def close(self, timestamp_sec, reason="PROGRAM_EXIT"):
        try:
            if not self._closed:
                now = self._check_time(timestamp_sec)
                with self._db:
                    self._finish(now, self._open, self._measuring_start, "INTERRUPTED", reason)
                self._closed, self._open = True, {}
        finally:
            self._db.close()


def main():
    parser = argparse.ArgumentParser(description="Read-only session summary; does not create a database.")
    parser.add_argument("--mode", choices=tuple(DB_NAMES), default="CAMERA")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    path = args.data_dir / DB_NAMES[args.mode]
    if not path.is_file():
        print(f"Database not found: {path}")
        return 1
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        for row in connection.execute("SELECT * FROM sessions ORDER BY rowid DESC LIMIT 5"):
            data = dict(row)
            data.pop("config_snapshot")
            data.pop("calibration_snapshot")
            print(json.dumps(data, ensure_ascii=False, indent=2))
        for table in ("sessions", "posture_events", "manual_events"):
            count, = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            print(f"{table}: {count}")
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
