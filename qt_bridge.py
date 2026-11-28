"""작업 스레드의 명령 큐와 최신 화면 한 장을 전달합니다. Qt에 의존하지 않습니다."""

from collections import deque
from contextlib import closing
import math
from pathlib import Path
import sqlite3
from threading import Event, Lock
import time


def read_summary(path, session_id):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=.25)) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            """SELECT session_id,source_mode,session_status,end_reason,
            monitoring_duration_sec,warning_count,monitoring_gap_sec
            FROM sessions WHERE session_id=?""", (session_id,),
        ).fetchone()
        return dict(row) if row is not None else None


class UiBridge:
    def __init__(self, *, setup_only=False, confirm_installation=False, clock=None):
        self.setup_only = setup_only
        self._confirm_pending = confirm_installation and not setup_only
        self._clock = clock or time.perf_counter
        self._lock = Lock()
        self._stop = Event()
        self._commands = deque(maxlen=32)
        self._sequence = self._ack = self._generation = 0
        self._latest = None
        self._notice = ""
        self._resample = False
        self._summary_id = None
        self._summary = None

    @property
    def generation(self):
        with self._lock:
            return self._generation

    def stop(self):
        self._stop.set()

    def reset_commands(self):
        with self._lock:
            self._commands.clear()
            self._generation += 1
            self._ack = self._sequence

    def notice(self, message):
        with self._lock:
            self._notice = str(message)

    def _post(self, kind, payload, generation):
        with self._lock:
            self._sequence += 1
            sequence = self._sequence
            self._commands.append((sequence, generation, kind, payload))
            return sequence

    def key(self, key, generation):
        if not isinstance(key, str) or len(key) != 1:
            raise ValueError("Expected one action key.")
        return self._post("KEY", key.lower(), generation)

    def click(self, x, y, selection_token, generation):
        return self._post("CLICK", (x, y, selection_token), generation)

    def adjust(self, name, value, generation):
        if (name not in ("torso_dy", "shoulder_dx", "foot_lift")
                or isinstance(value, bool) or not math.isfinite(value)):
            raise ValueError("Invalid simulation adjustment.")
        return self._post("ADJUST", (name, float(value)), generation)

    def consume_resample(self):
        result, self._resample = self._resample, False
        return result

    def sample_stale(self, timestamp_sec):
        return self._clock() - timestamp_sec > .5

    def poll(self, *, delay_ms, selection_token,
             click_callback, can_confirm, simulation, timestamp_sec):
        if self._stop.wait(max(1, delay_ms) / 1000):
            return ord("q")
        if self._confirm_pending and can_confirm:
            self._confirm_pending = False
            return ord("i")
        with self._lock:
            if not self._commands:
                return 255
            sequence, generation, kind, payload = self._commands.popleft()
            self._ack = sequence
            current_generation = self._generation
        if generation != current_generation:
            return 255
        if kind == "CLICK":
            x, y, token = payload
            if selection_token is not None and token == selection_token:
                click_callback(x, y)
            return 255
        if kind == "KEY":
            if payload not in "1234567" and (not self.setup_only or payload in "cfbroq"):
                return ord(payload)
        if kind == "ADJUST" and simulation is not None and not self.setup_only:
            try:
                simulation.adjust(*payload, timestamp_sec)
            except ValueError as error:
                self.notice(error)
            else:
                self._resample = True
        return 255

    def publish(self, frame, metadata):
        metadata = dict(metadata)
        if metadata["state"] == "COMPLETED" and metadata.get("session_id") != self._summary_id:
            self._summary_id = metadata.get("session_id")
            self._summary = None
            if metadata.get("database_path") and not metadata["logging_error"]:
                try:
                    self._summary = read_summary(metadata["database_path"], self._summary_id)
                except sqlite3.Error as error:
                    metadata["summary_error"] = str(error)
        metadata["summary"] = self._summary if metadata["state"] == "COMPLETED" else None
        copied_frame = frame.copy()
        with self._lock:
            metadata.update(generation=self._generation, command_ack=self._ack, notice=self._notice)
            self._latest = (copied_frame, metadata)

    def take(self):
        with self._lock:
            result, self._latest = self._latest, None
            return result
