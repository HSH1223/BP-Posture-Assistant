"""자동 3개 평가로 준비 상태를 관리합니다. 안내는 확인·판정하지 않습니다."""

from dataclasses import dataclass
import math


# 과거 DB 및 호출 코드와의 호환용 식별자입니다. 새 세션에서는 체크하지 않습니다.
MANUAL_ITEMS = (
    ("RIGHT_FOOT", "오른발이 바닥 또는 발받침에 놓여 있습니다."),
    ("BACK_SUPPORT", "등을 등받이에 기대고 있습니다."),
    ("LEGS_UNCROSSED", "다리를 꼬지 않았습니다."),
    ("ARM_SUPPORT", "팔과 팔꿈치를 기기에 맞게 지지했습니다."),
    ("ARM_POSITION", "기기 안내에 맞게 팔 삽입·커프 착용을 확인했습니다."),
    ("NO_TALKING", "측정 중 말하지 않겠습니다."),
    ("REST_CONFIRMED", "측정 전 충분히 안정했는지 직접 확인했습니다."),
)
READINESS_POLICY = "AUTO_THREE_PASS_GUIDANCE_ONLY_V2"
POSTURE_GUIDANCE = (
    "등을 등받이에 기대고, 팔과 발을 안정적으로 지지해주세요.",
    "다리를 꼬지 마세요.",
    "기기 안내에 맞게 팔을 넣고 커프를 올바르게 착용해주세요.",
)
GENERAL_GUIDANCE = "측정 전 충분히 안정하고, 측정 중에는 움직이거나 말하지 마세요."


def _positive(value):
    return not isinstance(value, bool) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class SessionSettings:
    ready_sec: float = 2.0
    max_update_gap_sec: float = 0.5

    def __post_init__(self):
        if not _positive(self.ready_sec) or not _positive(self.max_update_gap_sec):
            raise ValueError("Invalid readiness settings.")


@dataclass(frozen=True)
class ManualEvent:
    timestamp_sec: float
    item: str
    confirmed: bool
    source: str


@dataclass(frozen=True)
class SessionSnapshot:
    state: str
    auto_status: str
    manual_count: int
    manual_total: int
    held_sec: float
    remaining_sec: float
    next_manual_item: str | None
    measurement_elapsed_sec: float = 0.0


class SessionController:
    def __init__(self, settings: SessionSettings | None = None):
        self.settings = settings or SessionSettings()
        self.state = "INITIALIZING"
        self._clock = None
        self._last_update = None
        self._ready_since = None
        self._auto_status = "UNKNOWN"
        self._started_at = None
        self._ended_at = None

    @property
    def manual_confirmations(self):
        # 안내 표시는 사용자 확인을 뜻하지 않습니다.
        return {}

    def _time(self, timestamp_sec):
        if isinstance(timestamp_sec, bool):
            raise ValueError("Invalid timestamp.")
        now = float(timestamp_sec)
        if not math.isfinite(now) or now < 0:
            raise ValueError("Invalid timestamp.")
        if self._clock is not None and now < self._clock:
            raise ValueError("Time must not move backwards.")
        self._clock = now
        return now

    def reset(self, timestamp_sec, source="INSTALLATION_RESET"):
        now = self._time(timestamp_sec)
        if self.state == "MEASURING":
            return False
        self._ready_since = None
        self._last_update = None
        self.state = "INITIALIZING"
        self._auto_status = "UNKNOWN"
        self._started_at = self._ended_at = None
        return True

    def toggle_manual(self, item, timestamp_sec):
        """이전 호출은 허용하되 확인값·이벤트·READY에는 영향을 주지 않습니다."""
        if item not in dict(MANUAL_ITEMS):
            raise ValueError("Unknown manual item.")
        self._time(timestamp_sec)
        return False

    def drain_events(self):
        return ()

    def update(self, auto_status, timestamp_sec, *, installation_confirmed):
        if auto_status not in ("PASS", "FAIL", "UNKNOWN", "CHECKING"):
            raise ValueError("Invalid automatic status.")
        now = self._time(timestamp_sec)
        if self._last_update is not None and now <= self._last_update:
            raise ValueError("Update timestamps must strictly increase.")
        if (
            self._last_update is not None
            and now - self._last_update > self.settings.max_update_gap_sec + 1e-9
        ):
            self._ready_since = None
        self._last_update = now
        if self.state == "COMPLETED":
            return self._snapshot(now)
        self._auto_status = auto_status
        if self.state == "MEASURING":
            return self._snapshot(now)

        if not installation_confirmed:
            self._ready_since = None
            self.state = "INITIALIZING"
        else:
            eligible = auto_status == "PASS"
            if not eligible:
                self._ready_since = None
                self.state = "POSTURE_CHECK"
            else:
                if self._ready_since is None:
                    self._ready_since = now
                self.state = (
                    "READY" if now - self._ready_since >= self.settings.ready_sec - 1e-9
                    else "POSTURE_CHECK"
                )

        return self._snapshot(now)

    @property
    def start_confirmed_at(self):
        return self._started_at

    @property
    def end_confirmed_at(self):
        return self._ended_at

    def start_measurement(self, timestamp_sec):
        now = self._time(timestamp_sec)
        if self.state != "READY":
            return False
        if (
            self._last_update is None
            or now - self._last_update > self.settings.max_update_gap_sec + 1e-9
            or self._auto_status != "PASS"
        ):
            self._ready_since = None
            self.state = "POSTURE_CHECK"
            return False
        self._started_at = now
        self._ended_at = None
        self._ready_since = None
        self.state = "MEASURING"
        return True

    def complete_measurement(self, timestamp_sec):
        now = self._time(timestamp_sec)
        if self.state != "MEASURING":
            return False
        self._ended_at = now
        self.state = "COMPLETED"
        return True

    def new_session(self, timestamp_sec):
        now = self._time(timestamp_sec)
        if self.state != "COMPLETED":
            return False
        return self.reset(now, "NEW_SESSION")

    def snapshot(self, timestamp_sec):
        return self._snapshot(self._time(timestamp_sec))

    def _snapshot(self, now):
        held = 0.0 if self._ready_since is None else now - self._ready_since
        elapsed = (
            0.0 if self._started_at is None
            else (now if self._ended_at is None else self._ended_at) - self._started_at
        )
        return SessionSnapshot(
            state=self.state,
            auto_status=self._auto_status,
            manual_count=0,
            manual_total=0,
            held_sec=held,
            remaining_sec=max(0.0, self.settings.ready_sec - held),
            next_manual_item=None,
            measurement_elapsed_sec=elapsed,
        )

