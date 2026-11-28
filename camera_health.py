"""검은 화면·완전히 반복되는 프레임을 영상 사용 불가 의심으로 처리합니다."""

from dataclasses import dataclass
import hashlib
import math

import numpy as np


@dataclass(frozen=True)
class CameraHealthSettings:
    black_level: int = 16
    black_fraction: float = 0.98
    black_sec: float = 0.5
    frozen_sec: float = 2.0
    recovery_sec: float = 0.5

    def __post_init__(self):
        if type(self.black_level) is not int or not 0 <= self.black_level <= 255:
            raise ValueError("Invalid black_level.")
        for name in ("black_fraction", "black_sec", "frozen_sec", "recovery_sec"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {name}.")
        if self.black_fraction > 1:
            raise ValueError("Invalid black_fraction.")


@dataclass(frozen=True)
class CameraHealthResult:
    available: bool
    reason: str


class CameraHealth:
    def __init__(self, settings: CameraHealthSettings | None = None):
        self.settings = settings or CameraHealthSettings()
        self.reset()

    def reset(self):
        self._last_time = None
        self._fingerprint = None
        self._same_since = None
        self._black_since = None
        self._unavailable = False
        self._recovery_since = None
        self._recovery_changes = 0

    def _bad(self, reason):
        self._unavailable = True
        self._recovery_since = None
        self._recovery_changes = 0
        return CameraHealthResult(False, reason)

    def update(self, frame, timestamp_sec, *, read_ok=True):
        now = timestamp_sec
        if (
            isinstance(now, bool)
            or not isinstance(now, (float, int))
            or not math.isfinite(now)
            or now < 0
            or (self._last_time is not None and now < self._last_time)
        ):
            raise ValueError("Invalid camera-health timestamp.")
        self._last_time = now

        if (
            not read_ok
            or not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or min(frame.shape[:2]) < 2
        ):
            self._fingerprint = self._same_since = self._black_since = None
            return self._bad(
                "SIGNAL_LOST" if not read_ok else "INVALID_FRAME"
            )

        fingerprint = (
            frame.shape,
            hashlib.blake2s(frame.tobytes(), digest_size=16).digest(),
        )
        changed = fingerprint != self._fingerprint
        if changed:
            self._fingerprint = fingerprint
            self._same_since = now

        height, width = frame.shape[:2]
        sample = frame[
            ::max(1, height // 54),
            ::max(1, width // 96),
        ]
        black = (
            float(np.mean(np.max(sample, axis=2) <= self.settings.black_level))
            >= self.settings.black_fraction
        )
        if black:
            if self._black_since is None:
                self._black_since = now
            if now - self._black_since >= self.settings.black_sec - 1e-9:
                return self._bad("BLACK_FRAME_SUSPECTED")
        else:
            self._black_since = None

        if now - self._same_since >= self.settings.frozen_sec - 1e-9:
            return self._bad("FROZEN_FRAME_SUSPECTED")

        if self._unavailable:
            if black:
                return self._bad("BLACK_FRAME_SUSPECTED")
            if self._recovery_since is None:
                self._recovery_since = now
            self._recovery_changes += int(changed)
            if (
                now - self._recovery_since < self.settings.recovery_sec - 1e-9
                or self._recovery_changes < 2
            ):
                return CameraHealthResult(False, "RECOVERING")
            self._unavailable = False
            self._recovery_since = None
            self._recovery_changes = 0

        return CameraHealthResult(True, "AVAILABLE")