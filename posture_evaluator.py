# posture_evaluator.py
"""커프 표식과 추정 심장점의 2D 정렬 평가."""

from dataclasses import dataclass
import math

from landmark_filter import TimeAdjustedEMA


def _finite(value) -> bool:
    try:
        return not isinstance(value, bool) and math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(frozen=True)
class Landmark2D:
    x: float
    y: float
    visibility: float | None
    presence: float | None

    def usable(
        self,
        visibility_min: float,
        presence_min: float,
    ) -> bool:
        return (
            all(
                _finite(v)
                for v in (
                    self.x,
                    self.y,
                    self.visibility,
                    self.presence,
                )
            )
            and 0 <= self.x <= 1
            and 0 <= self.y <= 1
            and visibility_min <= self.visibility <= 1
            and presence_min <= self.presence <= 1
        )


@dataclass(frozen=True)
class HeightSettings:
    # 기존 설계의 시연용 초기값이며 임상 검증값이 아닙니다.
    heart_alpha: float | None = 0.35
    tolerance_ratio: float | None = 0.10

    visibility_min: float = 0.60
    presence_min: float = 0.50

    ema_alpha: float = 0.40
    ema_reference_fps: float = 15.0

    pass_sec: float = 1.0
    fail_sec: float = 1.0
    unknown_sec: float = 0.5

    # 몸통의 영상상 세로 길이가 너무 짧을 때 계산을 막습니다.
    min_torso_height_ratio: float = 0.05

    def __post_init__(self):
        if self.heart_alpha is not None and not (
            _finite(self.heart_alpha)
            and 0 <= self.heart_alpha <= 1
        ):
            raise ValueError("Invalid heart_alpha.")

        if self.tolerance_ratio is not None and not (
            _finite(self.tolerance_ratio)
            and 0 < self.tolerance_ratio <= 1
        ):
            raise ValueError("Invalid tolerance_ratio.")

        for name in ("visibility_min", "presence_min"):
            value = getattr(self, name)
            if not _finite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid {name}.")

        for name in ("pass_sec", "fail_sec", "unknown_sec"):
            value = getattr(self, name)
            if not _finite(value) or value <= 0:
                raise ValueError(f"Invalid {name}.")

        if not (
            _finite(self.min_torso_height_ratio)
            and 0 < self.min_torso_height_ratio < 1
        ):
            raise ValueError("Invalid min_torso_height_ratio.")

        TimeAdjustedEMA(self.ema_alpha, self.ema_reference_fps)


@dataclass(frozen=True)
class HeightResult:
    status: str
    reason: str
    message: str
    ratio: float | None = None
    heart_xy: tuple[float, float] | None = None
    cuff_xy: tuple[float, float] | None = None


class HeightEvaluator:
    def __init__(
        self,
        settings: HeightSettings | None = None,
    ):
        self.settings = settings or HeightSettings()

        # 어깨, 엉덩이, 표식의 필터 상태를 독립적으로 관리합니다.
        self._filters = [
            TimeAdjustedEMA(
                self.settings.ema_alpha,
                self.settings.ema_reference_fps,
            )
            for _ in range(3)
        ]
        self.reset()

    def reset(self) -> None:
        for item in self._filters:
            item.reset()

        self._last_time = None
        self._candidate = None
        self._candidate_since = None
        self._missing_since = None

    def _unavailable(
        self,
        now,
        reason,
        message,
        immediate=False,
    ):
        self._candidate = None
        self._candidate_since = None

        if immediate:
            self._missing_since = None
            return HeightResult("UNKNOWN", reason, message)

        if self._missing_since is None:
            self._missing_since = now

        expired = (
            now - self._missing_since
            >= self.settings.unknown_sec - 1e-9
        )

        return HeightResult(
            "UNKNOWN" if expired else "CHECKING",
            reason,
            message,
        )

    def update(
        self,
        shoulder: Landmark2D | None,
        hip: Landmark2D | None,
        cuff_xy: tuple[float, float] | None,
        timestamp_sec: float,
        *,
        marker_status: str,
        installation_confirmed: bool,
    ) -> HeightResult:
        now = float(timestamp_sec)

        if not _finite(now) or now < 0:
            raise ValueError("Invalid timestamp.")

        if self._last_time is not None:
            if now <= self._last_time:
                raise ValueError("Timestamps must strictly increase.")

            if (
                now - self._last_time
                > self.settings.unknown_sec + 1e-9
            ):
                self.reset()

        self._last_time = now

        if not installation_confirmed:
            for item in self._filters:
                item.reset()

            return self._unavailable(
                now,
                "INSTALLATION_UNCONFIRMED",
                "촬영 조건을 먼저 확인하세요.",
                immediate=True,
            )

        if (
            self.settings.heart_alpha is None
            or self.settings.tolerance_ratio is None
        ):
            return self._unavailable(
                now,
                "SETTINGS_UNCONFIGURED",
                "높이 추정 설정을 확인하세요.",
                immediate=True,
            )

        joint_points = []

        for point, smoother in zip(
            (shoulder, hip),
            self._filters[:2],
        ):
            if point is not None and point.usable(
                self.settings.visibility_min,
                self.settings.presence_min,
            ):
                joint_points.append(
                    smoother.update((point.x, point.y), now)
                )
            else:
                smoother.reset()
                joint_points.append(None)

        marker_valid = (
            marker_status == "DETECTED"
            and cuff_xy is not None
            and len(cuff_xy) == 2
            and all(
                _finite(v) and 0 <= v <= 1
                for v in cuff_xy
            )
        )

        if marker_valid:
            cuff = self._filters[2].update(cuff_xy, now)
        else:
            self._filters[2].reset()
            cuff = None

        if cuff is None:
            return self._unavailable(
                now,
                "MARKER_UNAVAILABLE",
                "커프 표식을 확인하세요.",
                immediate=(marker_status == "UNKNOWN"),
            )

        if any(point is None for point in joint_points):
            return self._unavailable(
                now,
                "LANDMARKS_UNAVAILABLE",
                "어깨와 엉덩이가 보이도록 해주세요.",
            )

        shoulder_xy, hip_xy = joint_points

        raw_height = hip.y - shoulder.y
        torso_height = hip_xy[1] - shoulder_xy[1]

        if (
            raw_height < self.settings.min_torso_height_ratio
            or torso_height < self.settings.min_torso_height_ratio
        ):
            for item in self._filters[:2]:
                item.reset()

            return self._unavailable(
                now,
                "TORSO_GEOMETRY_UNCERTAIN",
                "몸통 위치를 확인할 수 없습니다.",
                immediate=True,
            )

        alpha = self.settings.heart_alpha
        heart = tuple(
            start + alpha * (end - start)
            for start, end in zip(shoulder_xy, hip_xy)
        )

        # 영상 y축은 아래쪽으로 증가합니다.
        # 양수: 심장 대용점이 표식보다 아래 -> 의자 올리기.
        ratio = (heart[1] - cuff[1]) / torso_height

        aligned = (
            abs(ratio) <= self.settings.tolerance_ratio
            or math.isclose(
                abs(ratio),
                self.settings.tolerance_ratio,
                rel_tol=0,
                abs_tol=1e-12,
            )
        )

        if not aligned and ratio > 0:
            candidate = "RAISE_CHAIR"
            stable_status = "FAIL"
            message = (
                "팔을 커프에서 뺀 뒤 의자를 조금 올려주세요."
            )
        elif not aligned:
            candidate = "LOWER_CHAIR"
            stable_status = "FAIL"
            message = (
                "팔을 커프에서 뺀 뒤 의자를 조금 낮춰주세요."
            )
        else:
            candidate = "ALIGNED"
            stable_status = "PASS"
            message = (
                "화면상 높이가 맞습니다. "
                "현재 의자 높이를 유지하세요."
            )

        self._missing_since = None

        if self._candidate != candidate:
            self._candidate = candidate
            self._candidate_since = now

        duration = (
            self.settings.pass_sec
            if stable_status == "PASS"
            else self.settings.fail_sec
        )
        stable = (
            now - self._candidate_since >= duration - 1e-9
        )

        return HeightResult(
            stable_status if stable else "CHECKING",
            candidate,
            message if stable else "높이 정렬을 확인하고 있습니다.",
            ratio,
            heart,
            cuff,
        )