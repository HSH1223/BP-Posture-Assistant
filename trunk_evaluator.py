# trunk_evaluator.py
"""영상 종횡비를 반영하는 상체 기울기 평가."""

from dataclasses import dataclass
import math

from landmark_filter import TimeAdjustedEMA
from posture_evaluator import Landmark2D


@dataclass(frozen=True)
class TrunkSettings:
    limit_deg: float = 10.0
    visibility_min: float = 0.60
    presence_min: float = 0.50
    ema_alpha: float = 0.40
    ema_reference_fps: float = 10.0
    pass_sec: float = 1.0
    fail_sec: float = 1.0
    unknown_sec: float = 0.5
    min_torso_height_ratio: float = 0.05

    def __post_init__(self):
        for name in (
            "limit_deg",
            "visibility_min",
            "presence_min",
            "pass_sec",
            "fail_sec",
            "unknown_sec",
            "min_torso_height_ratio",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"Invalid {name}.")

        if not 0 < self.limit_deg < 90:
            raise ValueError("limit_deg must be between 0 and 90.")

        if not (
            0 <= self.visibility_min <= 1
            and 0 <= self.presence_min <= 1
            and 0 < self.min_torso_height_ratio < 1
            and min(
                self.pass_sec,
                self.fail_sec,
                self.unknown_sec,
            ) > 0
        ):
            raise ValueError("Invalid trunk settings.")

        TimeAdjustedEMA(
            self.ema_alpha,
            self.ema_reference_fps,
        )


@dataclass(frozen=True)
class TrunkResult:
    status: str
    reason: str
    message: str
    angle_deg: float | None = None
    shoulder_xy: tuple[float, float] | None = None
    hip_xy: tuple[float, float] | None = None


class TrunkEvaluator:
    def __init__(
        self,
        settings: TrunkSettings | None = None,
    ):
        self.settings = settings or TrunkSettings()

        self._filters = [
            TimeAdjustedEMA(
                self.settings.ema_alpha,
                self.settings.ema_reference_fps,
            )
            for _ in range(2)
        ]
        self.reset()

    def reset(self) -> None:
        for smoother in self._filters:
            smoother.reset()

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
            return TrunkResult("UNKNOWN", reason, message)

        if self._missing_since is None:
            self._missing_since = now

        expired = (
            now - self._missing_since
            >= self.settings.unknown_sec - 1e-9
        )

        return TrunkResult(
            "UNKNOWN" if expired else "CHECKING",
            reason,
            message,
        )

    def update(
        self,
        shoulder: Landmark2D | None,
        hip: Landmark2D | None,
        image_width: int,
        image_height: int,
        timestamp_sec: float,
        *,
        installation_confirmed: bool,
    ) -> TrunkResult:
        if any(
            type(value) is not int or value <= 0
            for value in (image_width, image_height)
        ):
            raise ValueError(
                "Image dimensions must be positive integers."
            )

        now = float(timestamp_sec)
        if not math.isfinite(now) or now < 0:
            raise ValueError("Invalid timestamp.")

        if self._last_time is not None:
            if now <= self._last_time:
                raise ValueError(
                    "Timestamps must strictly increase."
                )

            if (
                now - self._last_time
                > self.settings.unknown_sec + 1e-9
            ):
                self.reset()

        self._last_time = now

        if not installation_confirmed:
            for smoother in self._filters:
                smoother.reset()

            return self._unavailable(
                now,
                "INSTALLATION_UNCONFIRMED",
                "촬영 조건을 먼저 확인하세요.",
                immediate=True,
            )

        points = []

        for landmark, smoother in zip(
            (shoulder, hip),
            self._filters,
        ):
            if landmark is not None and landmark.usable(
                self.settings.visibility_min,
                self.settings.presence_min,
            ):
                points.append(
                    smoother.update(
                        (landmark.x, landmark.y),
                        now,
                    )
                )
            else:
                smoother.reset()
                points.append(None)

        if any(point is None for point in points):
            return self._unavailable(
                now,
                "LANDMARKS_UNAVAILABLE",
                "상체가 카메라에 보이도록 해주세요.",
            )

        shoulder_xy, hip_xy = points

        if (
            hip.y - shoulder.y
            < self.settings.min_torso_height_ratio
            or hip_xy[1] - shoulder_xy[1]
            < self.settings.min_torso_height_ratio
        ):
            for smoother in self._filters:
                smoother.reset()

            return self._unavailable(
                now,
                "TORSO_GEOMETRY_UNCERTAIN",
                "몸통 위치를 확인할 수 없습니다.",
                immediate=True,
            )

        # 정규화 좌표에 실제 영상 너비·높이를 반영합니다.
        dx = (
            abs(shoulder_xy[0] - hip_xy[0])
            * image_width
        )
        dy = (
            (hip_xy[1] - shoulder_xy[1])
            * image_height
        )
        angle = math.degrees(math.atan2(dx, dy))

        upright = (
            angle <= self.settings.limit_deg
            or math.isclose(
                angle,
                self.settings.limit_deg,
                rel_tol=0,
                abs_tol=1e-9,
            )
        )

        candidate = "UPRIGHT" if upright else "TILTED"
        self._missing_since = None

        if candidate != self._candidate:
            self._candidate = candidate
            self._candidate_since = now

        duration = (
            self.settings.pass_sec
            if upright
            else self.settings.fail_sec
        )

        stable = (
            now - self._candidate_since
            >= duration - 1e-9
        )

        status = (
            ("PASS" if upright else "FAIL")
            if stable
            else "CHECKING"
        )

        message = "상체 기울기를 확인하고 있습니다."

        if stable:
            message = (
                "화면상 상체 기울기가 기준 범위 안입니다."
                if upright
                else "상체를 바로 세우고 등을 등받이에 기대세요."
            )

        return TrunkResult(
            status,
            candidate,
            message,
            angle,
            shoulder_xy,
            hip_xy,
        )