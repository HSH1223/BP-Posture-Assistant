# landmark_filter.py
"""프레임 간격을 반영하는 2차원 EMA 필터."""

import math


class TimeAdjustedEMA:
    def __init__(self, alpha: float = 0.4, reference_fps: float = 15.0):
        if not math.isfinite(alpha) or not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1].")
        if not math.isfinite(reference_fps) or reference_fps <= 0:
            raise ValueError("reference_fps must be positive.")

        self.alpha = alpha
        self.reference_fps = reference_fps
        self.reset()

    def reset(self) -> None:
        self._point = None
        self._timestamp = None

    def update(
        self,
        point: tuple[float, float],
        timestamp_sec: float,
    ) -> tuple[float, float]:
        if len(point) != 2 or not all(math.isfinite(v) for v in point):
            raise ValueError("Expected two finite coordinates.")

        now = float(timestamp_sec)
        if not math.isfinite(now) or now < 0:
            raise ValueError("Invalid timestamp.")

        if self._timestamp is not None and now <= self._timestamp:
            raise ValueError("Timestamps must strictly increase.")

        current = (float(point[0]), float(point[1]))

        if self._point is None:
            self._point = current
        else:
            dt = now - self._timestamp
            weight = 1 - (1 - self.alpha) ** (
                self.reference_fps * dt
            )
            self._point = tuple(
                weight * value + (1 - weight) * previous
                for value, previous in zip(current, self._point)
            )

        self._timestamp = now
        return self._point