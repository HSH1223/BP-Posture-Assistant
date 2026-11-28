"""영상상 지지면 기준선과 고정 커프 기준점의 저장·불러오기."""

from dataclasses import dataclass
import json
import math
from pathlib import Path


def _finite(value) -> bool:
    try:
        return not isinstance(value, bool) and math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(frozen=True)
class SupportLine:
    p1: tuple[float, float]
    p2: tuple[float, float]
    kind: str = "FLOOR"

    def __post_init__(self):
        for point in (self.p1, self.p2):
            if len(point) != 2 or not all(
                _finite(v) and 0 <= v <= 1 for v in point
            ):
                raise ValueError(
                    "Support points must be normalized to [0, 1]."
                )

        if abs(self.p2[0] - self.p1[0]) < 0.10:
            raise ValueError(
                "Select two points farther apart in x."
            )

        if self.kind not in ("FLOOR", "FOOTREST"):
            raise ValueError("Unsupported surface kind.")

        object.__setattr__(
            self, "p1", tuple(float(v) for v in self.p1)
        )
        object.__setattr__(
            self, "p2", tuple(float(v) for v in self.p2)
        )

    def y_at(self, x: float) -> float | None:
        if not _finite(x) or not min(
            self.p1[0], self.p2[0]
        ) <= x <= max(self.p1[0], self.p2[0]):
            return None

        fraction = (
            (x - self.p1[0])
            / (self.p2[0] - self.p1[0])
        )

        return (
            self.p1[1]
            + fraction * (self.p2[1] - self.p1[1])
        )


def _validate_context(context):
    if not isinstance(context, dict) or set(context) != {
        "camera_index",
        "camera_backend",
        "capture_size",
        "analysis_size",
    }:
        raise ValueError("Invalid camera context.")

    for key in ("camera_index", "camera_backend"):
        if (
            type(context[key]) is not int
            or context[key] < 0
        ):
            raise ValueError("Invalid camera identifier.")

    for key in ("capture_size", "analysis_size"):
        size = context[key]

        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(
                type(value) is not int or value <= 0
                for value in size
            )
        ):
            raise ValueError("Invalid image size.")

    width, height = context["capture_size"]
    analysis_width, analysis_height = context["analysis_size"]

    if width * analysis_height != height * analysis_width:
        raise ValueError("Capture/analysis aspect mismatch.")


def _read_settings(path):
    path = Path(path)

    data = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {}
    )

    if not isinstance(data, dict):
        raise ValueError("Settings must be a JSON object.")

    return data


def load_support_line(path, context):
    """설정이 없으면 None, 잘못된 설정이면 예외."""

    _validate_context(context)
    data = _read_settings(path)

    if "feet_reference" not in data:
        return None

    record = data["feet_reference"]

    if (
        not isinstance(record, dict)
        or type(record.get("version")) is not int
    ):
        raise ValueError("Invalid support reference.")

    if record["version"] != 1:
        raise ValueError("Unsupported reference version.")

    saved_context = record.get("camera")
    _validate_context(saved_context)

    if saved_context != context:
        raise ValueError(
            "Camera or image size changed. Select the line again."
        )

    points = record.get("points")

    if not isinstance(points, list) or len(points) != 2:
        raise ValueError("Two reference points are required.")

    return SupportLine(
        points[0], points[1], record.get("kind")
    )


def save_support_line(path, line, context):
    """다른 설정은 보존합니다. line=None이면 기준선만 삭제합니다."""

    _validate_context(context)

    if line is not None and not isinstance(line, SupportLine):
        raise ValueError("Invalid support line.")

    data = _read_settings(path)

    if line is None:
        data.pop("feet_reference", None)
    else:
        data["feet_reference"] = {
            "version": 1,
            "camera": context,
            "kind": line.kind,
            "points": [line.p1, line.p2],
        }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def _normalized_point(point):
    if (
        not isinstance(point, (list, tuple))
        or len(point) != 2
        or not all(
            _finite(value) and 0 <= value <= 1
            for value in point
        )
    ):
        raise ValueError(
            "Cuff point must be two normalized finite coordinates."
        )

    return tuple(float(value) for value in point)


def load_cuff_point(path, context):
    """클릭한 고정 커프 기준점을 불러옵니다. 없으면 None."""

    _validate_context(context)
    data = _read_settings(path)

    if "cuff_reference" not in data:
        return None

    record = data["cuff_reference"]

    if (
        not isinstance(record, dict)
        or type(record.get("version")) is not int
        or record["version"] != 1
        or record.get("source") != "MANUAL_CLICK"
    ):
        raise ValueError("Invalid manual cuff reference.")

    saved_context = record.get("camera")
    _validate_context(saved_context)

    if saved_context != context:
        raise ValueError(
            "Camera or image size changed. "
            "Select cuff center again."
        )

    return _normalized_point(record.get("point"))


def save_cuff_point(path, point, context):
    """다른 설정은 보존합니다. point=None이면 커프 기준점만 삭제합니다."""

    _validate_context(context)

    normalized = (
        None
        if point is None
        else _normalized_point(point)
    )

    data = _read_settings(path)

    if normalized is None:
        data.pop("cuff_reference", None)
    else:
        data["cuff_reference"] = {
            "version": 1,
            "source": "MANUAL_CLICK",
            "camera": context,
            "point": normalized,
        }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)