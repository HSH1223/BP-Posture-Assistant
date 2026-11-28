"""기준점과 공존하는 평가 설정. 검증 후 원자적으로 저장하고 세션별로 고정합니다."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
from session_controller import READINESS_POLICY
import tempfile


SETTINGS_KEY = "evaluation_settings"
SCHEMA_VERSION = 1
MONITOR_MODE = "TUNNEL_FIXED_CUFF_2D"


class SettingsError(ValueError):
    pass


def default_factories():
    from posture_evaluator import HeightSettings
    from trunk_evaluator import TrunkSettings
    from feet_evaluator import FeetSettings
    from motion_evaluator import MotionSettings
    from session_controller import SessionSettings
    from camera_health import CameraHealthSettings
    return {
        "height": HeightSettings, "trunk": TrunkSettings, "feet": FeetSettings,
        "motion": MotionSettings, "session": SessionSettings, "camera_health": CameraHealthSettings,
    }


def defaults(factories=None):
    factories = factories or default_factories()
    return {
        group: asdict(factory(**(
            {"heart_alpha": .35, "tolerance_ratio": .10} if group == "height" else
            {"limit_deg": 10.} if group == "trunk" else {}
        )))
        for group, factory in factories.items()
    }


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _finite(value):
    try:
        return math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def _check_range(group, name, value):
    unit_interval = {"visibility_min", "presence_min", "heart_alpha"}
    positive_unit = {"ema_alpha", "tolerance_ratio", "threshold_ratio", "min_torso_ratio", "black_fraction"}
    positive = {"ema_reference_fps", "pass_sec", "fail_sec", "unknown_sec", "ready_sec",
                "max_update_gap_sec", "interval_sec", "max_interval_sec", "black_sec", "frozen_sec", "recovery_sec"}
    valid = True
    if name in unit_interval:
        valid = 0 <= value <= 1
    elif name in positive_unit:
        valid = 0 < value <= 1
    elif name in positive:
        valid = value > 0
    elif name == "limit_deg":
        valid = 0 < value < 90
    if not valid:
        raise SettingsError(f"{group}.{name}: 허용 가능한 숫자 범위를 확인하세요.")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SettingsError(f"중복된 설정 키: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise SettingsError(f"유한한 숫자만 사용할 수 있습니다: {value}")


def _read(path):
    path = Path(path)
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_pairs,
                           parse_constant=_invalid_constant)
    except (ValueError, UnicodeError) as error:
        raise SettingsError(f"설정 JSON을 읽지 못했습니다: {error}") from error
    if not isinstance(value, dict):
        raise SettingsError("설정 파일의 최상위는 JSON 객체여야 합니다.")
    return value


def _record(root):
    if SETTINGS_KEY not in root:
        return {}, 0, "DEFAULT"
    record = root[SETTINGS_KEY]
    if not isinstance(record, dict) or set(record) != {"schema_version", "revision", "monitor_mode", "parameters"}:
        raise SettingsError("평가 설정 구조가 올바르지 않습니다.")
    if type(record["schema_version"]) is not int or record["schema_version"] != SCHEMA_VERSION:
        raise SettingsError("지원하지 않는 평가 설정 버전입니다.")
    if type(record["revision"]) is not int or record["revision"] < 1:
        raise SettingsError("평가 설정 revision이 올바르지 않습니다.")
    if record["monitor_mode"] != MONITOR_MODE:
        raise SettingsError("현재는 터널형 고정 커프의 영상 2D 비교 모드만 지원합니다.")
    return record["parameters"], record["revision"], "SAVED"


def validate(parameters, factories=None):
    factories = factories or default_factories()
    baseline = defaults(factories)
    if not isinstance(parameters, dict) or not set(parameters) <= set(baseline):
        raise SettingsError("알 수 없는 평가 설정 그룹입니다.")
    normalized = {}
    for group, base_values in baseline.items():
        changes = parameters.get(group, {})
        if not isinstance(changes, dict) or not set(changes) <= set(base_values):
            raise SettingsError(f"{group}: 알 수 없는 설정 항목입니다.")
        values = dict(base_values, **changes)
        for name, value in values.items():
            expected = base_values[name]
            if type(expected) is float:
                valid = type(value) in (int, float) and _finite(value)
                if valid:
                    values[name] = float(value)
            elif type(expected) is int:
                valid = type(value) is int
            elif type(expected) in (bool, str, type(None)):
                valid = type(value) is type(expected)
            else:
                raise SettingsError(f"{group}.{name}: 지원하지 않는 설정 자료형입니다.")
            if not valid:
                raise SettingsError(f"{group}.{name}: 설정 자료형 또는 숫자 범위를 확인하세요.")
            _check_range(group, name, values[name])
        try:
            normalized[group] = asdict(factories[group](**values))
        except (TypeError, ValueError, OverflowError) as error:
            raise SettingsError(f"{group}: {error}") from error
    try:
        _canonical(normalized)
    except (TypeError, ValueError, OverflowError) as error:
        raise SettingsError(f"설정을 저장 가능한 JSON으로 변환하지 못했습니다: {error}") from error
    return normalized


@dataclass(frozen=True)
class RuntimeSettings:
    payload: str
    revision: int
    origin: str
    factories: dict = field(repr=False, compare=False)

    @property
    def parameters(self):
        return json.loads(self.payload)

    @property
    def metadata(self):
        return {
            "schema_version": SCHEMA_VERSION, "revision": self.revision, "origin": self.origin,
            "monitor_mode": MONITOR_MODE, "readiness_policy": READINESS_POLICY,
            "manual_confirmation_required": False,
            "parameter_hash": hashlib.sha256(self.payload.encode("utf-8")).hexdigest(),
        }

    def construct(self):
        return {group: self.factories[group](**values) for group, values in self.parameters.items()}


def load_settings(path, *, overrides=None, factories=None):
    factories = factories or default_factories()
    parameters, revision, origin = _record(_read(path))
    parameters = validate(parameters, factories)
    if overrides:
        if not isinstance(overrides, dict) or not set(overrides) <= set(parameters):
            raise SettingsError("알 수 없는 실행 옵션 그룹입니다.")
        for group, values in overrides.items():
            if not isinstance(values, dict):
                raise SettingsError("실행 옵션은 설정 항목의 객체여야 합니다.")
            parameters[group].update(values)
        parameters = validate(parameters, factories)
        origin = "CLI_OVERRIDE"
    return RuntimeSettings(_canonical(parameters), revision, origin, dict(factories))


def save_settings(path, parameters, *, expected_revision=None, factories=None):
    factories = factories or default_factories()
    parameters = validate(parameters, factories)
    path = Path(path)
    root = _read(path)
    _, revision, _ = _record(root)
    if expected_revision is not None and expected_revision != revision:
        raise SettingsError("다른 곳에서 평가 설정을 변경했습니다. 설정 창을 다시 열어주세요.")
    root[SETTINGS_KEY] = {
        "schema_version": SCHEMA_VERSION, "revision": revision + 1,
        "monitor_mode": MONITOR_MODE, "parameters": parameters,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            json.dump(root, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return RuntimeSettings(_canonical(parameters), revision + 1, "SAVED", dict(factories))
