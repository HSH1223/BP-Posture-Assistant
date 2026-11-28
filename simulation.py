"""CAMERA와 같은 앱 루프에 입력하는 가상 좌표·영상 공급원입니다."""

from dataclasses import dataclass, replace
import math
import time

from calibration import SupportLine
from posture_evaluator import Landmark2D


SCENARIO_KEYS = {
    "g": "NORMAL", "u": "HEART_LOW", "d": "HEART_HIGH",
    "t": "TRUNK_TILT", "f": "FOOT_LIFTED", "m": "MOVING",
    "p": "POSE_MISSING", "l": "LOW_CONFIDENCE", "c": "CUFF_MISSING",
    "b": "FLOOR_MISSING", "x": "CAMERA_LOSS", "v": "INSTALLATION_CHANGED",
}
SCENARIOS = tuple(SCENARIO_KEYS.values()) + ("CUSTOM",)
CONTROL_LIMITS = {"torso_dy": (-.15, .15), "shoulder_dx": (-.15, .15), "foot_lift": (0., .20)}
SIMULATION_FLOOR = SupportLine((.1, .9), (.95, .9), "FLOOR")


def cuff_point(heart_alpha):
    return (.70, .25 + heart_alpha * (.65 - .25))


@dataclass(frozen=True)
class SimulationSample:
    landmarks: tuple[Landmark2D, ...] | None
    frame_available: bool = True
    cuff_available: bool = True
    floor_available: bool = True
    installation_valid: bool = True


def make_sample(scenario, elapsed_sec):
    """판정 상태를 만들지 않고, 기존 평가기에 전달할 좌표만 생성합니다."""
    if scenario not in SCENARIOS:
        raise ValueError("Unknown simulation scenario.")
    if (isinstance(elapsed_sec, bool) or not isinstance(elapsed_sec, (int, float))
            or not math.isfinite(elapsed_sec) or elapsed_sec < 0):
        raise ValueError("Invalid scenario time.")
    positions = {
        11: (.70, .25), 23: (.70, .65), 25: (.78, .80),
        27: (.78, .88), 29: (.65, .90), 31: (.80, .90),
    }
    if scenario in ("HEART_LOW", "HEART_HIGH"):
        dy = .10 if scenario == "HEART_LOW" else -.10
        for index in (11, 23):
            x, y = positions[index]
            positions[index] = (x, y + dy)
    if scenario == "TRUNK_TILT":
        positions[11] = (.84, .25)
    if scenario == "FOOT_LIFTED":
        positions[29], positions[31] = (.65, .75), (.80, .75)
    if scenario == "MOVING":
        phase = elapsed_sec % 4
        dx = .06 * (phase if phase <= 2 else 4 - phase)
        positions = {index: (x + dx, y) for index, (x, y) in positions.items()}
    confidence = .2 if scenario == "LOW_CONFIDENCE" else .99
    points = [Landmark2D(.5, .5, 0, 0) for _ in range(33)]
    for index, (x, y) in positions.items():
        points[index] = Landmark2D(x, y, confidence, confidence)
    return SimulationSample(
        None if scenario in ("POSE_MISSING", "CAMERA_LOSS") else tuple(points),
        frame_available=scenario != "CAMERA_LOSS",
        cuff_available=scenario != "CUFF_MISSING",
        floor_available=scenario != "FLOOR_MISSING",
        installation_valid=scenario != "INSTALLATION_CHANGED",
    )


def draw_simulation_pose(image, landmarks):
    import cv2
    height, width = image.shape[:2]
    for first, second in ((11, 23), (23, 25), (25, 27), (27, 29), (29, 31)):
        a, b = landmarks[first], landmarks[second]
        cv2.line(image, (round(a.x * width), round(a.y * height)),
                 (round(b.x * width), round(b.y * height)), (180, 220, 255), 4)
    for index in (11, 23, 25, 27, 29, 31):
        point = landmarks[index]
        cv2.circle(image, (round(point.x * width), round(point.y * height)),
                   6, (255, 200, 0), -1)


class SimulationSource:
    """기존 영상 루프와 호환되는 가상 입력이며 실카메라에 접근하지 않습니다."""

    def __init__(self, width, height, heart_alpha, *, clock=None):
        if any(type(value) is not int or value <= 0 for value in (width, height)):
            raise ValueError("Invalid simulation size.")
        if (isinstance(heart_alpha, bool) or not math.isfinite(heart_alpha)
                or not 0 <= heart_alpha <= 1):
            raise ValueError("Invalid heart_alpha.")
        self.width, self.height = width, height
        self.cuff_point = cuff_point(heart_alpha)
        self.support_line = SIMULATION_FLOOR
        self._clock = clock if clock is not None else time.perf_counter
        self._opened = False
        self.scenario = "NORMAL"
        self._scenario_started = None
        self.controls = {name: 0. for name in CONTROL_LIMITS}
        self.sample = make_sample("NORMAL", 0)

    def open(self, *_):
        self._opened = True
        return True

    def set_heart_alpha(self, heart_alpha):
        if (isinstance(heart_alpha, bool) or not math.isfinite(heart_alpha)
                or not 0 <= heart_alpha <= 1):
            raise ValueError("Invalid heart_alpha.")
        self.cuff_point = cuff_point(heart_alpha)

    def set(self, *_):
        return True

    def select(self, scenario, timestamp_sec):
        if scenario not in SCENARIOS:
            raise ValueError("Unknown simulation scenario.")
        if (isinstance(timestamp_sec, bool) or not isinstance(timestamp_sec, (int, float))
                or not math.isfinite(timestamp_sec) or timestamp_sec < 0):
            raise ValueError("Invalid scenario timestamp.")
        self.scenario = scenario
        self._scenario_started = timestamp_sec
        if scenario != "CUSTOM":
            self.controls = {name: 0. for name in CONTROL_LIMITS}

    def adjust(self, name, value, timestamp_sec):
        if (name not in CONTROL_LIMITS or isinstance(value, bool)
                or not isinstance(value, (int, float)) or not math.isfinite(value)
                or not CONTROL_LIMITS[name][0] <= value <= CONTROL_LIMITS[name][1]):
            raise ValueError("Invalid simulation adjustment.")
        self.select("CUSTOM", timestamp_sec)
        self.controls[name] = float(value)

    def read(self):
        import cv2
        import numpy as np
        if not self._opened:
            return False, None
        now = self._clock()
        if self._scenario_started is None:
            self._scenario_started = now
        self.sample = make_sample(self.scenario, max(0, now - self._scenario_started))
        if self.scenario == "CUSTOM":
            points = list(self.sample.landmarks)
            for index in (11, 23, 29, 31):
                point = points[index]
                x, y = point.x, point.y
                if index in (11, 23):
                    y += self.controls["torso_dy"]
                if index == 11:
                    x += self.controls["shoulder_dx"]
                if index in (29, 31):
                    y -= self.controls["foot_lift"]
                points[index] = Landmark2D(x, y, point.visibility, point.presence)
            self.sample = replace(self.sample, landmarks=tuple(points))
        if not self.sample.frame_available:
            return False, None
        image = np.full((self.height, self.width, 3), 28, dtype=np.uint8)
        if self.sample.floor_available:
            cv2.line(image, (round(.1 * self.width), round(.9 * self.height)),
                     (round(.95 * self.width), round(.9 * self.height)), (0, 180, 180), 3)
        if self.sample.cuff_available:
            x, y = self.cuff_point
            cv2.circle(image, (round(x * self.width), round(y * self.height)),
                       12, (0, 160, 255), 3)
        if self.sample.landmarks is not None:
            draw_simulation_pose(image, self.sample.landmarks)
        return True, image

    def release(self):
        self._opened = False
