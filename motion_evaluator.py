"""원본 관절 좌표의 변위를 사용하는 움직임 평가와 카메라 진단."""

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Mapping

from posture_evaluator import Landmark2D


JOINT_IDS = (11, 23, 25, 27)


def _finite(value):
    try:
        return not isinstance(value, bool) and math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(frozen=True)
class MotionSettings:
    interval_sec: float = 0.5
    max_interval_sec: float = 0.75
    threshold_ratio: float = 0.04
    min_valid_joints: int = 3
    window_size: int = 3
    exceed_votes: int = 2
    visibility_min: float = 0.60
    presence_min: float = 0.50
    min_torso_ratio: float = 0.05
    pass_sec: float = 1.0
    fail_sec: float = 1.0
    unknown_sec: float = 0.5

    def __post_init__(self):
        for name in (
            "interval_sec",
            "max_interval_sec",
            "threshold_ratio",
            "visibility_min",
            "presence_min",
            "min_torso_ratio",
            "pass_sec",
            "fail_sec",
            "unknown_sec",
        ):
            if not _finite(getattr(self, name)):
                raise ValueError(f"Invalid {name}.")

        if not (
            0 < self.interval_sec <= self.max_interval_sec
            and self.threshold_ratio > 0
            and 0 <= self.visibility_min <= 1
            and 0 <= self.presence_min <= 1
            and 0 < self.min_torso_ratio <= 1
            and min(
                self.pass_sec,
                self.fail_sec,
                self.unknown_sec,
            ) > 0
            and type(self.min_valid_joints) is int
            and 3 <= self.min_valid_joints <= len(JOINT_IDS)
            and type(self.window_size) is int
            and self.window_size >= 1
            and type(self.exceed_votes) is int
            and 1 <= self.exceed_votes <= self.window_size
        ):
            raise ValueError("Invalid motion settings.")


@dataclass(frozen=True)
class MotionResult:
    status: str
    reason: str
    message: str
    motion_ratio: float | None = None
    sampled: bool = False
    used_ids: tuple[int, ...] = ()
    exceed_count: int = 0
    window_count: int = 0
    sample_interval_sec: float | None = None
    points_xy: tuple[tuple[int, float, float], ...] = ()


class MotionEvaluator:
    JOINT_IDS = JOINT_IDS

    def __init__(
        self,
        settings: MotionSettings | None = None,
    ):
        self.settings = settings or MotionSettings()
        self.reset()

    def reset(self):
        self._last_time = None
        self._active = False
        self._shape = None
        self._size_invalid = False
        self._missing_since = None
        self._clear_samples()

    def _clear_samples(self):
        self._anchor = None
        self._anchor_at = None
        self._votes = deque(
            maxlen=self.settings.window_size
        )
        self._ratio = None
        self._used = ()
        self._interval = None
        self._candidate = None
        self._candidate_since = None

    def _result(
        self,
        status,
        reason,
        message,
        points,
        sampled=False,
    ):
        return MotionResult(
            status,
            reason,
            message,
            self._ratio,
            sampled,
            self._used,
            sum(self._votes),
            len(self._votes),
            self._interval,
            tuple(
                (index, *point)
                for index, point in sorted(points.items())
            ),
        )

    def _missing(self, now, reason, points):
        self._clear_samples()

        if self._missing_since is None:
            self._missing_since = now

        expired = (
            now - self._missing_since
            >= self.settings.unknown_sec - 1e-9
        )

        return self._result(
            "UNKNOWN" if expired else "CHECKING",
            reason,
            "움직임을 확인할 신체 관절이 충분히 보이지 않습니다.",
            points,
        )

    def update(
        self,
        landmarks: Mapping[int, Landmark2D],
        image_width: int,
        image_height: int,
        timestamp_sec: float,
        *,
        measuring: bool,
        installation_confirmed: bool,
    ) -> MotionResult:
        if (
            not _finite(timestamp_sec)
            or timestamp_sec < 0
        ):
            raise ValueError("Invalid timestamp.")

        now = float(timestamp_sec)

        if (
            self._last_time is not None
            and now <= self._last_time
        ):
            raise ValueError(
                "Timestamps must strictly increase."
            )

        if any(
            type(size) is not int or size <= 0
            for size in (image_width, image_height)
        ):
            raise ValueError(
                "Image dimensions must be positive integers."
            )

        gap = (
            self._active
            and self._last_time is not None
            and now - self._last_time
            > self.settings.unknown_sec + 1e-9
        )
        self._last_time = now

        if not measuring or not installation_confirmed:
            self._active = False
            self._shape = None
            self._size_invalid = False
            self._missing_since = None
            self._clear_samples()

            return self._result(
                "UNKNOWN",
                (
                    "NOT_MEASURING"
                    if not measuring
                    else "INSTALLATION_UNCONFIRMED"
                ),
                (
                    "움직임 감시가 대기 중입니다."
                    if not measuring
                    else "촬영 조건을 먼저 확인하세요."
                ),
                {},
            )

        self._active = True
        shape = (image_width, image_height)

        if self._shape is None:
            self._shape = shape
        elif shape != self._shape:
            self._size_invalid = True

        if self._size_invalid:
            self._clear_samples()

            return self._result(
                "UNKNOWN",
                "FRAME_SIZE_CHANGED_RESET_R",
                "영상 크기가 바뀌었습니다. 촬영 조건을 다시 확인하세요.",
                {},
            )

        points = {}

        for index in self.JOINT_IDS:
            point = landmarks.get(index)

            if point is not None and point.usable(
                self.settings.visibility_min,
                self.settings.presence_min,
            ):
                # EMA를 적용하지 않은 현재 좌표를 복사합니다.
                points[index] = (
                    float(point.x),
                    float(point.y),
                )

        if not all(
            index in points for index in (11, 23)
        ):
            return self._missing(
                now,
                "TORSO_LANDMARKS_MISSING",
                points,
            )

        if len(points) < self.settings.min_valid_joints:
            return self._missing(
                now,
                "INSUFFICIENT_JOINTS",
                points,
            )

        def distance(first, second):
            return math.hypot(
                (first[0] - second[0]) * image_width,
                (first[1] - second[1]) * image_height,
            )

        torso = distance(
            points[11], points[23]
        )

        if torso < self.settings.min_torso_ratio * image_height:
            self._clear_samples()
            self._missing_since = None

            return self._result(
                "UNKNOWN",
                "TORSO_SCALE_UNCERTAIN",
                "몸통 기준 길이를 신뢰할 수 없습니다.",
                points,
            )

        if gap:
            self._missing_since = None
            self._clear_samples()
            self._anchor = points
            self._anchor_at = now

            return self._result(
                "UNKNOWN",
                "TIMESTAMP_GAP",
                "영상 갱신 간격이 길어 움직임 기준을 다시 수집합니다.",
                points,
            )

        if self._anchor is None:
            self._missing_since = None
            self._anchor = points
            self._anchor_at = now

        common = tuple(
            index
            for index in self.JOINT_IDS
            if index in points
            and index in self._anchor
        )

        if len(common) < self.settings.min_valid_joints:
            self._clear_samples()
            self._anchor = points
            self._anchor_at = now

            if self._missing_since is None:
                self._missing_since = now

            expired = (
                now - self._missing_since
                >= self.settings.unknown_sec - 1e-9
            )

            return self._result(
                "UNKNOWN" if expired else "CHECKING",
                "JOINT_SET_CHANGED",
                "같은 관절의 좌표를 다시 수집하고 있습니다.",
                points,
            )

        self._missing_since = None
        elapsed = now - self._anchor_at
        sampled = False

        if elapsed >= self.settings.interval_sec - 1e-9:
            if elapsed > self.settings.max_interval_sec + 1e-9:
                self._clear_samples()
                self._anchor = points
                self._anchor_at = now

                return self._result(
                    "UNKNOWN",
                    "COMPARISON_TOO_OLD",
                    "비교 기준 영상이 오래되어 다시 수집합니다.",
                    points,
                )

            previous_torso = distance(
                self._anchor[11],
                self._anchor[23],
            )

            scale = (previous_torso + torso) / 2

            displacement = sum(
                distance(
                    points[index],
                    self._anchor[index],
                )
                for index in common
            ) / len(common)

            self._ratio = displacement / scale

            exceeded = (
                self._ratio > self.settings.threshold_ratio
                and not math.isclose(
                    self._ratio,
                    self.settings.threshold_ratio,
                    abs_tol=1e-12,
                )
            )

            self._votes.append(exceeded)
            self._used = common
            self._interval = elapsed
            self._anchor = points
            self._anchor_at = now
            sampled = True

        if len(self._votes) < self.settings.window_size:
            return self._result(
                "CHECKING",
                "COLLECTING_HISTORY",
                "움직임 비교 자료를 수집하고 있습니다.",
                points,
                sampled,
            )

        target = (
            "FAIL"
            if sum(self._votes) >= self.settings.exceed_votes
            else "PASS"
        )

        if target != self._candidate:
            self._candidate = target
            self._candidate_since = now

        duration = (
            self.settings.fail_sec
            if target == "FAIL"
            else self.settings.pass_sec
        )

        stable = (
            now - self._candidate_since
            >= duration - 1e-9
        )

        return self._result(
            target if stable else "CHECKING",
            "MOVEMENT" if target == "FAIL" else "STILL",
            (
                (
                    "움직임이 감지되었습니다. 가만히 계세요."
                    if target == "FAIL"
                    else "관찰한 관절의 움직임이 기준 범위 안입니다."
                )
                if stable
                else "움직임 판정을 안정화하고 있습니다."
            ),
            points,
            sampled,
        )


def run_camera_check(settings: MotionSettings):
    import cv2
    import numpy as np
    import mediapipe as mp

    from config import (
        CAMERA_INDEX,
        CAMERA_BACKEND,
        CAPTURE_WIDTH,
        CAPTURE_HEIGHT,
        CAPTURE_FPS,
        ANALYSIS_WIDTH,
        ANALYSIS_HEIGHT,
        ANALYSIS_TARGET_FPS,
        VIDEO_STALL_TIMEOUT_SEC,
    )
    from pose_detector import create_pose_landmarker

    evaluator = MotionEvaluator(settings)
    capture = cv2.VideoCapture()
    window = "BP - Raw Motion Check"

    confirmed = False
    watching = False
    overlay = False
    shown = False
    shape = None

    try:
        with create_pose_landmarker() as landmarker:
            if not capture.open(
                CAMERA_INDEX, CAMERA_BACKEND
            ):
                raise RuntimeError(
                    f"Cannot open camera {CAMERA_INDEX}."
                )

            for prop, value in (
                (cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH),
                (cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT),
                (cv2.CAP_PROP_FPS, CAPTURE_FPS),
            ):
                capture.set(prop, value)

            cv2.namedWindow(
                window, cv2.WINDOW_NORMAL
            )
            cv2.resizeWindow(
                window, 960, 540
            )

            print(f"Motion settings: {settings}")
            print(
                "I: confirm setup | S: start WATCH | "
                "E: end WATCH | O: overlay | "
                "R: reset | Q/ESC: exit"
            )
            print(
                "Diagnostic watch only: this does not start "
                "or stop the blood-pressure device."
            )
            print(
                "Raw joints: left shoulder 11, hip 23, "
                "knee 25, ankle 27. No EMA."
            )

            started = time.perf_counter()
            next_analysis = started
            last_valid = started
            last_pose_timestamp = -1
            last_report = None

            while True:
                ok, frame = capture.read()
                now = time.perf_counter()

                valid = (
                    ok
                    and frame is not None
                    and frame.size > 0
                )

                if valid:
                    last_valid = now

                elif (
                    confirmed
                    and now - last_valid
                    >= VIDEO_STALL_TIMEOUT_SEC
                ):
                    confirmed = False
                    evaluator.reset()
                    print(
                        "Camera signal lost. "
                        "Reconfirm installation after recovery."
                    )

                key = cv2.waitKey(
                    1 if valid else 20
                ) & 0xFF

                if key in (
                    ord("q"), ord("Q"), 27
                ):
                    break

                if key in (
                    ord("o"), ord("O")
                ):
                    overlay = not overlay

                if key in (
                    ord("i"), ord("I")
                ) and valid:
                    confirmed = not confirmed
                    evaluator.reset()

                if key in (
                    ord("s"), ord("S")
                ):
                    if confirmed and valid:
                        watching = True
                        evaluator.reset()
                        print(
                            "WATCH started. "
                            "Hold still for the initial history."
                        )
                    else:
                        print(
                            "Confirm the working camera "
                            "with I first."
                        )

                if key in (
                    ord("e"), ord("E")
                ):
                    watching = False
                    evaluator.reset()
                    print("WATCH ended.")

                if key in (
                    ord("r"), ord("R")
                ):
                    watching = False
                    confirmed = False
                    evaluator.reset()

                if shown and cv2.getWindowProperty(
                    window, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break

                if now < next_analysis:
                    continue

                next_analysis = (
                    now + 1 / ANALYSIS_TARGET_FPS
                )

                points = {}
                analysis = None

                if valid:
                    height, width = frame.shape[:2]

                    if (
                        width * ANALYSIS_HEIGHT
                        != height * ANALYSIS_WIDTH
                    ):
                        raise RuntimeError(
                            "Capture/analysis aspect mismatch."
                        )

                    if shape is None:
                        shape = (width, height)
                    elif shape != (width, height):
                        raise RuntimeError(
                            "Capture size changed. "
                            "Restart the check."
                        )

                    analysis = cv2.resize(
                        frame,
                        (ANALYSIS_WIDTH, ANALYSIS_HEIGHT),
                        interpolation=cv2.INTER_AREA,
                    )

                    rgb = cv2.cvtColor(
                        analysis, cv2.COLOR_BGR2RGB
                    )

                    image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb,
                    )

                    timestamp = max(
                        int((now - started) * 1000),
                        last_pose_timestamp + 1,
                    )

                    pose = landmarker.detect_for_video(
                        image, timestamp
                    )
                    last_pose_timestamp = timestamp

                    if pose.pose_landmarks:
                        raw = pose.pose_landmarks[0]

                        points = {
                            index: Landmark2D(
                                raw[index].x,
                                raw[index].y,
                                raw[index].visibility,
                                raw[index].presence,
                            )
                            for index in evaluator.JOINT_IDS
                        }

                result = evaluator.update(
                    points,
                    ANALYSIS_WIDTH,
                    ANALYSIS_HEIGHT,
                    now,
                    measuring=watching,
                    installation_confirmed=confirmed,
                )

                display = (
                    analysis.copy()
                    if analysis is not None
                    else np.zeros(
                        (
                            ANALYSIS_HEIGHT,
                            ANALYSIS_WIDTH,
                            3,
                        ),
                        np.uint8,
                    )
                )

                visible = {
                    index: point
                    for index, point in points.items()
                    if point.usable(
                        settings.visibility_min,
                        settings.presence_min,
                    )
                }

                def pixel(point):
                    return (
                        round(
                            point.x * ANALYSIS_WIDTH
                        ),
                        round(
                            point.y * ANALYSIS_HEIGHT
                        ),
                    )

                if overlay:
                    color = (
                        (0, 0, 255)
                        if result.status == "FAIL"
                        else (0, 255, 255)
                    )

                    for first, second in (
                        (11, 23),
                        (23, 25),
                        (25, 27),
                    ):
                        if first in visible and second in visible:
                            cv2.line(
                                display,
                                pixel(visible[first]),
                                pixel(visible[second]),
                                color,
                                2,
                            )

                    for index, point in visible.items():
                        center = pixel(point)

                        cv2.circle(
                            display,
                            center,
                            5,
                            color,
                            -1,
                        )

                        cv2.putText(
                            display,
                            str(index),
                            (
                                center[0] + 6,
                                center[1] - 6,
                            ),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            color,
                            1,
                        )

                ratio = (
                    "NA"
                    if result.motion_ratio is None
                    else f"{result.motion_ratio:.4f}"
                )

                interval = (
                    "NA"
                    if result.sample_interval_sec is None
                    else f"{result.sample_interval_sec:.3f}s"
                )

                labels = (
                    f"MOTION={result.status} | {result.reason}",
                    (
                        f"WATCH={'ON' if watching else 'OFF'} | "
                        f"setup="
                        f"{'CONFIRMED' if confirmed else 'PRESS I'}"
                    ),
                    (
                        f"RAW JOINTS={len(visible)}/4 | "
                        f"required={settings.min_valid_joints}"
                    ),
                    (
                        f"ratio={ratio} | "
                        f"threshold={settings.threshold_ratio:g}"
                    ),
                    (
                        f"votes={result.exceed_count}/"
                        f"{result.window_count} | "
                        f"interval={interval}"
                    ),
                    (
                        "I: setup | S/E: watch | "
                        "O: overlay | R: reset | Q: exit"
                    ),
                )

                for index, text in enumerate(labels):
                    cv2.putText(
                        display,
                        text,
                        (8, 20 + index * 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43,
                        (0, 255, 255),
                        1,
                    )

                cv2.imshow(window, display)
                shown = True

                report = (
                    result.status,
                    result.reason,
                    ratio,
                    result.exceed_count,
                    result.window_count,
                    tuple(visible),
                    confirmed,
                    watching,
                )

                if report != last_report:
                    print(
                        f"MOTION: {result.status}/"
                        f"{result.reason} | "
                        f"ratio={ratio} | "
                        f"votes={result.exceed_count}/"
                        f"{result.window_count} | "
                        f"raw={len(visible)}/4\n"
                        f"{result.message}",
                        flush=True,
                    )
                    last_report = report

    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("Camera resources released.")


def main():
    import argparse
    import traceback

    parser = argparse.ArgumentParser(
        description="Raw-landmark motion diagnostic."
    )
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=0.04,
    )
    args = parser.parse_args()

    try:
        run_camera_check(
            MotionSettings(
                threshold_ratio=args.motion_threshold
            )
        )
        return 0

    except KeyboardInterrupt:
        return 0

    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())