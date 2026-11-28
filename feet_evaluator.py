"""왼발 뒤꿈치·발끝과 영상상 지지면 기준선을 비교합니다."""

from dataclasses import dataclass
import math
import time
from typing import Mapping

from landmark_filter import TimeAdjustedEMA
from posture_evaluator import Landmark2D
from calibration import SupportLine


def _finite(value) -> bool:
    try:
        return not isinstance(value, bool) and math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(frozen=True)
class FeetSettings:
    # 지지면과의 수직 차이를 영상 전체 높이로 나눈 초기값입니다.
    tolerance_ratio: float = 0.05
    visibility_min: float = 0.60
    presence_min: float = 0.50
    ema_alpha: float = 0.40
    ema_reference_fps: float = 15.0
    pass_sec: float = 1.0
    fail_sec: float = 1.0
    unknown_sec: float = 0.5

    def __post_init__(self):
        for name in (
            "tolerance_ratio",
            "visibility_min",
            "presence_min",
            "pass_sec",
            "fail_sec",
            "unknown_sec",
        ):
            if not _finite(getattr(self, name)):
                raise ValueError(f"Invalid {name}.")

        if not (
            0 < self.tolerance_ratio <= 1
            and 0 <= self.visibility_min <= 1
            and 0 <= self.presence_min <= 1
            and min(
                self.pass_sec,
                self.fail_sec,
                self.unknown_sec,
            ) > 0
        ):
            raise ValueError("Invalid feet settings.")

        TimeAdjustedEMA(
            self.ema_alpha,
            self.ema_reference_fps,
        )


@dataclass(frozen=True)
class FeetResult:
    status: str
    reason: str
    message: str
    left_status: str = "UNKNOWN"

    # 기존 코드와의 호환성을 위해 유지합니다.
    # 오른발은 평가하지 않으며 자동 PASS로 설정하지 않습니다.
    right_status: str = "UNKNOWN"

    left_observed: int = 0
    right_observed: int = 0
    points_xy: tuple[tuple[int, float, float], ...] = ()

    # status는 왼발 자동 평가 결과입니다.
    evaluation_scope: str = "LEFT_FOOT_ONLY"


class FeetEvaluator:
    FOOT_IDS = (29, 31)

    def __init__(self, settings: FeetSettings | None = None):
        self.settings = settings or FeetSettings()

        self._filters = {
            index: TimeAdjustedEMA(
                self.settings.ema_alpha,
                self.settings.ema_reference_fps,
            )
            for index in self.FOOT_IDS
        }

        self.reset()

    def reset(self) -> None:
        for smoother in self._filters.values():
            smoother.reset()

        self._last_time = None
        self._line = None
        self._candidate = None
        self._candidate_since = None
        self._missing_since = None

    def _foot_status(self, indices, distances):
        values = [
            distances[i]
            for i in indices
            if i in distances
        ]

        tolerance = self.settings.tolerance_ratio + 1e-12
        below_line = any(
            value < -tolerance for value in values
        )

        if below_line:
            return "UNKNOWN", len(values), True

        if any(value > tolerance for value in values):
            return "FAIL", len(values), False

        return (
            "PASS" if len(values) == 2 else "UNKNOWN",
            len(values),
            False,
        )

    def update(
        self,
        landmarks: Mapping[int, Landmark2D],
        support_line: SupportLine | None,
        timestamp_sec: float,
        *,
        installation_confirmed: bool,
    ) -> FeetResult:
        now = float(timestamp_sec)

        if not _finite(now) or now < 0:
            raise ValueError("Invalid timestamp.")

        if (
            support_line is not None
            and not isinstance(support_line, SupportLine)
        ):
            raise ValueError("Invalid support line.")

        if (
            self._last_time is not None
            and now <= self._last_time
        ):
            raise ValueError(
                "Timestamps must strictly increase."
            )

        gap = (
            self._last_time is not None
            and now - self._last_time
            > self.settings.unknown_sec + 1e-9
        )

        if gap or support_line != self._line:
            self.reset()

        self._last_time = now
        self._line = support_line

        if not installation_confirmed or support_line is None:
            for smoother in self._filters.values():
                smoother.reset()

            self._candidate = None
            self._candidate_since = None
            self._missing_since = None

            reason = (
                "INSTALLATION_UNCONFIRMED"
                if not installation_confirmed
                else "SUPPORT_LINE_MISSING"
            )

            message = (
                "촬영 조건을 먼저 확인하세요."
                if not installation_confirmed
                else "바닥 또는 발받침의 기준선을 지정하세요."
            )

            return FeetResult(
                "UNKNOWN", reason, message
            )

        positions = {}
        distances = {}

        for index, smoother in self._filters.items():
            point = landmarks.get(index)

            if point is None or not point.usable(
                self.settings.visibility_min,
                self.settings.presence_min,
            ):
                smoother.reset()
                continue

            x, y = smoother.update(
                (point.x, point.y), now
            )

            positions[index] = (x, y)
            line_y = support_line.y_at(x)

            if line_y is not None:
                # 양수는 영상에서 기준선보다 위에 있다는 뜻입니다.
                distances[index] = line_y - y

        outside_reference = any(
            index not in distances
            for index in positions
        )

        left, left_count, left_below = self._foot_status(
            (29, 31), distances
        )

        point_snapshot = tuple(
            (index, point[0], point[1])
            for index, point in sorted(positions.items())
        )

        if left == "FAIL":
            target = (
                "바닥"
                if support_line.kind == "FLOOR"
                else "발받침"
            )

            reason = (
                "LEFT_FOOT_LIFTED"
                if left_count == 2
                else "LEFT_FOOT_LIFTED_PARTIAL"
            )

            message = f"왼발을 {target}에 놓아주세요."

            if support_line.kind == "FLOOR":
                message += (
                    " 발이 닿지 않으면 발받침을 사용하거나 "
                    "도움을 요청하세요."
                )
            else:
                message += (
                    " 발받침을 사용할 수 없으면 "
                    "도움을 요청하세요."
                )

            if left_count < 2:
                message += (
                    " 왼발의 일부 위치는 확인이 불확실합니다."
                )

            desired_status = "FAIL"

        elif left == "PASS":
            reason = "LEFT_FOOT_IN_RANGE"

            message = (
                "왼발 위치가 영상상 지지면 기준 범위 안입니다. "
                "오른발 위치는 직접 확인해주세요."
            )

            desired_status = "PASS"

        else:
            reason = (
                "SUPPORT_LINE_MISMATCH"
                if left_below
                else "OUTSIDE_SUPPORT_REFERENCE"
                if outside_reference
                else "LEFT_FOOT_UNOBSERVED"
            )

            message = (
                "왼발 위치와 지지면 기준선을 다시 확인하세요."
                if left_below
                else "기준선이 왼발 위치를 포함하도록 다시 지정하세요."
                if outside_reference
                else "왼발 뒤꿈치와 발끝을 확인할 수 없습니다."
            )

            self._candidate = None
            self._candidate_since = None

            if self._missing_since is None:
                self._missing_since = now

            expired = (
                now - self._missing_since
                >= self.settings.unknown_sec - 1e-9
            )

            return FeetResult(
                status="UNKNOWN" if expired else "CHECKING",
                reason=reason,
                message=message,
                left_status=left,
                left_observed=left_count,
                points_xy=point_snapshot,
            )

        self._missing_since = None
        candidate = (desired_status, left)

        if candidate != self._candidate:
            self._candidate = candidate
            self._candidate_since = now

        duration = (
            self.settings.pass_sec
            if desired_status == "PASS"
            else self.settings.fail_sec
        )

        stable = (
            now - self._candidate_since
            >= duration - 1e-9
        )

        return FeetResult(
            status=desired_status if stable else "CHECKING",
            reason=reason,
            message=(
                message
                if stable
                else "왼발 위치를 확인하고 있습니다."
            ),
            left_status=left,
            left_observed=left_count,
            points_xy=point_snapshot,
        )


def run_camera_check(settings: FeetSettings) -> None:
    from pathlib import Path

    import cv2
    import numpy as np
    import mediapipe as mp

    from config import (
        ANALYSIS_HEIGHT,
        ANALYSIS_TARGET_FPS,
        ANALYSIS_WIDTH,
        CAMERA_BACKEND,
        CAMERA_INDEX,
        CAPTURE_FPS,
        CAPTURE_HEIGHT,
        CAPTURE_WIDTH,
        SETTINGS_DIR,
    )

    from pose_detector import create_pose_landmarker
    from calibration import (
        load_support_line,
        save_support_line,
    )

    path = Path(SETTINGS_DIR) / "posture_settings.json"

    evaluator = FeetEvaluator(settings)
    capture = cv2.VideoCapture()
    name = "BP - Left Foot Reference"

    line = None
    context = None
    confirmed = False
    overlay = False
    frozen = None
    selected = []
    kind = "FLOOR"
    reference_state = "MISSING"

    def on_click(event, x, y, flags, parameter):
        nonlocal line, confirmed, frozen, reference_state

        if (
            event != cv2.EVENT_LBUTTONDOWN
            or frozen is None
        ):
            return

        if not (
            0 <= x < ANALYSIS_WIDTH
            and 0 <= y < ANALYSIS_HEIGHT
        ):
            return

        point = (
            x / ANALYSIS_WIDTH,
            y / ANALYSIS_HEIGHT,
        )

        if not selected:
            selected.append(point)
            return

        try:
            candidate = SupportLine(
                selected[0], point, kind
            )

            save_support_line(
                path, candidate, context
            )

        except (ValueError, TypeError, OSError) as error:
            print(
                f"Reference not saved: {error}",
                flush=True,
            )
            return

        line = candidate
        reference_state = "SAVED"
        confirmed = False
        frozen = None

        selected.clear()
        evaluator.reset()

        print(
            f"Reference saved: {path}. "
            "Check the line and press I.",
            flush=True,
        )

    try:
        with create_pose_landmarker() as landmarker:
            if not capture.open(
                CAMERA_INDEX, CAMERA_BACKEND
            ):
                raise RuntimeError(
                    f"Cannot open camera {CAMERA_INDEX}."
                )

            for prop, value in (
                (
                    cv2.CAP_PROP_FRAME_WIDTH,
                    CAPTURE_WIDTH,
                ),
                (
                    cv2.CAP_PROP_FRAME_HEIGHT,
                    CAPTURE_HEIGHT,
                ),
                (
                    cv2.CAP_PROP_FPS,
                    CAPTURE_FPS,
                ),
            ):
                capture.set(prop, value)

            # 표시 크기를 고정해 클릭 위치와 영상 좌표를 일치시킵니다.
            cv2.namedWindow(
                name, cv2.WINDOW_AUTOSIZE
            )
            cv2.setMouseCallback(name, on_click)

            print(f"Left foot settings: {settings}")
            print(
                "RIGHT FOOT: not automatically evaluated; "
                "check it manually."
            )
            print("F: select floor | B: select footrest")
            print(
                "Click TWO points on the same support surface."
            )
            print(
                "I: confirm setup | O: overlay | "
                "R: delete reference | Q/ESC: exit"
            )
            print(
                "Loaded references always require "
                "setup confirmation."
            )

            started = time.perf_counter()
            next_analysis_at = started
            last_valid_at = started
            last_pose_timestamp = -1
            last_report = None
            shown = False

            while True:
                success, frame = capture.read()
                now = time.perf_counter()

                valid = (
                    success
                    and frame is not None
                    and frame.size > 0
                )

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

                    current_context = {
                        "camera_index": CAMERA_INDEX,
                        "camera_backend": CAMERA_BACKEND,
                        "capture_size": [width, height],
                        "analysis_size": [
                            ANALYSIS_WIDTH,
                            ANALYSIS_HEIGHT,
                        ],
                    }

                    if context is None:
                        context = current_context

                        try:
                            line = load_support_line(
                                path, context
                            )

                            if line is not None:
                                kind = line.kind
                                reference_state = "LOADED"

                                print(
                                    "Reference loaded. "
                                    "Check installation and press I."
                                )

                        except (
                            ValueError,
                            TypeError,
                            OSError,
                        ) as error:
                            reference_state = "INVALID"

                            print(
                                f"Reference unavailable: {error}"
                            )
                            print(
                                "Press F/B to select a new reference."
                            )

                    elif context != current_context:
                        raise RuntimeError(
                            "Image size changed. Restart "
                            "and select the line again."
                        )

                    analysis = cv2.resize(
                        frame,
                        (
                            ANALYSIS_WIDTH,
                            ANALYSIS_HEIGHT,
                        ),
                        interpolation=cv2.INTER_AREA,
                    )

                    last_valid_at = now

                else:
                    if frozen is not None:
                        frozen = None
                        selected.clear()
                        line = None
                        reference_state = "MISSING"

                    if now - last_valid_at >= 2.0:
                        confirmed = False

                key = cv2.waitKey(
                    1 if valid else 20
                ) & 0xFF

                if key in (
                    ord("q"), ord("Q"), 27
                ):
                    break

                if key in (ord("o"), ord("O")):
                    overlay = not overlay

                if key in (
                    ord("f"),
                    ord("F"),
                    ord("b"),
                    ord("B"),
                ) and valid:
                    kind = (
                        "FLOOR"
                        if key in (ord("f"), ord("F"))
                        else "FOOTREST"
                    )

                    confirmed = False
                    line = None
                    selected.clear()
                    frozen = analysis.copy()
                    reference_state = "SELECTING"
                    evaluator.reset()

                    print(
                        f"{kind}: frozen image. "
                        "Click TWO support points."
                    )

                if key in (ord("i"), ord("I")):
                    if (
                        valid
                        and frozen is None
                        and line is not None
                    ):
                        confirmed = not confirmed
                        evaluator.reset()

                        print(
                            f"Setup confirmed: {confirmed}"
                        )

                    else:
                        print(
                            "Select a valid reference "
                            "on a working camera first."
                        )

                if key in (ord("r"), ord("R")):
                    confirmed = False
                    line = None
                    frozen = None
                    selected.clear()
                    reference_state = "MISSING"
                    evaluator.reset()

                    if context is not None:
                        try:
                            save_support_line(
                                path, None, context
                            )

                            print(
                                "Saved reference deleted. "
                                "Press F or B."
                            )

                        except (
                            ValueError,
                            TypeError,
                            OSError,
                        ) as error:
                            print(
                                "Could not delete saved "
                                f"reference: {error}"
                            )

                if shown and cv2.getWindowProperty(
                    name, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break

                if now < next_analysis_at:
                    continue

                next_analysis_at = (
                    now + 1.0 / ANALYSIS_TARGET_FPS
                )

                landmarks = {}

                if not valid:
                    evaluator.reset()

                    result = FeetResult(
                        "UNKNOWN"
                        if now - last_valid_at >= 0.5
                        else "CHECKING",
                        "CAMERA_UNAVAILABLE",
                        "카메라 영상을 확인하세요.",
                    )

                elif frozen is not None:
                    evaluator.reset()

                    result = FeetResult(
                        "UNKNOWN",
                        "REFERENCE_SELECTION",
                        "같은 지지면의 두 기준점을 지정하세요.",
                    )

                else:
                    if confirmed and line is not None:
                        rgb = cv2.cvtColor(
                            analysis,
                            cv2.COLOR_BGR2RGB,
                        )

                        image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb,
                        )

                        timestamp_ms = max(
                            int((now - started) * 1000),
                            last_pose_timestamp + 1,
                        )

                        pose = landmarker.detect_for_video(
                            image, timestamp_ms
                        )

                        last_pose_timestamp = timestamp_ms

                        if pose.pose_landmarks:
                            raw = pose.pose_landmarks[0]

                            landmarks = {
                                index: Landmark2D(
                                    raw[index].x,
                                    raw[index].y,
                                    raw[index].visibility,
                                    raw[index].presence,
                                )
                                for index in evaluator.FOOT_IDS
                            }

                    result = evaluator.update(
                        landmarks,
                        line,
                        now,
                        installation_confirmed=confirmed,
                    )

                display = (
                    frozen.copy()
                    if frozen is not None
                    else analysis.copy()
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

                def pixel(point):
                    return (
                        round(
                            point[0] * ANALYSIS_WIDTH
                        ),
                        round(
                            point[1] * ANALYSIS_HEIGHT
                        ),
                    )

                if (
                    valid
                    and line is not None
                    and (overlay or not confirmed)
                ):
                    first = pixel(line.p1)
                    second = pixel(line.p2)

                    cv2.line(
                        display,
                        first,
                        second,
                        (0, 255, 255),
                        2,
                    )

                    for point in (first, second):
                        cv2.circle(
                            display,
                            point,
                            5,
                            (0, 255, 255),
                            2,
                        )

                if frozen is not None:
                    for point in selected:
                        cv2.circle(
                            display,
                            pixel(point),
                            5,
                            (0, 255, 255),
                            -1,
                        )

                elif overlay:
                    for index, x, y in result.points_xy:
                        status = result.left_status

                        color = (
                            (0, 255, 0)
                            if status == "PASS"
                            else (0, 0, 255)
                            if status == "FAIL"
                            else (140, 140, 140)
                        )

                        center = pixel((x, y))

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

                labels = (
                    f"LEFT_FOOT={result.status} | {result.reason}",
                    f"LEFT_POINTS={result.left_observed}/2",
                    "RIGHT_FOOT: manual check (not auto-evaluated)",
                    f"REFERENCE={reference_state} | {kind}",
                    "FROZEN: click TWO support points"
                    if frozen is not None
                    else (
                        f"setup="
                        f"{'CONFIRMED' if confirmed else 'PRESS I'}"
                        f" | overlay="
                        f"{'ON' if overlay else 'OFF'}"
                    ),
                    "F/B: select | I: confirm | O: overlay | "
                    "R: clear | Q: exit",
                )

                for index, text in enumerate(labels):
                    cv2.putText(
                        display,
                        text,
                        (8, 20 + index * 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 255),
                        1,
                    )

                cv2.imshow(name, display)
                shown = True

                report = (
                    reference_state,
                    result.status,
                    result.reason,
                    result.left_status,
                    result.left_observed,
                )

                if report != last_report:
                    print(
                        f"REFERENCE: {reference_state}/{kind} | "
                        f"LEFT_FOOT: {result.status}/{result.reason} | "
                        f"left={result.left_status}"
                        f"({result.left_observed}/2) | "
                        "right=NOT_AUTO_EVALUATED\n"
                        f"{result.message}",
                        flush=True,
                    )

                    last_report = report

        print("Model resources released.")

    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("Camera resources released.")


def main() -> int:
    import argparse
    import traceback

    parser = argparse.ArgumentParser(
        description=(
            "Left-foot check using a two-click support line."
        )
    )

    parser.add_argument(
        "--feet-tolerance-ratio",
        type=float,
        default=0.05,
    )

    args = parser.parse_args()

    try:
        run_camera_check(
            FeetSettings(
                tolerance_ratio=args.feet_tolerance_ratio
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