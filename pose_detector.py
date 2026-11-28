# pose_detector.py
"""Pose Landmarker 모델 검사 및 카메라 관절 검출 진단."""

import argparse
import hashlib
import math
from pathlib import Path
import sys
import time
import traceback

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from config import (
    ANALYSIS_HEIGHT,
    ANALYSIS_TARGET_FPS,
    ANALYSIS_WIDTH,
    CAMERA_BACKEND,
    CAMERA_INDEX,
    CAPTURE_FPS,
    CAPTURE_HEIGHT,
    CAPTURE_WIDTH,
    POSE_MODEL_PATH,
)


WINDOW_NAME = "BP Posture Assistant - Pose Check"

# 이번 진단 화면의 표시 기준입니다.
# 자세 판정 엔진의 설정은 이후 posture_settings.json에서 관리합니다.
DIAGNOSTIC_VISIBILITY_MIN = 0.60
DIAGNOSTIC_PRESENCE_MIN = 0.50

DISPLAY_IDS = tuple(range(11, 17)) + tuple(range(23, 33))

CONNECTIONS = (
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)

REPORT_JOINTS = {
    11: "left_shoulder",
    13: "left_elbow",
    15: "left_wrist",
    23: "left_hip",
    25: "left_knee",
    27: "left_ankle",
    29: "left_heel",
    31: "left_foot_index",
    30: "right_heel",
    32: "right_foot_index",
}


def create_pose_landmarker(
    model_path: Path | str = POSE_MODEL_PATH,
) -> vision.PoseLandmarker:
    """CPUで実行する単一人物用VIDEOモデルを生成します。"""
    path = Path(model_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Model file is empty: {path}")

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(
            model_asset_path=str(path),
            delegate=mp_python.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        output_segmentation_masks=False,
    )

    return vision.PoseLandmarker.create_from_options(options)


def run_model_check() -> None:
    print(f"MediaPipe: {mp.__version__}", flush=True)
    print(f"Model path: {POSE_MODEL_PATH}", flush=True)

    with create_pose_landmarker() as landmarker:
        print("MODEL LOAD PASSED", flush=True)

        with POSE_MODEL_PATH.open("rb") as model_file:
            digest = hashlib.file_digest(model_file, "sha256").hexdigest()

        print(f"Model bytes: {POSE_MODEL_PATH.stat().st_size}", flush=True)
        print(f"Model SHA256: {digest}", flush=True)

        rgb_frame = np.zeros(
            (ANALYSIS_HEIGHT, ANALYSIS_WIDTH, 3),
            dtype=np.uint8,
        )
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        for timestamp_ms in (0, 67):
            result = landmarker.detect_for_video(image, timestamp_ms)
            print(
                f"timestamp_ms={timestamp_ms}, "
                f"detected_poses={len(result.pose_landmarks)}",
                flush=True,
            )

        print("VIDEO INFERENCE CHECK PASSED", flush=True)

    print("Model resources released.", flush=True)


def landmark_scores(landmark) -> tuple[float, float]:
    visibility = (
        float(landmark.visibility)
        if landmark.visibility is not None
        else float("nan")
    )
    presence = (
        float(landmark.presence)
        if landmark.presence is not None
        else float("nan")
    )
    return visibility, presence


def meets_display_confidence(landmark) -> bool:
    visibility, presence = landmark_scores(landmark)
    return (
        DIAGNOSTIC_VISIBILITY_MIN <= visibility <= 1.0
        and DIAGNOSTIC_PRESENCE_MIN <= presence <= 1.0
    )


def draw_pose(frame: np.ndarray, landmarks) -> None:
    """동일 프레임의 진단용 관절 점과 연결선을 표시합니다."""
    height, width = frame.shape[:2]
    points = {}

    for index in DISPLAY_IDS:
        landmark = landmarks[index]

        if not (
            math.isfinite(landmark.x)
            and math.isfinite(landmark.y)
            and 0.0 <= landmark.x < 1.0
            and 0.0 <= landmark.y < 1.0
        ):
            continue

        points[index] = (
            int(landmark.x * width),
            int(landmark.y * height),
        )

    for start, end in CONNECTIONS:
        if (
            start in points
            and end in points
            and meets_display_confidence(landmarks[start])
            and meets_display_confidence(landmarks[end])
        ):
            cv2.line(
                frame, points[start], points[end],
                (180, 180, 180), 2, cv2.LINE_AA,
            )

    for index, point in points.items():
        # 홀수: 왼쪽, 짝수: 오른쪽인 해당 신체 관절 범위입니다.
        color = (255, 255, 0) if index % 2 else (255, 0, 255)

        if not meets_display_confidence(landmarks[index]):
            color = (120, 120, 120)

        cv2.circle(frame, point, 6, color, -1, cv2.LINE_AA)
        cv2.putText(
            frame, str(index), (point[0] + 8, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
        )


def run_camera_check() -> None:
    capture = cv2.VideoCapture()
    overlay_enabled = False
    window_shown = False

    try:
        with create_pose_landmarker() as landmarker:
            if not capture.open(CAMERA_INDEX, CAMERA_BACKEND):
                raise RuntimeError(
                    f"Cannot open camera index {CAMERA_INDEX}."
                )

            for property_id, value in (
                (cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH),
                (cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT),
                (cv2.CAP_PROP_FPS, CAPTURE_FPS),
            ):
                capture.set(property_id, value)

            print(f"Camera index: {CAMERA_INDEX}", flush=True)
            print(f"Backend: {capture.getBackendName()}", flush=True)
            print(
                f"Analysis size: {ANALYSIS_WIDTH} x {ANALYSIS_HEIGHT}",
                flush=True,
            )
            print("O: overlay ON/OFF | Q or ESC: exit", flush=True)

            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, 960, 540)

            started_at = time.perf_counter()
            next_analysis_at = started_at
            report_started_at = started_at
            report_count = 0
            last_timestamp_ms = -1
            first_frame = True

            while True:
                success, frame = capture.read()
                captured_at = time.perf_counter()

                if not success or frame is None or frame.size == 0:
                    raise RuntimeError(
                        "Camera frame read failed during pose check."
                    )

                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break

                if key in (ord("o"), ord("O")):
                    overlay_enabled = not overlay_enabled
                    print(f"Overlay: {overlay_enabled}", flush=True)

                if window_shown:
                    visible = cv2.getWindowProperty(
                        WINDOW_NAME, cv2.WND_PROP_VISIBLE
                    )
                    if visible < 1:
                        break

                if captured_at < next_analysis_at:
                    continue

                next_analysis_at = (
                    captured_at + 1.0 / ANALYSIS_TARGET_FPS
                )

                height, width = frame.shape[:2]

                if first_frame:
                    print(
                        f"Actual frame size: {width} x {height}",
                        flush=True,
                    )
                    first_frame = False

                if width * ANALYSIS_HEIGHT != height * ANALYSIS_WIDTH:
                    raise RuntimeError(
                        "Capture and analysis aspect ratios differ. "
                        f"Capture={width}x{height}, "
                        f"analysis={ANALYSIS_WIDTH}x{ANALYSIS_HEIGHT}"
                    )

                analysis_bgr = cv2.resize(
                    frame,
                    (ANALYSIS_WIDTH, ANALYSIS_HEIGHT),
                    interpolation=cv2.INTER_AREA,
                )
                analysis_rgb = cv2.cvtColor(
                    analysis_bgr, cv2.COLOR_BGR2RGB
                )
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=analysis_rgb,
                )

                timestamp_ms = max(
                    int((captured_at - started_at) * 1000),
                    last_timestamp_ms + 1,
                )

                inference_started_at = time.perf_counter()
                result = landmarker.detect_for_video(
                    image, timestamp_ms
                )
                inference_ms = (
                    time.perf_counter() - inference_started_at
                ) * 1000
                last_timestamp_ms = timestamp_ms

                pose_count = len(result.pose_landmarks)
                display = frame.copy()

                if overlay_enabled and pose_count > 0:
                    draw_pose(display, result.pose_landmarks[0])

                cv2.putText(
                    display,
                    f"poses={pose_count} | "
                    f"overlay={'ON' if overlay_enabled else 'OFF'} | "
                    f"inference={inference_ms:.1f}ms",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2, cv2.LINE_AA,
                )

                cv2.imshow(WINDOW_NAME, display)
                window_shown = True

                report_count += 1
                finished_at = time.perf_counter()
                report_elapsed = finished_at - report_started_at

                if report_elapsed >= 2.0:
                    print(
                        f"\nAnalysis FPS: "
                        f"{report_count / report_elapsed:.1f} | "
                        f"Inference: {inference_ms:.1f} ms | "
                        f"Poses: {pose_count}",
                        flush=True,
                    )

                    if pose_count > 0:
                        landmarks = result.pose_landmarks[0]
                        print(
                            f"Landmark count: {len(landmarks)}",
                            flush=True,
                        )

                        for index, name in REPORT_JOINTS.items():
                            visibility, presence = landmark_scores(
                                landmarks[index]
                            )
                            print(
                                f"  {index:02d} {name}: "
                                f"visibility={visibility:.2f}, "
                                f"presence={presence:.2f}",
                                flush=True,
                            )

                    report_count = 0
                    report_started_at = finished_at

        print("Model resources released.", flush=True)

    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("Camera resources released.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check the pose model or camera pose detection."
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Run camera pose detection instead of the model smoke check.",
    )
    args = parser.parse_args()

    try:
        if args.camera:
            run_camera_check()
        else:
            run_model_check()

        return 0

    except KeyboardInterrupt:
        print("\nStopped from terminal.", flush=True)
        return 0

    except Exception:
        print("POSE CHECK FAILED", file=sys.stderr, flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())