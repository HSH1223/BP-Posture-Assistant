# camera.py
"""config.py의 설정을 사용하는 카메라 연결 확인용 미리보기."""

import argparse
import sys
import time

import cv2

from config import (
    CAMERA_BACKEND,
    CAMERA_INDEX,
    CAPTURE_FPS,
    CAPTURE_HEIGHT,
    CAPTURE_WIDTH,
    VIDEO_STALL_TIMEOUT_SEC,
)


WINDOW_NAME = "BP Posture Assistant - Camera Check"


def run_preview(camera_index: int) -> int:
    capture = cv2.VideoCapture()
    frame_count = 0

    try:
        print(f"OpenCV: {cv2.__version__}", flush=True)
        print(f"Opening camera index: {camera_index}", flush=True)

        if not capture.open(camera_index, CAMERA_BACKEND):
            raise RuntimeError(
                f"Cannot open camera index {camera_index} "
                f"with backend ID {CAMERA_BACKEND}."
            )

        print(f"Backend: {capture.getBackendName()}", flush=True)

        requests = (
            ("width", cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH),
            ("height", cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT),
            ("fps", cv2.CAP_PROP_FPS, CAPTURE_FPS),
        )

        for name, property_id, value in requests:
            accepted = capture.set(property_id, value)
            print(
                f"Request {name}={value}: set() returned {accepted}",
                flush=True,
            )

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 960, 540)

        print("Press Q or ESC in the video window to exit.", flush=True)

        last_valid_frame_at = time.perf_counter()
        fps_window_started_at = last_valid_frame_at
        fps_window_frames = 0

        while True:
            success, frame = capture.read()
            now = time.perf_counter()

            if not success or frame is None or frame.size == 0:
                missing_duration = now - last_valid_frame_at

                if missing_duration >= VIDEO_STALL_TIMEOUT_SEC:
                    raise RuntimeError(
                        "No valid frame received for "
                        f"{missing_duration:.1f} seconds."
                    )

                key = cv2.waitKey(10) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break

                if frame_count > 0:
                    visible = cv2.getWindowProperty(
                        WINDOW_NAME, cv2.WND_PROP_VISIBLE
                    )
                    if visible < 1:
                        break

                time.sleep(0.01)
                continue

            last_valid_frame_at = now
            frame_count += 1
            height, width = frame.shape[:2]

            if frame_count == 1:
                print(f"Actual frame size: {width} x {height}", flush=True)
                print(
                    "Driver-reported FPS: "
                    f"{capture.get(cv2.CAP_PROP_FPS):.2f}",
                    flush=True,
                )
                print(
                    "Camera opened. Confirm this is the phone camera.",
                    flush=True,
                )

                # 초기 연결 시간은 FPS 계산에서 제외합니다.
                fps_window_started_at = now
                fps_window_frames = 0
            else:
                fps_window_frames += 1

            elapsed = now - fps_window_started_at

            if elapsed >= 2.0:
                read_fps = fps_window_frames / elapsed
                print(
                    f"Read FPS: {read_fps:.1f} | "
                    f"Size: {width} x {height} | "
                    f"Total frames: {frame_count}",
                    flush=True,
                )
                fps_window_started_at = now
                fps_window_frames = 0

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            visible = cv2.getWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_VISIBLE
            )
            if visible < 1:
                break

        print(f"Preview finished. Total frames: {frame_count}", flush=True)
        return 0

    except KeyboardInterrupt:
        print("\nStopped from terminal.", flush=True)
        return 0

    except (RuntimeError, cv2.error) as error:
        print(f"CAMERA CHECK FAILED: {error}", file=sys.stderr, flush=True)
        return 1

    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("Camera resources released.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Preview a camera using settings from config.py."
    )
    parser.add_argument(
        "--index",
        type=int,
        default=CAMERA_INDEX,
        help=f"Diagnostic override. Default: {CAMERA_INDEX}.",
    )
    args = parser.parse_args()

    if args.index < 0:
        parser.error("--index must be 0 or greater.")

    return run_preview(args.index)


if __name__ == "__main__":
    raise SystemExit(main())