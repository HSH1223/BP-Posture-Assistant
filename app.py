"""자동 3개 평가 기반 READY와 안내 전용 자세 항목을 제공하는 평가 루프."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import math
import sqlite3
import time
import traceback

from posture_evaluator import HeightEvaluator, HeightSettings, HeightResult, Landmark2D
from trunk_evaluator import TrunkEvaluator, TrunkSettings, TrunkResult
from feet_evaluator import FeetEvaluator, FeetSettings, FeetResult
from calibration import (
    SupportLine, load_support_line, save_support_line,
    load_cuff_point, save_cuff_point,
)
from session_controller import (
    GENERAL_GUIDANCE, POSTURE_GUIDANCE, READINESS_POLICY,
    SessionController, SessionSettings,
)
from motion_evaluator import MotionEvaluator, MotionSettings
from database import SessionLogger
from camera_health import CameraHealth, CameraHealthResult


PREVIEW_WIDTH = 960
PREVIEW_HEIGHT = 540
DEFAULT_TRUNK_LIMIT_DEG = 10.0


def automatic_status(
    height, trunk, feet, *, installation_confirmed,
    frame_available=True, reference_available=True, selecting_reference=False,
    cuff_reference_available=True,
):
    """세 자동 평가 항목을 집계합니다. 안내 항목의 실제 이행은 확인하지 않습니다."""
    if (
        not installation_confirmed or not frame_available
        or not reference_available or not cuff_reference_available
        or selecting_reference or feet is None
        or getattr(feet, "evaluation_scope", None) != "LEFT_FOOT_ONLY"
    ):
        return "UNKNOWN"
    statuses = (height.status, trunk.status, feet.status)
    if any(status not in ("PASS", "FAIL", "UNKNOWN", "CHECKING") for status in statuses):
        return "UNKNOWN"
    for status in ("FAIL", "UNKNOWN", "CHECKING"):
        if status in statuses:
            return status
    return "PASS"


def select_guidance(
    height: HeightResult,
    trunk: TrunkResult,
    installation_confirmed: bool,
    feet: FeetResult | None = None,
    *,
    frame_available: bool = True,
    reference_available: bool = True,
    selecting_reference: bool = False,
    cuff_reference_available: bool = True,
    selection_mode: str | None = None,
) -> str:
    if not frame_available:
        return "카메라 영상을 확인하세요."
    if selecting_reference:
        if selection_mode == "CUFF":
            return "정지 영상에서 커프 중심점을 한 번 클릭하세요."
        return "정지 영상에서 같은 지지면의 두 기준점을 지정하세요."
    if not cuff_reference_available:
        return "C 키로 커프 중심점을 먼저 지정하세요."
    if not reference_available:
        return "바닥 또는 발받침의 기준선을 먼저 지정하세요."
    if not installation_confirmed:
        return "카메라와 기준선의 설치 상태를 확인하세요."
    if feet is None or getattr(feet, "evaluation_scope", None) != "LEFT_FOOT_ONLY":
        return "발 위치 자동 평가 연결을 확인하세요."

    # 상체가 안정되기 전에는 의자 높이 조절 안내를 내보내지 않습니다.
    if trunk.status != "PASS":
        return trunk.message
    if height.status == "FAIL":
        message = "의자 조절 전에는 커프에서 팔을 빼주세요. " + height.message
        if feet.status == "FAIL":
            message += (
                " 발 지지도 함께 맞춰야 합니다. 발받침을 사용하고, "
                "높이와 발 지지를 함께 맞출 수 없으면 도움을 요청하세요."
            )
        else:
            message += " 조절 후 발이 지지면에 닿는지도 확인하세요."
        return message
    if feet.status == "FAIL":
        return feet.message.replace("왼발", "발").replace("오른발", "발")
    if height.status != "PASS":
        return height.message
    if feet.status != "PASS":
        return feet.message.replace("왼발", "발").replace("오른발", "발")
    return (
        "영상상 상체 자세·커프–심장 높이·발 위치가 자동 평가 기준 범위 안입니다. "
        "등·팔·발 지지와 팔 삽입 등 자세 안내도 따라주세요."
    )



def measurement_status(height, trunk, feet, motion, *, installation_confirmed, **conditions):
    static = automatic_status(
        height, trunk, feet, installation_confirmed=installation_confirmed, **conditions,
    )
    if (
        not installation_confirmed or not conditions.get("frame_available", True)
        or not conditions.get("reference_available", True)
        or not conditions.get("cuff_reference_available", True)
        or conditions.get("selecting_reference", False)
    ):
        return "UNKNOWN"
    statuses = (static, motion.status)
    if any(value not in ("PASS", "FAIL", "UNKNOWN", "CHECKING") for value in statuses):
        return "UNKNOWN"
    for value in ("FAIL", "UNKNOWN", "CHECKING"):
        if value in statuses:
            return value
    return "PASS"


def select_measurement_guidance(
    height, trunk, feet, motion, *,
    frame_available=True, installation_confirmed=True,
):
    if not frame_available or not installation_confirmed:
        return (
            "자동 자세 확인을 할 수 없습니다. 혈압계의 안내를 따라주세요. "
            "종료 후 촬영 조건을 다시 확인해주세요."
        )
    checks = (
        ("커프–심장 높이", height), ("상체 자세", trunk),
        ("발 위치", feet), ("신체 움직임", motion),
    )
    failed = [label for label, value in checks if value.status == "FAIL"]
    if failed:
        return (
            ", ".join(failed) + " 오류가 감지되었습니다. "
            "측정 중 급하게 자세나 커프를 바꾸지 말고 혈압계의 안내를 따라주세요. "
            "종료 후 자세를 다시 확인해주세요."
        )
    if any(value.status == "UNKNOWN" for _, value in checks):
        return "일부 자세 항목을 확인할 수 없습니다. 혈압계의 안내를 따라주세요."
    if any(value.status == "CHECKING" for _, value in checks):
        return "자세 상태를 확인하고 있습니다. 측정이 끝날 때까지 움직이거나 말하지 마세요."
    return "측정이 끝날 때까지 움직이거나 말하지 마세요."


def draw_patient_guide(image, height_result, trunk_result, feet_result, *,
                       cuff_point=None, support_line=None):
    """환자용 영상 가이드. 전체 관절·좌표·숫자는 표시하지 않습니다."""
    import cv2

    height, width = image.shape[:2]

    def pixel(point):
        if point is None:
            return None
        try:
            if len(point) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in point):
                return None
            return round(point[0] * (width - 1)), round(point[1] * (height - 1))
        except (TypeError, ValueError, OverflowError):
            return None

    def color(status):
        return {"PASS": (80, 200, 80), "FAIL": (60, 60, 230)}.get(status, (170, 170, 170))

    if support_line is not None:
        first, second = pixel(support_line.p1), pixel(support_line.p2)
        if first is not None and second is not None:
            cv2.line(image, first, second, (210, 210, 210), 2)
    cuff = pixel(cuff_point)
    if cuff is not None:
        cv2.line(image, (0, cuff[1]), (width - 1, cuff[1]), (0, 180, 255), 2)
        cv2.circle(image, cuff, 6, (0, 180, 255), 2)
    shoulder = pixel(getattr(trunk_result, "shoulder_xy", None))
    hip = pixel(getattr(trunk_result, "hip_xy", None))
    if shoulder is not None and hip is not None:
        # 어깨–엉덩이 선과 엉덩이를 지나는 영상 수직 기준을 비교합니다.
        for y in range(min(shoulder[1], hip[1]), max(shoulder[1], hip[1]), 10):
            cv2.line(image, (hip[0], y), (hip[0], min(y + 5, max(shoulder[1], hip[1]))),
                     (220, 220, 220), 1)
        body_color = color(trunk_result.status)
        cv2.line(image, shoulder, hip, body_color, 3)
        cv2.circle(image, shoulder, 4, body_color, -1)
        cv2.circle(image, hip, 4, body_color, -1)
    foot_points = []
    for _, x, y in getattr(feet_result, "points_xy", ()):
        point = pixel((x, y))
        if point is not None:
            foot_points.append(point)
    foot_color = color(feet_result.status)
    if len(foot_points) == 2:
        cv2.line(image, foot_points[0], foot_points[1], foot_color, 3)
    for point in foot_points:
        cv2.circle(image, point, 5, foot_color, -1)
    # 추정점이 몸통 선이나 수직 기준에 가려지지 않게 마지막에 표시합니다.
    heart = pixel(getattr(height_result, "heart_xy", None))
    if heart is not None:
        cv2.circle(image, heart, 6, (255, 150, 0), -1)


def run_camera_check(
    settings: HeightSettings,
    trunk_settings: TrunkSettings | None = None,
    feet_settings: FeetSettings | None = None,
    session_settings: SessionSettings | None = None,
    motion_settings: MotionSettings | None = None,
    *, source_mode: str = "CAMERA", ui=None, camera_health_settings=None,
    settings_metadata=None, reload_settings=None,
) -> None:
    import cv2
    import numpy as np
    if source_mode not in ("CAMERA", "SIMULATION"):
        raise ValueError("Invalid source mode.")

    from config import (
        ANALYSIS_HEIGHT, ANALYSIS_TARGET_FPS, ANALYSIS_WIDTH,
        CAMERA_BACKEND, CAMERA_INDEX, CAPTURE_FPS,
        CAPTURE_HEIGHT, CAPTURE_WIDTH, SETTINGS_DIR,
        VIDEO_STALL_TIMEOUT_SEC, DATA_DIR,
    )
    if source_mode == "CAMERA":
        import mediapipe as mp
        from pose_detector import create_pose_landmarker, draw_pose
        simulation = None
        capture = cv2.VideoCapture()
    else:
        from simulation import SimulationSource, SCENARIO_KEYS, draw_simulation_pose
        simulation = SimulationSource(CAPTURE_WIDTH, CAPTURE_HEIGHT, settings.heart_alpha)
        capture = simulation
        draw_pose = draw_simulation_pose

    height_evaluator = HeightEvaluator(settings)
    trunk_evaluator = TrunkEvaluator(
        trunk_settings if trunk_settings is not None
        else TrunkSettings(limit_deg=DEFAULT_TRUNK_LIMIT_DEG)
    )
    feet_evaluator = FeetEvaluator(feet_settings)
    if feet_evaluator.FOOT_IDS != (29, 31):
        raise RuntimeError("Update feet_evaluator.py to the LEFT_FOOT_ONLY version.")
    controller = SessionController(session_settings)
    motion_evaluator = MotionEvaluator(motion_settings)
    camera_health = CameraHealth(camera_health_settings)
    pending_actions = []
    completed_motion = None
    completed_static = None
    path = Path(SETTINGS_DIR) / "posture_settings.json"
    window = f"BP - {source_mode} Posture Check"
    overlay = ui is not None and not ui.setup_only
    installation_confirmed = False
    support_line = None
    camera_context = None
    reference_state = "MISSING"
    cuff_point = None
    cuff_state = "MISSING"
    selection_mode = None
    support_kind = "FLOOR"
    frozen = None
    selected = []
    selection_revision = 0
    shown = False
    logger = None
    logging_error = False
    exit_reason = "PROGRAM_EXIT"

    def calibration_snapshot():
        return {
            "method": "MANUAL_IMAGE_REFERENCE_V1" if simulation is None else "SYNTHETIC_REFERENCE_V1",
            "camera": camera_context,
            "cuff_point": cuff_point,
            "support_line": asdict(support_line) if support_line is not None else None,
        }

    def configuration_snapshot():
        return {
            "app_version": "2.1-prototype-unified-guide-3",
            "readiness_policy": READINESS_POLICY,
            "manual_confirmation_required": False,
            "posture_guidance": list(POSTURE_GUIDANCE),
            "configuration": dict(settings_metadata or {"origin": "PROGRAMMATIC"}),
            "input_kind": "CAMERA_MEDIAPIPE" if simulation is None else "SYNTHETIC_LANDMARKS",
            "camera_health": asdict(camera_health.settings),
            "camera_health_enabled": simulation is None,
            "height_method": "IMAGE_2D_APPROXIMATION", "foot_scope": "LEFT_FOOT_ONLY",
            "height": asdict(height_evaluator.settings), "trunk": asdict(trunk_evaluator.settings),
            "feet": asdict(feet_evaluator.settings), "motion": asdict(motion_evaluator.settings),
            "session": asdict(controller.settings),
            "camera": {
                "index": CAMERA_INDEX if simulation is None else None,
                "backend": CAMERA_BACKEND if simulation is None else None,
                "capture_requested": [CAPTURE_WIDTH, CAPTURE_HEIGHT, CAPTURE_FPS],
                "analysis": [ANALYSIS_WIDTH, ANALYSIS_HEIGHT, ANALYSIS_TARGET_FPS],
                "stall_timeout_sec": VIDEO_STALL_TIMEOUT_SEC,
            },
        }

    def log_failure(error):
        nonlocal logging_error
        logging_error = True
        print(f"DB ERROR: recording unavailable: {error}", flush=True)

    def reset_evaluators():
        height_evaluator.reset()
        trunk_evaluator.reset()
        feet_evaluator.reset()

    def reset_session(now, source):
        controller.reset(now, source)
        pending_actions.clear()
        if ui is not None:
            ui.reset_commands()


    def load_references():
        nonlocal support_line, reference_state, support_kind, cuff_point, cuff_state
        if simulation is not None:
            support_line, cuff_point = simulation.support_line, simulation.cuff_point
            reference_state = cuff_state = "SYNTHETIC"
            support_kind = "FLOOR"
            print("SIMULATION: synthetic references loaded; no camera settings were read or saved. Press I.")
            return
        try:
            support_line = load_support_line(path, camera_context)
            reference_state = "LOADED" if support_line is not None else "MISSING"
            if support_line is not None:
                support_kind = support_line.kind
        except (ValueError, TypeError, OSError) as error:
            support_line = None
            reference_state = "INVALID"
            print(f"Support reference unavailable: {error}")
        try:
            cuff_point = load_cuff_point(path, camera_context)
            cuff_state = "LOADED" if cuff_point is not None else "MISSING"
        except (ValueError, TypeError, OSError) as error:
            cuff_point = None
            cuff_state = "INVALID"
            print(f"Cuff reference unavailable: {error}")
        print(f"References: cuff={cuff_state}, support={reference_state}. Check setup and press I.")

    def print_posture_guidance():
        print("Posture guidance only; no manual confirmation is collected.")
        for text in POSTURE_GUIDANCE:
            print("  " + text)
        print("  " + GENERAL_GUIDANCE)

    def on_click(event, x, y, flags, parameter):
        nonlocal support_line, frozen, installation_confirmed, reference_state
        nonlocal cuff_point, cuff_state, selection_mode
        if simulation is not None or controller.state in ("MEASURING", "COMPLETED"):
            return
        if event != cv2.EVENT_LBUTTONDOWN or frozen is None:
            return
        if not (0 <= x < PREVIEW_WIDTH and 0 <= y < PREVIEW_HEIGHT):
            return
        point = (x / PREVIEW_WIDTH, y / PREVIEW_HEIGHT)
        mode = selection_mode
        try:
            if mode == "CUFF":
                save_cuff_point(path, point, camera_context)
                cuff_point = point
                cuff_state = "SAVED"
            elif mode == "SUPPORT":
                if not selected:
                    selected.append(point)
                    return
                candidate = SupportLine(selected[0], point, support_kind)
                save_support_line(path, candidate, camera_context)
                support_line = candidate
                reference_state = "SAVED"
            else:
                return
        except (ValueError, TypeError, OSError) as error:
            print(f"Reference not saved: {error}", flush=True)
            if ui is not None:
                ui.notice(f"기준점을 저장하지 못했습니다: {error}")
            return
        installation_confirmed = False
        frozen = None
        selection_mode = None
        selected.clear()
        reset_evaluators()
        reset_session(now, mode + "_REFERENCE_CHANGED")
        if ui is not None:
            ui.notice("기준점을 저장했습니다.")
        print(f"{mode} reference saved: {path}. Check setup and press I.", flush=True)

    try:
        logger = None if ui is not None and ui.setup_only else SessionLogger(
            DATA_DIR, source_mode,
            configuration_snapshot(),
            time.perf_counter(),
        )
        if logger is not None:
            print(f"DB: {logger.path} | SESSION_ID: {logger.session_id}")
        with (create_pose_landmarker() if simulation is None else nullcontext()) as landmarker:
            if not capture.open(CAMERA_INDEX, CAMERA_BACKEND):
                raise RuntimeError(f"Cannot open camera {CAMERA_INDEX}.")
            for prop, value in (
                (cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH),
                (cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT),
                (cv2.CAP_PROP_FPS, CAPTURE_FPS),
            ):
                capture.set(prop, value)
            # 표시 영상 자체를 960×540으로 만들어 클릭 좌표를 일치시킵니다.
            if ui is None:
                cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
                cv2.setMouseCallback(window, on_click)
            print(f"Height settings: {settings}")
            print(f"Trunk settings: {trunk_evaluator.settings}")
            print(f"Left-foot settings: {feet_evaluator.settings}")
            if simulation is None:
                print("C: select cuff center | F: select floor | B: select footrest | I: confirm installation")
            else:
                print("SIMULATION: I confirms the virtual setup; C/F/B select scenarios.")
            print("O: overlay | R: reset installation (keep both references) | Q/ESC: exit")
            print(f"READY hold: {controller.settings.ready_sec:g} seconds after the three automatic checks pass.")
            print_posture_guidance()
            print(f"Motion settings: {motion_evaluator.settings}")
            print("S: user confirms START from READY | E: user confirms END | N: new session after COMPLETED")
            print("No start/stop command is sent to the blood-pressure device.")
            if simulation is not None:
                print("SIMULATION ONLY: synthetic coordinates are evaluated by the existing evaluators.")
                print("G normal | U heart low | D heart high | T trunk tilt | F foot lifted | M movement")
                print("P pose missing | L low confidence | C cuff missing | B floor missing | X signal loss | V setup changed")
                print("I setup | S start | E end | N new session | O overlay | R reset | Q exit")
            started = time.perf_counter()
            next_analysis_at = started
            last_valid_at = started
            last_pose_timestamp = -1
            last_report_key = None
            last_report_at = -float("inf")
            last_camera_problem = None

            while True:
                success, frame = capture.read()
                now = time.perf_counter()
                health = (
                    camera_health.update(frame, now, read_ok=success)
                    if simulation is None else CameraHealthResult(success, "AVAILABLE" if success else "SIGNAL_LOST")
                )
                frame_valid = health.available
                analysis = None
                camera_problem = None if frame_valid else health.reason
                if frame_valid:
                    raw_height, raw_width = frame.shape[:2]
                    if raw_width * ANALYSIS_HEIGHT != raw_height * ANALYSIS_WIDTH:
                        frame_valid = False
                        camera_problem = "CAPTURE_ASPECT_MISMATCH"
                    elif (
                        camera_context is not None
                        and camera_context["capture_size"] != [raw_width, raw_height]
                        and controller.state in ("MEASURING", "COMPLETED")
                    ):
                        frame_valid = False
                        camera_problem = "CAPTURE_SIZE_CHANGED"
                if camera_problem in ("CAPTURE_ASPECT_MISMATCH", "CAPTURE_SIZE_CHANGED"):
                    if camera_problem != last_camera_problem:
                        print(f"Camera geometry unavailable: {camera_problem}")
                    installation_confirmed = False
                    reset_evaluators()
                    motion_evaluator.reset()
                    if controller.state not in ("MEASURING", "COMPLETED"):
                        reset_session(now, "CAMERA_GEOMETRY_CHANGED")
                elif camera_problem is not None and camera_problem != last_camera_problem:
                    print(f"Camera image unavailable: {camera_problem}")
                elif camera_problem is None and last_camera_problem is not None:
                    print("Camera image recovered. Check installation confirmation before the next session.")
                last_camera_problem = camera_problem
                if frame_valid:
                    height, width = frame.shape[:2]
                    if width * ANALYSIS_HEIGHT != height * ANALYSIS_WIDTH:
                        raise RuntimeError("Capture/analysis aspect mismatch.")
                    current_context = {
                        "camera_index": CAMERA_INDEX if simulation is None else 0,
                        "camera_backend": CAMERA_BACKEND if simulation is None else 0,
                        "capture_size": [width, height],
                        "analysis_size": [ANALYSIS_WIDTH, ANALYSIS_HEIGHT],
                    }
                    if camera_context is None:
                        camera_context = current_context
                        load_references()
                    elif camera_context != current_context:
                        camera_context = current_context
                        installation_confirmed = False
                        frozen = None
                        selection_mode = None
                        selected.clear()
                        reset_evaluators()
                        motion_evaluator.reset()
                        camera_health.reset()
                        reset_session(now, "CAMERA_CONTEXT_CHANGED")
                        load_references()
                    analysis = cv2.resize(
                        frame, (ANALYSIS_WIDTH, ANALYSIS_HEIGHT),
                        interpolation=cv2.INTER_AREA,
                    )
                    last_valid_at = now
                else:
                    if frozen is not None:
                        if selection_mode == "CUFF":
                            cuff_point = None
                            cuff_state = "MISSING"
                        else:
                            support_line = None
                            reference_state = "MISSING"
                        frozen = None
                        selection_mode = None
                        selected.clear()
                    if installation_confirmed and now - last_valid_at >= VIDEO_STALL_TIMEOUT_SEC:
                        installation_confirmed = False
                        reset_evaluators()
                        motion_evaluator.reset()
                        if controller.state not in ("MEASURING", "COMPLETED"):
                            reset_session(now, "CAMERA_LOSS")
                        print("Camera signal lost or unusable. Check installation and press I after recovery.")

                preview_delay = max(1, round(1000 / CAPTURE_FPS)) if simulation is not None else 1
                if ui is None:
                    key = cv2.waitKey(preview_delay if frame_valid else 20) & 0xFF
                else:
                    key = ui.poll(
                        delay_ms=preview_delay if frame_valid else 20,
                        selection_token=selection_revision if frozen is not None else None,
                        click_callback=lambda x, y: on_click(cv2.EVENT_LBUTTONDOWN, x, y, 0, None),
                        can_confirm=(frame_valid and frozen is None and support_line is not None
                                     and cuff_point is not None and (simulation is None or
                                     (simulation.sample.installation_valid and simulation.sample.cuff_available
                                      and simulation.sample.floor_available))),
                        simulation=simulation, timestamp_sec=now,
                    )
                    if ui.consume_resample():
                        continue
                if key in (ord("q"), ord("Q"), 27):
                    break
                if simulation is not None and chr(key).lower() in SCENARIO_KEYS:
                    if controller.state == "COMPLETED":
                        print("Scenario changes are locked. Use N for a new session.")
                    else:
                        scenario = SCENARIO_KEYS[chr(key).lower()]
                        simulation.select(scenario, now)
                        print(f"SIMULATION_SCENARIO: {scenario}")
                        if scenario == "INSTALLATION_CHANGED":
                            installation_confirmed = False
                            reset_evaluators()
                            motion_evaluator.reset()
                            if controller.state != "MEASURING":
                                reset_session(now, "SIMULATED_INSTALLATION_CHANGED")
                    continue
                if key in (ord("o"), ord("O")):
                    overlay = not overlay
                if key in (ord("s"), ord("S")):
                    pending_actions.append("START")
                if key in (ord("e"), ord("E")):
                    pending_actions.append("END")
                if key in (ord("n"), ord("N")):
                    pending_actions.append("NEW")
                setup_key = (
                    key in (ord("c"), ord("C"), ord("f"), ord("F"),
                            ord("b"), ord("B"), ord("i"), ord("I"), ord("r"), ord("R"))
                )
                if controller.state in ("MEASURING", "COMPLETED") and setup_key:
                    print("Setup changes are locked. Confirm END, then use N for a new session.")
                    key = 255
                if key in (ord("c"), ord("C"), ord("f"), ord("F"), ord("b"), ord("B")) and frame_valid:
                    selection_revision += 1
                    if ui is not None:
                        ui.notice("")
                    if frozen is not None:
                        load_references()
                    if key in (ord("c"), ord("C")):
                        selection_mode = "CUFF"
                        cuff_point = None
                        cuff_state = "SELECTING"
                        print("CUFF: frozen image. Click the cuff center ONCE.")
                    else:
                        selection_mode = "SUPPORT"
                        support_kind = "FLOOR" if key in (ord("f"), ord("F")) else "FOOTREST"
                        support_line = None
                        reference_state = "SELECTING"
                        print(f"{support_kind}: frozen image. Click TWO support points.")
                    installation_confirmed = False
                    frozen = analysis.copy()
                    selected.clear()
                    reset_evaluators()
                    reset_session(now, "REFERENCE_SELECTION")
                if key in (ord("i"), ord("I")):
                    simulated_setup_valid = simulation is None or (
                        simulation.sample.installation_valid
                        and simulation.sample.cuff_available and simulation.sample.floor_available
                    )
                    if frame_valid and frozen is None and support_line is not None and cuff_point is not None and simulated_setup_valid:
                        installation_confirmed = not installation_confirmed
                        reset_evaluators()
                        reset_session(now, "INSTALLATION_CHANGED")
                        print(f"Setup confirmed: {installation_confirmed}")
                    else:
                        print("Select cuff center (C) and support line (F/B) on a working camera first.")
                if key in (ord("r"), ord("R")):
                    installation_confirmed = False
                    if frozen is not None:
                        load_references()
                    frozen = None
                    selection_mode = None
                    selected.clear()
                    reset_evaluators()
                    reset_session(now, "INSTALLATION_RESET")
                    print("Installation reset. Both saved references retained. Check setup and press I.")
                if ui is None and shown and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if now < next_analysis_at:
                    continue
                next_analysis_at = now + 1.0 / ANALYSIS_TARGET_FPS

                selecting = frozen is not None
                landmarks = None
                shoulder = hip = cuff = None
                foot_points = {}
                motion_points = {}
                if analysis is not None and not selecting and controller.state != "COMPLETED":
                    if simulation is None:
                        rgb = cv2.cvtColor(analysis, cv2.COLOR_BGR2RGB)
                        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        timestamp_ms = max(int((now - started) * 1000), last_pose_timestamp + 1)
                        pose = landmarker.detect_for_video(image, timestamp_ms)
                        last_pose_timestamp = timestamp_ms
                        if pose.pose_landmarks:
                            landmarks = pose.pose_landmarks[0]
                    else:
                        landmarks = simulation.sample.landmarks
                    if landmarks is not None:

                        def joint(index):
                            point = landmarks[index]
                            return Landmark2D(point.x, point.y, point.visibility, point.presence)

                        shoulder, hip = joint(11), joint(23)
                        foot_points = {index: joint(index) for index in feet_evaluator.FOOT_IDS}
                        motion_points = {11: shoulder, 23: hip, 25: joint(25), 27: joint(27)}
                if ui is not None and ui.sample_stale(now):
                    frame_valid = False
                    camera_problem = "PROCESSING_DELAY"
                active = (installation_confirmed and frame_valid and not selecting
                          and controller.state != "COMPLETED")
                cuff_observed = simulation is None or simulation.sample.cuff_available
                support_observed = simulation is None or simulation.sample.floor_available
                if active and cuff_point is not None and cuff_observed:
                    cuff = cuff_point
                # 기존 평가기의 입력 가용성 인자입니다. 색상 검출을 뜻하지 않습니다.
                height_reference_status = "DETECTED" if cuff is not None else "UNKNOWN"
                height_result = height_evaluator.update(
                    shoulder, hip, cuff, now, marker_status=height_reference_status,
                    installation_confirmed=active,
                )
                trunk_result = trunk_evaluator.update(
                    shoulder, hip, ANALYSIS_WIDTH, ANALYSIS_HEIGHT, now,
                    installation_confirmed=active,
                )
                feet_result = feet_evaluator.update(
                    foot_points, support_line if support_observed else None, now, installation_confirmed=active,
                )
                conditions = dict(
                    frame_available=frame_valid,
                    reference_available=support_line is not None and support_observed,
                    selecting_reference=selecting,
                    cuff_reference_available=cuff_point is not None and cuff_observed,
                )
                overall = automatic_status(
                    height_result, trunk_result, feet_result,
                    installation_confirmed=installation_confirmed, **conditions,
                )
                guidance = select_guidance(
                    height_result, trunk_result, installation_confirmed,
                    feet_result, selection_mode=selection_mode, **conditions,
                )

                session = controller.update(
                    overall, now,
                    installation_confirmed=(
                        installation_confirmed and support_line is not None
                        and cuff_point is not None and not selecting
                    ),
                )

                action_request = pending_actions.pop(0) if pending_actions else None
                if action_request == "NEW":
                    replacement = None
                    if reload_settings is not None and controller.state == "COMPLETED":
                        try:
                            next_bundle = reload_settings()
                            next_values = next_bundle.construct()
                            replacement = (
                                HeightEvaluator(next_values["height"]), TrunkEvaluator(next_values["trunk"]),
                                FeetEvaluator(next_values["feet"]), MotionEvaluator(next_values["motion"]),
                                SessionController(next_values["session"]), CameraHealth(next_values["camera_health"]),
                            )
                        except (ValueError, TypeError, OSError) as error:
                            print(f"New session settings unavailable: {error}")
                            if ui is not None:
                                ui.notice(f"새 세션 설정을 불러오지 못했습니다: {error}")
                            continue
                    if controller.new_session(now):
                        if replacement is not None:
                            height_evaluator, trunk_evaluator, feet_evaluator, motion_evaluator, controller, camera_health = replacement
                            settings_metadata = next_bundle.metadata
                            if simulation is not None:
                                simulation.set_heart_alpha(next_values["height"].heart_alpha)
                        installation_confirmed = False
                        camera_context = None
                        frozen = None
                        selection_mode = None
                        selected.clear()
                        pending_actions.clear()
                        reset_evaluators()
                        motion_evaluator.reset()
                        completed_motion = None
                        completed_static = None
                        camera_health.reset()
                        if simulation is not None:
                            simulation.select("NORMAL", now)
                        if ui is not None:
                            ui.reset_commands()
                        # 새 세션에서 이전 확인의 취소 이벤트를 재사용하지 않습니다.
                        controller.drain_events()
                        if logger is not None and not logging_error:
                            try:
                                logger.new_session(now, config_snapshot=configuration_snapshot())
                                print(f"SESSION_ID: {logger.session_id}")
                            except (sqlite3.Error, OSError) as error:
                                log_failure(error)
                        print("NEW_SESSION: source=USER_CONFIRMATION. Check setup and press I.")
                        continue
                    print("New session blocked: confirm measurement END first.")
                if action_request == "START":
                    if controller.start_measurement(now):
                        motion_evaluator.reset()
                        print(f"MEASUREMENT_START: source=USER_CONFIRMATION | elapsed={now - started:.2f}s")
                    else:
                        print("Start blocked: obtain a fresh READY state first.")

                motion_result = motion_evaluator.update(
                    motion_points, ANALYSIS_WIDTH, ANALYSIS_HEIGHT, now,
                    measuring=controller.state == "MEASURING",
                    installation_confirmed=active,
                )
                if action_request == "END":
                    if controller.complete_measurement(now):
                        completed_motion = motion_result
                        completed_static = (height_result, trunk_result, feet_result)
                        print(f"MEASUREMENT_END: source=USER_CONFIRMATION | elapsed={now - started:.2f}s")
                    else:
                        print("End confirmation ignored: not MEASURING.")
                session = controller.snapshot(now)
                live_measurement_status = measurement_status(
                    height_result, trunk_result, feet_result, motion_result,
                    installation_confirmed=installation_confirmed, **conditions,
                ) if session.state == "MEASURING" else overall
                if logger is not None and not logging_error:
                    try:
                        logger.update(
                            now, session.state,
                            {"HEIGHT": height_result, "TRUNK": trunk_result,
                             "LEFT_FOOT": feet_result, "MOTION": motion_result},
                            camera_available=frame_valid,
                            installation_confirmed=installation_confirmed,
                            camera_reason=camera_problem or "SIGNAL_LOST",
                            calibration_snapshot=calibration_snapshot(),
                        )
                    except (sqlite3.Error, OSError) as error:
                        log_failure(error)
                if session.state == "COMPLETED":
                    if completed_static is not None:
                        height_result, trunk_result, feet_result = completed_static
                    if completed_motion is not None:
                        motion_result = completed_motion
                    overall = session.auto_status
                    guidance = "측정 종료 확인을 받았습니다. 혈압계에 표시된 결과를 확인해주세요."
                elif session.state == "MEASURING":
                    guidance = select_measurement_guidance(
                        height_result, trunk_result, feet_result, motion_result,
                        frame_available=frame_valid,
                        installation_confirmed=installation_confirmed,
                    )
                elif session.state == "READY":
                    guidance = "자세가 준비되었습니다. 자세 안내를 따르고 현재 자세를 유지해주세요."
                elif overall == "PASS":
                    guidance = "현재 자세를 잠시 유지하고 자세 안내를 따라주세요."
                display = (
                    frozen.copy() if selecting else analysis.copy()
                    if analysis is not None else
                    np.zeros((ANALYSIS_HEIGHT, ANALYSIS_WIDTH, 3), dtype=np.uint8)
                )

                def pixel(point):
                    return round(point[0] * ANALYSIS_WIDTH), round(point[1] * ANALYSIS_HEIGHT)

                patient_view = ui is not None and not ui.setup_only
                if patient_view and frame_valid and overlay and not selecting:
                    draw_patient_guide(
                        display, height_result, trunk_result, feet_result,
                        cuff_point=cuff_point if cuff_observed else None,
                        support_line=support_line if support_observed else None,
                    )
                if not patient_view and frame_valid and support_line is not None and support_observed and (overlay or not installation_confirmed):
                    first, second = pixel(support_line.p1), pixel(support_line.p2)
                    cv2.line(display, first, second, (0, 255, 255), 2)
                    for point in (first, second):
                        cv2.circle(display, point, 5, (0, 255, 255), 2)
                if not patient_view and frame_valid and cuff_point is not None and cuff_observed and (overlay or not installation_confirmed):
                    center = pixel(cuff_point)
                    cv2.circle(display, center, 6, (0, 180, 255), 2)
                    cv2.putText(display, "CUFF REF.", (center[0] + 8, max(12, center[1] - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 255), 1)
                if selecting:
                    for point in selected:
                        cv2.circle(display, pixel(point), 5, (0, 255, 255), -1)
                elif overlay and not patient_view:
                    if landmarks is not None:
                        draw_pose(display, landmarks)
                    for label, point, color in (
                        ("HEART EST.", height_result.heart_xy, (255, 150, 0)),
                    ):
                        if point is None:
                            continue
                        x, y = pixel(point)
                        cv2.circle(display, (x, y), 6, color, -1)
                        cv2.line(display, (0, y), (ANALYSIS_WIDTH - 1, y), color, 1)
                        cv2.putText(display, label, (x + 8, max(12, y - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                    if trunk_result.shoulder_xy is not None and trunk_result.hip_xy is not None:
                        color = (0, 0, 255) if trunk_result.status == "FAIL" else (255, 255, 0)
                        cv2.line(display, pixel(trunk_result.shoulder_xy),
                                 pixel(trunk_result.hip_xy), color, 3)
                    for index, x, y in feet_result.points_xy:
                        color = (0, 255, 0) if feet_result.left_status == "PASS" else (
                            (0, 0, 255) if feet_result.left_status == "FAIL" else (140, 140, 140)
                        )
                        center = pixel((x, y))
                        cv2.circle(display, center, 5, color, -1)
                        cv2.putText(display, str(index), (center[0] + 6, center[1] - 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                angle_text = (
                    f"{trunk_result.angle_deg:.1f}"
                    if trunk_result.angle_deg is not None else "NA"
                )
                action = height_result.reason if height_result.status in ("PASS", "FAIL") else "WAIT"
                if session.state == "MEASURING":
                    action = "HEIGHT_ERROR" if height_result.status == "FAIL" else (
                        "ALIGNED" if height_result.status == "PASS" else "WAIT"
                    )
                elif trunk_result.status != "PASS":
                    action = "WAIT_FOR_TRUNK"
                trunk_text = f"TRUNK={trunk_result.status} | limit={trunk_evaluator.settings.limit_deg:g} deg"
                if overlay:
                    trunk_text += f" | angle={angle_text}"
                lines = (
                    ("FROZEN: CLICK CUFF CENTER ONCE" if selection_mode == "CUFF"
                     else "FROZEN: CLICK TWO SUPPORT POINTS") if selecting else (
                        f"STATE={session.state} | AUTO={overall} | "
                        f"hold={min(session.held_sec, controller.settings.ready_sec):.1f}/"
                        f"{controller.settings.ready_sec:g}s"
                    ),
                    f"HEIGHT={height_result.status} | {action}",
                    trunk_text,
                    f"LEFT_FOOT={feet_result.status} | points={feet_result.left_observed}/2",
                    f"SUPPORT={reference_state}/{support_kind} | CUFF_REF={cuff_state}",
                    f"setup={'CONFIRMED' if installation_confirmed else 'PRESS I'} | overlay={'ON' if overlay else 'OFF'}",
                    "GUIDANCE=DISPLAY_ONLY | AUTO3_REQUIRED",
                    "S: start | C: cuff | F/B: floor | I: setup | O/R/Q",
                )
                if selecting:
                    # 클릭할 기기·지지면이 상태 문구에 가려지지 않게 합니다.
                    lines = (
                        "FROZEN: CLICK CUFF CENTER ONCE" if selection_mode == "CUFF"
                        else "FROZEN: CLICK TWO SUPPORT POINTS",
                        "R: cancel | Q/ESC: exit",
                    )

                if simulation is not None:
                    lines = lines[:-1] + (
                        "G normal | U/D height | T trunk | F feet | M move",
                        "P/L pose | C/B refs | X loss | V setup",
                        "I setup | S start | O/R/Q",
                    )

                if session.state == "MEASURING":
                    ratio = "NA" if motion_result.motion_ratio is None else f"{motion_result.motion_ratio:.4f}"
                    lines = (
                        f"STATE=MEASURING | elapsed={session.measurement_elapsed_sec:.1f}s | CHECK={live_measurement_status}",
                        f"HEIGHT={height_result.status} | {action}",
                        trunk_text,
                        f"LEFT_FOOT={feet_result.status}",
                        f"MOTION={motion_result.status} | ratio={ratio} | votes={motion_result.exceed_count}/{motion_result.window_count}",
                        f"setup={'CONFIRMED' if installation_confirmed else 'UNAVAILABLE'} | overlay={'ON' if overlay else 'OFF'}",
                        "GUIDANCE=DISPLAY_ONLY",
                        "E: confirm END | O: overlay | Q: exit program",
                    )
                    if simulation is not None:
                        lines += ("G/U/D/T/F/M/P/L/C/B/X/V: scenarios",)
                elif session.state == "COMPLETED":
                    display.fill(0)
                    lines = (
                        "STATE=COMPLETED (USER CONFIRMED)",
                        f"CONFIRMED_DURATION={session.measurement_elapsed_sec:.1f}s",
                        f"LAST_AUTO3={session.auto_status}",
                        f"LAST_MOTION={completed_motion.status if completed_motion is not None else 'UNKNOWN'}",
                        "Check the result on the blood-pressure device.",
                        "N: new session | Q: exit program",
                    )
                if session.state != "COMPLETED":
                    lines += (f"CAMERA={'AVAILABLE' if frame_valid else camera_problem or 'UNAVAILABLE'}",)
                if simulation is not None:
                    lines += (f"MODE=SIMULATION | SCENE={simulation.scenario}",)
                lines += (f"DB={'ERROR' if logging_error else 'OK'} | session={logger.session_id[:8] if logger else 'PREVIEW'}",)
                if ui is None:
                    for index, text in enumerate(lines):
                        cv2.putText(display, text, (8, 20 + index * 20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
                    cv2.imshow(window, cv2.resize(display, (PREVIEW_WIDTH, PREVIEW_HEIGHT)))
                else:
                    ui.publish(cv2.resize(display, (PREVIEW_WIDTH, PREVIEW_HEIGHT)), {
                        "timestamp": now, "state": session.state, "auto_status": overall,
                        "guidance": guidance, "installation_confirmed": installation_confirmed,
                        "frame_available": frame_valid, "camera_problem": camera_problem,
                        "cuff_reference_available": cuff_point is not None,
                        "support_reference_available": support_line is not None,
                        "readiness_policy": READINESS_POLICY,
                        "held_sec": session.held_sec, "ready_sec": controller.settings.ready_sec,
                        "elapsed_sec": session.measurement_elapsed_sec,
                        "statuses": {"HEIGHT": height_result.status, "TRUNK": trunk_result.status,
                                     "LEFT_FOOT": feet_result.status, "MOTION": motion_result.status},
                        "selection_mode": selection_mode,
                        "selection_token": selection_revision if selecting else None,
                        "selected_count": len(selected), "logging_error": logging_error,
                        "guide_visible": overlay,
                        "source_mode": source_mode, "scenario": simulation.scenario if simulation else None,
                        "simulation_controls": dict(simulation.controls) if simulation is not None else {},
                        "session_id": logger.session_id if logger is not None else None,
                        "database_path": str(logger.path) if logger is not None else None,
                        "settings_metadata": dict(settings_metadata or {"origin": "PROGRAMMATIC"}),
                    })
                shown = True
                report_key = (
                    session.state, overall,
                    height_result.status, height_result.reason,
                    trunk_result.status, trunk_result.reason,
                    feet_result.status, feet_result.reason,
                    cuff_state, cuff_point, reference_state,
                    installation_confirmed, guidance,
                    camera_problem,
                    simulation.scenario if simulation is not None else None,
                    motion_result.status if session.state == "MEASURING" else None,
                    motion_result.reason if session.state == "MEASURING" else None,
                )
                if report_key != last_report_key or now - last_report_at >= 2:
                    print(
                        f"STATE: {session.state} | POLICY: {READINESS_POLICY}\n"
                        f"MODE: {source_mode}" + (f" | SCENE: {simulation.scenario}" if simulation is not None else "") + "\n"
                        f"AUTO: {overall}\nHEIGHT: {height_result.status}/{height_result.reason}\n"
                        f"TRUNK: {trunk_result.status}/{trunk_result.reason} | angle={angle_text} deg\n"
                        f"LEFT_FOOT: {feet_result.status}/{feet_result.reason} | {feet_result.left_observed}/2\n"
                        f"CUFF_REFERENCE: {cuff_state} | source="
                        f"{'SYNTHETIC' if simulation is not None else 'MANUAL_CLICK' if cuff_point is not None else 'NONE'}\n"
                        f"SUPPORT: {reference_state}/{support_kind}\n"
                        f"CAMERA: {camera_problem or 'AVAILABLE'}\n"
                        f"MOTION: {motion_result.status}/{motion_result.reason}\n"
                        f"CONFIRMED_DURATION: {session.measurement_elapsed_sec:.1f}s\n"
                        f"RIGHT_FOOT: NOT_AUTO_EVALUATED\nGUIDANCE: {guidance}", flush=True,
                    )
                    last_report_key, last_report_at = report_key, now
        print("Model resources released.")
    except BaseException:
        exit_reason = "PROGRAM_EXCEPTION"
        raise
    finally:
        if controller.state == "MEASURING":
            print("PROGRAM_CLOSED_DURING_MEASUREMENT: no END confirmation was recorded.")
        capture.release()
        if ui is None:
            cv2.destroyAllWindows()
        print("Camera resources released.")
        if logger is not None:
            try:
                logger.close(time.perf_counter(), "LOGGING_ERROR" if logging_error else exit_reason)
            except (sqlite3.Error, OSError) as error:
                log_failure(error)
            else:
                if not logging_error:
                    print("SQLite session saved. Database resources released.")


def main() -> int:
    parser = argparse.ArgumentParser(description="2D height/trunk/left-foot check.")
    parser.add_argument("--heart-alpha", type=float, default=None)
    parser.add_argument("--tolerance-ratio", type=float, default=None)
    parser.add_argument("--trunk-limit-deg", type=float, default=None)
    parser.add_argument("--feet-tolerance-ratio", type=float, default=None)
    parser.add_argument("--ready-sec", type=float, default=None)
    parser.add_argument("--motion-threshold", type=float, default=None)
    parser.add_argument("--mode", choices=("CAMERA", "SIMULATION"), default="CAMERA")
    args = parser.parse_args()
    try:
        from config import SETTINGS_DIR
        from posture_settings import load_settings
        overrides = {}
        for attribute, group, name in (
            ("heart_alpha", "height", "heart_alpha"), ("tolerance_ratio", "height", "tolerance_ratio"),
            ("trunk_limit_deg", "trunk", "limit_deg"), ("feet_tolerance_ratio", "feet", "tolerance_ratio"),
            ("ready_sec", "session", "ready_sec"), ("motion_threshold", "motion", "threshold_ratio"),
        ):
            value = getattr(args, attribute)
            if value is not None:
                overrides.setdefault(group, {})[name] = value
        def current_settings():
            return load_settings(Path(SETTINGS_DIR) / "posture_settings.json", overrides=overrides)
        bundle = current_settings()
        values = bundle.construct()
        run_camera_check(
            values["height"], values["trunk"], values["feet"], values["session"], values["motion"],
            source_mode=args.mode, camera_health_settings=values["camera_health"],
            settings_metadata=bundle.metadata, reload_settings=current_settings,
        )
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
