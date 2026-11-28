# config.py
"""프로젝트 경로 및 영상 입출력 설정."""

from pathlib import Path

import cv2


# 프로젝트 경로
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
SETTINGS_DIR = BASE_DIR / "settings"
DATA_DIR = BASE_DIR / "data"

POSE_MODEL_PATH = ASSETS_DIR / "pose_landmarker.task"


# 실제 PC에서 확인된 카메라 연결 설정
CAMERA_INDEX = 1
CAMERA_BACKEND = cv2.CAP_MSMF


# 영상 수신 목표
CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720
CAPTURE_FPS = 30


# 향후 자세 분석에 사용할 영상 크기 및 목표 속도
ANALYSIS_WIDTH = 640
ANALYSIS_HEIGHT = 360
ANALYSIS_TARGET_FPS = 15


# 마지막 유효 프레임 이후 감시 불가 판단 기준
VIDEO_STALL_TIMEOUT_SEC = 2.0