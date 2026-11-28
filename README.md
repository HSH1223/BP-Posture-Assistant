# BP Posture Assistant

## 1. 프로젝트 소개

병원 외래 대기실에서 자동혈압계를 이용하는 환자의 올바른 혈압 측정 자세를 유도하기 위한 카메라 기반 실시간 자세 교정 보조 시스템입니다.

인체 자세 추정 기술을 활용하여 주요 자세 오류를 자동으로 감지하고 교정 방법을 안내함으로써 의료진의 반복적인 안내 부담을 줄이는 것을 목적으로 합니다.

## 2. 주요 기능

- 실시간 인체 랜드마크 추출
- 상체 기울기 자동 평가
- 커프와 심장의 높이 차이 평가
- 왼발 위치 자동 평가
- 혈압 측정 중 움직임 감지
- 실시간 자세 교정 안내
- 커프 중심 및 바닥선 수동 보정
- 카메라 연결 상태 감시
- 측정 세션 및 자세 오류 기록 저장
- 시뮬레이션 모드

## 3. 개발 환경

- OS: Windows 10
- Language: Python 3.14
- Pose Estimation: MediaPipe
- Image Processing: OpenCV
- GUI: PySide6
- Database: SQLite
- Testing: Pytest

## 4. 설치 및 실행

필요한 라이브러리 설치:

`pip install -r requirements.txt`

프로그램 실행:

`python app.py`

실제 카메라 사용 시 촬영 환경에 맞는 카메라 장치 설정 및 기준점 재보정이 필요합니다.

## 5. 기능 검증

Pytest를 활용하여 자세 평가 알고리즘, 기준점 보정, 측정 세션 관리, 데이터베이스 저장 및 사용자 인터페이스 등의 기능을 검증하였습니다.

## 6. 한계

본 시스템은 의공학 교육용으로 개발된 프로토타입입니다. 실제 환자를 대상으로 자세 판별 정확도 및 혈압 측정 오차 감소 효과를 검증한 것은 아니며, 임상 적용을 위해서는 추가적인 검증이 필요합니다.

## 7. Third-party Model

- Model: MediaPipe Pose Landmarker Lite
- Developer: Google
- License: Apache License 2.0
- License File: assets/LICENSE.txt
- Source: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker