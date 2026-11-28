"""기존 평가 루프를 QThread에서 실행하는 환자용 PySide6 화면."""

import sys
import time
import traceback

from PySide6.QtCore import QSignalBlocker, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QMainWindow, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QStackedWidget, QVBoxLayout, QWidget,
)

from qt_bridge import UiBridge
from session_controller import POSTURE_GUIDANCE


SCENARIO_LABELS = (
    ("정상", "g"), ("심장 낮음", "u"), ("심장 높음", "d"),
    ("상체 기울임", "t"), ("발 들림", "f"), ("움직임", "m"),
    ("관절 없음", "p"), ("낮은 신뢰도", "l"), ("커프 기준 없음", "c"),
    ("바닥 기준 없음", "b"), ("영상 손실", "x"), ("설치 변경", "v"),
)
STATE_LABELS = {
    "INITIALIZING": "설치·영상을 확인하고 있습니다",
    "POSTURE_CHECK": "측정 전 자세 확인", "READY": "자세가 준비되었습니다",
    "MEASURING": "측정 중 자세 확인", "COMPLETED": "측정 종료 확인",
}
STATUS_LABELS = {
    "PASS": ("✓ 기준 범위", "#237454"), "FAIL": ("✕ 교정 필요", "#b43c3c"),
    "UNKNOWN": ("? 확인 불가", "#786430"), "CHECKING": ("확인 중", "#59697e"),
}


PRE_MEASUREMENT_GUIDANCE = "아래 안내에 따라 측정 자세를 맞춰주세요."
MEASURING_GUIDANCE = "측정이 끝날 때까지 움직이거나 말하지 마세요."
AUTOMATIC_INSTRUCTIONS = {
    "TRUNK": "상체를 곧게 세워주세요.",
    "HEIGHT": "의자 높이를 조절해 커프와 심장 높이를 맞춰주세요.",
    "LEFT_FOOT": "발을 바닥이나 발받침에 놓아주세요.",
}
MOTION_LABELS = {
    "PASS": ("움직임 감시 중", "#237454"),
    "FAIL": ("움직임 감지", "#b43c3c"),
    "UNKNOWN": ("움직임 확인 불가", "#786430"),
    "CHECKING": ("움직임 확인 중", "#59697e"),
}


class VideoLabel(QLabel):
    clicked = Signal(int, int)

    def __init__(self):
        super().__init__("영상을 준비하고 있습니다")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 270)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#16202a;color:#e8edf3;border-radius:12px;")
        self._original = None
        self.click_enabled = False

    def set_frame(self, frame):
        rgb = frame[:, :, ::-1].copy()
        height, width = rgb.shape[:2]
        image = QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self._original = QPixmap.fromImage(image)
        self._scale()

    def clear_video(self):
        self._original = None
        self.clear()
        self.setText("영상을 준비하고 있습니다")

    def _scale(self):
        if self._original is not None:
            self.setPixmap(self._original.scaled(
                self.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._scale()

    def map_click(self, x, y):
        pixmap = self.pixmap()
        if self._original is None or pixmap is None or pixmap.isNull():
            return None
        rect = self.contentsRect()
        left = rect.x() + (rect.width() - pixmap.width()) / 2
        top = rect.y() + (rect.height() - pixmap.height()) / 2
        if not left <= x < left + pixmap.width() or not top <= y < top + pixmap.height():
            return None
        return (
            min(959, int((x - left) / pixmap.width() * 960)),
            min(539, int((y - top) / pixmap.height() * 540)),
        )

    def mousePressEvent(self, event):
        if self.click_enabled and event.button() == Qt.MouseButton.LeftButton:
            point = self.map_click(event.position().x(), event.position().y())
            if point is not None:
                self.clicked.emit(*point)
        super().mousePressEvent(event)


class CaptureWorker(QThread):
    failed = Signal(str)

    def __init__(self, mode, bridge, parent=None):
        super().__init__(parent)
        self.mode, self.bridge = mode, bridge

    def run(self):
        try:
            # 카메라·모델·SQLite는 이 작업 스레드 안에서 생성하고 정리합니다.
            from app import run_camera_check
            from config import SETTINGS_DIR
            from pathlib import Path
            from posture_settings import load_settings
            bundle = load_settings(Path(SETTINGS_DIR) / "posture_settings.json")
            values = bundle.construct()
            run_camera_check(
                values["height"], values["trunk"], values["feet"], values["session"], values["motion"],
                source_mode=self.mode, ui=self.bridge, camera_health_settings=values["camera_health"],
                settings_metadata=bundle.metadata,
            )
        except Exception as error:
            traceback.print_exc()
            self.failed.emit(str(error))


def label(text="", *, title=False):
    widget = QLabel(text)
    widget.setWordWrap(True)
    if title:
        widget.setObjectName("title")
    return widget


def button(text, callback):
    widget = QPushButton(text)
    widget.clicked.connect(callback)
    widget.setMinimumHeight(38)
    return widget


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BP Posture Assistant")
        self.setMinimumSize(1000, 650)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1280, screen.width()), min(840, screen.height() - 40))
        self.worker = self.bridge = None
        self.metadata = None
        self._failure = ""
        self._closing = False
        self._returning = False
        self.pages = QStackedWidget()
        self.setCentralWidget(self.pages)
        self._build_start()
        self._build_setup()
        self._build_live()
        self._build_result()
        self.pages.setCurrentWidget(self.start_page)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(66)
        self.setStyleSheet("""
            QMainWindow,QWidget {background:#f4f7fa;color:#243347;font-size:16px;}
            QLabel#title {font-size:28px;font-weight:700;}
            QPushButton {background:white;border:1px solid #cbd5e1;border-radius:7px;padding:6px 12px;}
            QPushButton:hover {background:#e8f1f3;}
            QPushButton:disabled {color:#8b97a7;background:#edf0f4;}
            QPushButton#primary {background:#176b65;color:white;border:none;font-weight:700;}
            QPushButton#primary:disabled {background:#c4d2d0;color:#728481;}
            QGroupBox {border:1px solid #d4dde6;border-radius:9px;margin-top:14px;padding-top:14px;}
            QCheckBox {spacing:9px;padding:4px 0;font-size:15px;}
            QComboBox {background:white;padding:9px;border:1px solid #cbd5e1;border-radius:7px;}
            QScrollArea {border:none;}
        """)

    def _build_start(self):
        self.start_page = QWidget()
        layout = QVBoxLayout(self.start_page)
        layout.setContentsMargins(70, 35, 70, 35)
        layout.addStretch()
        layout.addWidget(label("BP Posture Assistant", title=True))
        layout.addWidget(label("혈압 측정 전 자세를 확인하고, 측정 중 자세 변화를 안내합니다."))
        self.mode = QComboBox()
        self.mode.addItem("실제 카메라", "CAMERA")
        self.mode.addItem("시뮬레이션", "SIMULATION")
        layout.addWidget(self.mode)
        self.install_confirm = QCheckBox("카메라·혈압계 위치와 저장된 기준점을 확인했습니다.")
        layout.addWidget(self.install_confirm)
        self.begin_button = button("자세 확인 시작", self.begin)
        self.begin_button.setObjectName("primary")
        self.begin_button.setEnabled(False)
        layout.addWidget(self.begin_button)
        self.setup_button = button("카메라 설치 기준점 설정", self.open_setup)
        layout.addWidget(self.setup_button)
        self.developer_button = button("개발자 설정 · 평가 임계값", self.open_developer_settings)
        layout.addWidget(self.developer_button)
        self.start_error = label()
        self.start_error.setStyleSheet("color:#b43c3c;")
        layout.addWidget(self.start_error)
        layout.addWidget(label("카메라나 혈압계 위치가 바뀌면 기준점을 다시 지정해주세요.\n혈압계의 시작·종료와 측정 결과는 기기에서 직접 확인합니다."))
        layout.addStretch()
        self.install_confirm.toggled.connect(self.begin_button.setEnabled)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.pages.addWidget(self.start_page)

    def _mode_changed(self):
        self.install_confirm.setChecked(False)
        self.install_confirm.setText(
            "가상 설치 조건을 확인했습니다." if self.mode.currentData() == "SIMULATION"
            else "카메라·혈압계 위치와 저장된 기준점을 확인했습니다."
        )

    def _build_setup(self):
        self.setup_page = QWidget()
        layout = QVBoxLayout(self.setup_page)
        layout.addWidget(label("카메라 설치 기준점 설정", title=True))
        layout.addWidget(label("환자 세션 시작 전 설정입니다. 이 미리보기는 DB에 기록하지 않습니다."))
        self.setup_video = VideoLabel()
        self.setup_video.clicked.connect(self._reference_click)
        layout.addWidget(self.setup_video, 1)
        row = QHBoxLayout()
        self.reference_buttons = []
        for text, key in (("커프 중심 한 점", "c"), ("바닥선 두 점", "f"), ("발받침 두 점", "b")):
            control = button(text, lambda checked=False, value=key: self.post_key(value))
            self.reference_buttons.append(control)
            row.addWidget(control)
        self.setup_overlay = QCheckBox("오버레이")
        self.setup_overlay.toggled.connect(lambda: self.post_key("o"))
        row.addWidget(self.setup_overlay)
        row.addWidget(button("선택 취소", lambda: self.post_key("r")))
        layout.addLayout(row)
        self.setup_tip = label("영상을 준비하고 있습니다.")
        layout.addWidget(self.setup_tip)
        self.setup_back = button("설정을 마치고 시작 화면으로", self.return_to_start)
        layout.addWidget(self.setup_back)
        self.pages.addWidget(self.setup_page)

    def _build_live(self):
        self.live_page = QWidget()
        root = QVBoxLayout(self.live_page)
        heading = QHBoxLayout()
        self.live_title = label("영상을 준비하고 있습니다", title=True)
        heading.addWidget(self.live_title, 1)
        self.mode_badge = label()
        heading.addWidget(self.mode_badge)
        root.addLayout(heading)
        content = QHBoxLayout()
        left = QVBoxLayout()
        self.video = VideoLabel()
        left.addWidget(self.video, 1)
        self.overlay = QCheckBox("자세 가이드 보기")
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(lambda: self.post_key("o"))
        left.addWidget(self.overlay)
        self.guide_legend = label("주황선: 커프 기준 · 파란점: 추정 심장\n점선: 상체 수직 기준 · 아래선: 바닥/발받침")
        self.guide_legend.setStyleSheet("font-size:14px;color:#59697e;")
        self.guide_legend.setVisible(True)
        self.overlay.toggled.connect(self.guide_legend.setVisible)
        left.addWidget(self.guide_legend)
        self.simulation_panel = self._simulation_panel()
        left.addWidget(self.simulation_panel)
        content.addLayout(left, 3)
        panel = QWidget()
        right = QVBoxLayout(panel)
        right.setContentsMargins(10, 0, 10, 0)
        self.guidance = label(PRE_MEASUREMENT_GUIDANCE)
        self.guidance.setStyleSheet("font-size:20px;font-weight:600;padding:10px;background:#e6f0ef;border-radius:8px;")
        right.addWidget(self.guidance)
        self.guidance_group = QGroupBox("측정 자세 안내")
        instructions = QGridLayout(self.guidance_group)
        instructions.setColumnStretch(0, 1)
        instructions.setVerticalSpacing(12)
        self.status_labels = {}
        self.instruction_labels = []
        self.manual_status_labels = []
        self.automatic_titles = dict(AUTOMATIC_INSTRUCTIONS)
        for row, (key, text) in enumerate(self.automatic_titles.items()):
            instruction = label(text)
            self.instruction_labels.append(instruction)
            instructions.addWidget(instruction, row, 0)
            value = label("확인 중")
            value.setMinimumWidth(86)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.status_labels[key] = value
            instructions.addWidget(value, row, 1)
        for row, text in enumerate(POSTURE_GUIDANCE, start=3):
            instruction = label(text)
            self.instruction_labels.append(instruction)
            instructions.addWidget(instruction, row, 0)
            value = label("수동 확인")
            value.setStyleSheet("color:#59697e;")
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.manual_status_labels.append(value)
            instructions.addWidget(value, row, 1)
        right.addWidget(self.guidance_group)
        self.chair_note = label("의자 높이를 조절할 때는 커프에서 팔을 빼주세요.")
        self.chair_note.setStyleSheet("font-size:14px;color:#59697e;")
        right.addWidget(self.chair_note)
        self.availability_notice = label()
        self.availability_notice.setStyleSheet("color:#786430;font-size:14px;")
        right.addWidget(self.availability_notice)
        monitoring = QHBoxLayout()
        self.progress = label()
        monitoring.addWidget(self.progress, 1)
        self.motion_status = label()
        monitoring.addWidget(self.motion_status)
        right.addLayout(monitoring)
        actions = QHBoxLayout()
        self.start_button = button("측정 시작 확인", lambda: self.post_key("s"))
        self.start_button.setObjectName("primary")
        self.end_button = button("측정 종료 확인", lambda: self.post_key("e"))
        self.start_button.setEnabled(False)
        self.end_button.setEnabled(False)
        actions.addWidget(self.start_button)
        actions.addWidget(self.end_button)
        right.addLayout(actions)
        right.addWidget(label("혈압계는 별도로 조작해주세요."))
        self.record_status = label()
        right.addWidget(self.record_status)
        self.live_back = button("처음 화면으로", self.return_to_start)
        right.addWidget(self.live_back)
        right.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(375)
        scroll.setWidget(panel)
        content.addWidget(scroll, 3)
        root.addLayout(content, 1)
        self.pages.addWidget(self.live_page)

    def _simulation_panel(self):
        panel = QGroupBox("시뮬레이션 입력 — 실제 측정 자료가 아닙니다")
        layout = QVBoxLayout(panel)
        grid = QGridLayout()
        self.scenario_buttons = []
        for index, (text, key) in enumerate(SCENARIO_LABELS):
            control = button(text, lambda checked=False, value=key: self.post_key(value))
            self.scenario_buttons.append(control)
            grid.addWidget(control, index // 4, index % 4)
        layout.addLayout(grid)
        self.sliders = {}
        for name, text, minimum, maximum in (
            ("torso_dy", "몸통 높이", -15, 15),
            ("shoulder_dx", "상체 기울이기", -15, 15),
            ("foot_lift", "발 들기", 0, 20),
        ):
            row = QHBoxLayout()
            row.addWidget(label(text))
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(minimum, maximum)
            slider.setValue(0)
            slider.valueChanged.connect(lambda value, key=name: self._adjust(key, value))
            self.sliders[name] = slider
            row.addWidget(slider, 1)
            layout.addLayout(row)
        return panel

    def _build_result(self):
        self.result_page = QWidget()
        layout = QVBoxLayout(self.result_page)
        layout.setContentsMargins(60, 40, 60, 40)
        layout.addStretch()
        layout.addWidget(label("측정 종료를 확인했습니다", title=True))
        self.result_badge = label()
        layout.addWidget(self.result_badge)
        self.result_text = label()
        self.result_text.setStyleSheet("font-size:22px;padding:20px;")
        layout.addWidget(self.result_text)
        layout.addWidget(label("혈압 수치는 혈압계에 표시된 결과를 확인해주세요.\n이 화면의 시간은 프로그램에서 시작·종료를 확인한 간격입니다."))
        layout.addWidget(button("새 세션 · 시작 화면으로", self.return_to_start))
        layout.addStretch()
        self.pages.addWidget(self.result_page)

    def begin(self):
        if self.install_confirm.isChecked():
            self._start_worker(self.mode.currentData(), setup_only=False)

    def open_setup(self):
        self._start_worker("CAMERA", setup_only=True)

    def open_developer_settings(self):
        if self.worker is not None or self.pages.currentWidget() is not self.start_page:
            return
        try:
            from config import SETTINGS_DIR
            from pathlib import Path
            from developer_settings import DeveloperSettingsDialog
            dialog = DeveloperSettingsDialog(Path(SETTINGS_DIR) / "posture_settings.json", self)
            if dialog.exec():
                self.install_confirm.setChecked(False)
                self.start_error.setStyleSheet("color:#237454;")
                self.start_error.setText(f"설정 revision {dialog.saved_bundle.revision} 저장 완료 · 새 세션부터 적용됩니다.")
        except (OSError, ValueError, TypeError) as error:
            self.start_error.setStyleSheet("color:#b43c3c;")
            self.start_error.setText(f"설정을 열지 못했습니다: {error}")

    def _start_worker(self, mode, *, setup_only):
        if self.worker is not None:
            return
        self.metadata = None
        self._failure = ""
        self._returning = False
        self.start_error.clear()
        self.start_error.setStyleSheet("color:#b43c3c;")
        self.bridge = UiBridge(setup_only=setup_only, confirm_installation=not setup_only)
        self.worker = CaptureWorker(mode, self.bridge, self)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self._finished)
        self.video.clear_video()
        self.setup_video.clear_video()
        self.setup_video.click_enabled = False
        for control in self.reference_buttons:
            control.setEnabled(False)
        for widget in self.status_labels.values():
            widget.setText("확인 중")
            widget.setStyleSheet("color:#59697e;")
        self.progress.clear()
        self.motion_status.clear()
        self.availability_notice.clear()
        self.record_status.clear()
        for slider in self.sliders.values():
            with QSignalBlocker(slider):
                slider.setValue(0)
        for widget in (self.overlay, self.setup_overlay):
            with QSignalBlocker(widget):
                widget.setChecked(widget is self.overlay)
        self.guide_legend.setVisible(True)
        self.start_button.setEnabled(False)
        self.end_button.setEnabled(False)
        self.setup_back.setEnabled(True)
        self.live_back.setEnabled(True)
        self.live_title.setText("영상을 준비하고 있습니다")
        self.guidance.setText(PRE_MEASUREMENT_GUIDANCE)
        self.setup_tip.setText("영상을 준비하고 있습니다.")
        self.simulation_panel.setVisible(mode == "SIMULATION")
        self.mode_badge.setText("시뮬레이션" if mode == "SIMULATION" else "실제 카메라")
        self.pages.setCurrentWidget(self.setup_page if setup_only else self.live_page)
        self.worker.start()

    def post_key(self, key):
        if self.bridge is not None and not self._returning:
            generation = self.metadata["generation"] if self.metadata else self.bridge.generation
            self.bridge.key(key, generation)

    def _adjust(self, name, value):
        if self.bridge is not None and self.metadata is not None and not self._returning:
            value = (-value if name == "torso_dy" else value) / 100
            self.bridge.adjust(name, value, self.metadata["generation"])

    def _reference_click(self, x, y):
        if self.bridge is not None and self.metadata is not None:
            self.bridge.click(x, y, self.metadata["selection_token"], self.metadata["generation"])

    def refresh(self):
        if self.bridge is None:
            return
        latest = self.bridge.take()
        if latest is not None:
            frame, metadata = latest
            self.metadata = metadata
            target = self.setup_video if self.bridge.setup_only else self.video
            target.set_frame(frame)
        if self.metadata is None:
            return
        metadata = self.metadata
        fresh = time.perf_counter() - metadata["timestamp"] <= 1.
        if self._returning or self._closing:
            self.live_title.setText("영상 처리를 종료하고 있습니다")
            self.setup_tip.setText("영상 처리를 종료하고 있습니다.")
            return
        if self.bridge.setup_only:
            for control in self.reference_buttons:
                control.setEnabled(fresh and metadata["frame_available"])
            self.setup_video.click_enabled = fresh and metadata["selection_token"] is not None
            mode = metadata["selection_mode"]
            if mode == "CUFF":
                text = "정지 영상에서 커프 중심을 한 번 클릭해주세요."
            elif mode == "SUPPORT":
                text = f"같은 바닥·발받침 위의 두 점을 지정해주세요. 선택: {metadata['selected_count']}/2"
            else:
                text = (
                    f"커프 기준: {'준비됨' if metadata['cuff_reference_available'] else '필요'} / "
                    f"바닥·발받침 기준: {'준비됨' if metadata['support_reference_available'] else '필요'}"
                )
            self.setup_tip.setText((text if fresh else "영상 갱신을 기다리고 있습니다.")
                                   + ("\n" + metadata["notice"] if metadata["notice"] else ""))
            return
        self.live_title.setText(STATE_LABELS[metadata["state"]])
        measuring = metadata["state"] == "MEASURING"
        self.guidance.setText(MEASURING_GUIDANCE if measuring else PRE_MEASUREMENT_GUIDANCE)
        self.chair_note.setText(
            "자세 교정은 측정 전에 마치고, 측정 중에는 혈압계의 안내를 따라주세요."
            if measuring else "의자 높이를 조절할 때는 커프에서 팔을 빼주세요."
        )
        valid_checks = (
            fresh and metadata["frame_available"] and metadata["installation_confirmed"]
            and metadata["cuff_reference_available"] and metadata["support_reference_available"]
        )
        eligible = (
            valid_checks and metadata["auto_status"] == "PASS"
            and all(metadata["statuses"].get(key) == "PASS" for key in self.status_labels)
            and metadata["state"] in ("POSTURE_CHECK", "READY")
        )
        for key, widget in self.status_labels.items():
            status = metadata["statuses"].get(key, "UNKNOWN") if valid_checks else "UNKNOWN"
            text, color = STATUS_LABELS.get(status, STATUS_LABELS["UNKNOWN"])
            widget.setText(text)
            widget.setStyleSheet(f"color:{color};font-weight:600;")
        if not valid_checks and metadata["state"] not in ("MEASURING", "COMPLETED"):
            self.live_title.setText("자동 자세를 확인할 수 없습니다")
        self.start_button.setEnabled(eligible and metadata["state"] == "READY")
        self.end_button.setEnabled(measuring)
        self.availability_notice.setText(
            "" if valid_checks else "자세 확인 불가 · 카메라 영상과 설치 기준을 확인해주세요."
        )
        self.progress.setText(
            f"측정 시작 후 {metadata['elapsed_sec']:.1f}초" if measuring else
            f"자세 유지 {min(metadata['held_sec'], metadata['ready_sec']):.1f}/{metadata['ready_sec']:g}초"
        )
        self.motion_status.setVisible(measuring)
        if measuring:
            motion = metadata["statuses"].get("MOTION", "UNKNOWN") if (
                fresh and metadata["frame_available"] and metadata["installation_confirmed"]
            ) else "UNKNOWN"
            text, color = MOTION_LABELS.get(motion, MOTION_LABELS["UNKNOWN"])
            self.motion_status.setText(text)
            self.motion_status.setStyleSheet(f"color:{color};font-weight:600;")
        self.record_status.setText("기록 저장에 문제가 발생했습니다. 종료 후 기록을 확인해주세요." if metadata["logging_error"] else "")
        for name, slider in self.sliders.items():
            value = round(metadata["simulation_controls"].get(name, 0) * 100)
            if name == "torso_dy":
                value = -value
            if not slider.isSliderDown():
                with QSignalBlocker(slider):
                    slider.setValue(value)
        if metadata["state"] == "COMPLETED":
            summary = metadata.get("summary")
            self.result_badge.setText(self.mode_badge.text())
            if summary is not None and not metadata["logging_error"]:
                self.result_text.setText(
                    f"시작·종료 확인 간격  {summary['monitoring_duration_sec']:.1f}초\n"
                    f"측정 중 자세 오류 구간  {summary['warning_count']}개\n"
                    f"영상 사용 불가 시간  {summary['monitoring_gap_sec']:.1f}초"
                )
            else:
                self.result_text.setText("측정 종료는 확인했습니다. 저장 결과를 조회하지 못했습니다.")
            self.pages.setCurrentWidget(self.result_page)

    def _failed(self, message):
        self._failure = message

    def return_to_start(self):
        if self.worker is not None:
            self._returning = True
            self.setup_back.setEnabled(False)
            self.live_back.setEnabled(False)
            self.start_button.setEnabled(False)
            self.end_button.setEnabled(False)
            self.bridge.stop()

    def _finished(self):
        if self.worker is not None and not self.worker.wait(0):
            QTimer.singleShot(30, self._finished)
            return
        if self.worker is not None:
            self.worker.deleteLater()
        self.worker = self.bridge = None
        self.metadata = None
        self.install_confirm.setChecked(False)
        self.start_error.setText(self._failure)
        self.start_error.setStyleSheet("color:#b43c3c;")
        self.pages.setCurrentWidget(self.start_page)
        self._returning = False
        if self._closing:
            self.close()

    def closeEvent(self, event):
        if self.worker is not None:
            event.ignore()
            self._closing = True
            self.return_to_start()
        else:
            self.timer.stop()
            event.accept()


def main():
    application = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
