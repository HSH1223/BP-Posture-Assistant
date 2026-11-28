"""시작 화면에서만 여는 임시 편집·저장·취소 설정 창."""

import copy

from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QLabel, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from posture_settings import defaults, load_settings, save_settings


GROUP_LABELS = {
    "height": "커프–심장 높이", "trunk": "상체", "feet": "왼발",
    "motion": "움직임", "session": "상태 전환", "camera_health": "영상 사용 가능성",
}
FIELD_LABELS = {
    "heart_alpha": "심장 높이 근사 계수 α", "tolerance_ratio": "허용 오차 비율",
    "limit_deg": "상체 기울기 기준 (°)", "visibility_min": "가시성 최소값",
    "presence_min": "존재 신뢰도 최소값", "ema_alpha": "EMA 계수",
    "ema_reference_fps": "EMA 기준 FPS", "pass_sec": "PASS 안정화 (초)",
    "fail_sec": "FAIL 안정화 (초)", "unknown_sec": "UNKNOWN 안정화 (초)",
    "min_torso_ratio": "최소 몸통 길이 비율", "interval_sec": "변위 비교 간격 (초)",
    "max_interval_sec": "최대 비교 간격 (초)", "threshold_ratio": "움직임 임계 비율",
    "min_valid_joints": "최소 관절 수", "window_size": "최근 비교 횟수",
    "exceed_votes": "오류 기준 초과 횟수", "ready_sec": "READY 유지 (초)",
    "max_update_gap_sec": "최대 갱신 간격 (초)", "black_level": "검은 화면 밝기 기준",
    "black_fraction": "검은 픽셀 비율", "black_sec": "검은 화면 지속 (초)",
    "frozen_sec": "동일 프레임 지속 (초)", "recovery_sec": "영상 복구 확인 (초)",
}


class CompactDoubleSpinBox(QDoubleSpinBox):
    def textFromValue(self, value):
        text = super().textFromValue(value)
        separator = self.locale().decimalPoint()
        if separator in text:
            text = text.rstrip("0").rstrip(separator)
        return "0" if text in ("", "-0") else text


class DeveloperSettingsDialog(QDialog):
    def __init__(self, path, parent=None, *, factories=None):
        super().__init__(parent)
        self.path = path
        self.bundle = load_settings(path, factories=factories)
        self.saved_bundle = None
        self.setWindowTitle("개발자 설정")
        self.resize(730, 650)
        self.setMinimumSize(600, 500)
        layout = QVBoxLayout(self)
        description = QLabel(
            "혈압계 방식: 터널형 고정 커프 · 영상 2D 비교\n"
            "임계값은 프로토타입 검증용 설정입니다. 저장한 값은 새 세션부터 적용됩니다.\n"
            "커프·바닥 기준점은 시작 화면의 '카메라 설치 기준점 설정'에서 지정합니다."
        )
        description.setWordWrap(True)
        layout.addWidget(description)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.message = QLabel(f"현재 설정 revision: {self.bundle.revision}")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setText("저장")
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        self.buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).setText("기본값 불러오기")
        self.buttons.accepted.connect(self.save)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self.restore_defaults)
        layout.addWidget(self.buttons)
        self.render(self.bundle.parameters)

    def render(self, parameters):
        self._parameters = copy.deepcopy(parameters)
        self.editors = {}
        self._displayed_initial = {}
        while self.tabs.count():
            widget = self.tabs.widget(0)
            self.tabs.removeTab(0)
            widget.deleteLater()
        for group in GROUP_LABELS:
            values = parameters[group]
            page = QWidget()
            form = QFormLayout(page)
            form.setContentsMargins(20, 20, 20, 20)
            form.setSpacing(13)
            for name, value in values.items():
                if type(value) is float and abs(value) <= 1e100:
                    editor = CompactDoubleSpinBox()
                    editor.setDecimals(10)
                    editor.setRange(-1e100, 1e100)
                    editor.setSingleStep(.01 if abs(value) < 2 else 1.)
                    editor.setValue(value)
                elif type(value) is int and -(2**31) <= value < 2**31:
                    editor = QSpinBox()
                    editor.setRange(-(2**31), 2**31 - 1)
                    editor.setValue(value)
                elif type(value) is bool:
                    editor = QCheckBox()
                    editor.setChecked(value)
                else:
                    editor = QLabel(str(value))
                field_label = FIELD_LABELS.get(name, name)
                if group == "height" and name == "tolerance_ratio":
                    field_label = "높이 허용 오차 비율"
                elif group == "feet" and name == "tolerance_ratio":
                    field_label = "지지면 허용 오차 비율"
                form.addRow(field_label, editor)
                self.editors[(group, name)] = editor
                self._displayed_initial[(group, name)] = self.value(editor)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.tabs.addTab(scroll, GROUP_LABELS.get(group, group))

    @staticmethod
    def value(editor):
        if isinstance(editor, QCheckBox):
            return editor.isChecked()
        if isinstance(editor, (QSpinBox, QDoubleSpinBox)):
            return editor.value()
        return editor.text()

    def edited_parameters(self):
        parameters = copy.deepcopy(self._parameters)
        for (group, name), editor in self.editors.items():
            value = self.value(editor)
            # 표시 정밀도로 반올림된 원래 값을 저장 시 임의로 바꾸지 않습니다.
            if value != self._displayed_initial[(group, name)]:
                parameters[group][name] = value
        return parameters

    def restore_defaults(self):
        self.render(defaults(self.bundle.factories))
        self.message.setStyleSheet("")
        self.message.setText("기본값을 편집 중입니다. 저장하기 전에는 파일을 변경하지 않습니다.")

    def save(self):
        try:
            self.saved_bundle = save_settings(
                self.path, self.edited_parameters(), expected_revision=self.bundle.revision,
                factories=self.bundle.factories,
            )
        except (OSError, ValueError) as error:
            self.message.setStyleSheet("color:#b43c3c;")
            self.message.setText(f"저장하지 못했습니다: {error}")
            return
        self.accept()
