import time
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox

from qt_app import (
    AUTOMATIC_INSTRUCTIONS, MEASURING_GUIDANCE, PRE_MEASUREMENT_GUIDANCE, MainWindow, VideoLabel,
)
from qt_bridge import UiBridge
from session_controller import POSTURE_GUIDANCE


def metadata(**updates):
    result = {
        "timestamp": time.perf_counter(), "state": "POSTURE_CHECK", "auto_status": "PASS",
        "guidance": "자세를 확인해주세요.", "installation_confirmed": True, "frame_available": True,
        "cuff_reference_available": True, "support_reference_available": True,
        "held_sec": 0., "ready_sec": 2.,
        "elapsed_sec": 0., "statuses": {key: "PASS" for key in ("HEIGHT", "TRUNK", "LEFT_FOOT", "MOTION")},
        "selection_mode": None, "selection_token": None, "selected_count": 0,
        "logging_error": False, "simulation_controls": {}, "session_id": None, "database_path": None,
    }
    result.update(updates)
    return result


class TestQtUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()
        self.window.show()
        self.application.processEvents()

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.application.processEvents()

    def show_state(self, value):
        self.window.bridge = UiBridge()
        self.window.pages.setCurrentWidget(self.window.live_page)
        self.window.bridge.publish(np.zeros((540, 960, 3), dtype=np.uint8), value)
        self.window.refresh()

    def test_start_requires_explicit_installation_confirmation(self):
        self.assertFalse(self.window.begin_button.isEnabled())
        self.window.install_confirm.setChecked(True)
        self.assertTrue(self.window.begin_button.isEnabled())
        self.window.mode.setCurrentIndex(1)
        self.assertFalse(self.window.install_confirm.isChecked())
        self.assertFalse(self.window.begin_button.isEnabled())

    def test_nonpass_blocks_start_without_manual_checkboxes(self):
        for status in ("FAIL", "UNKNOWN", "CHECKING"):
            self.show_state(metadata(state="READY", auto_status=status))
            self.assertFalse(self.window.start_button.isEnabled())
            self.assertFalse(hasattr(self.window, "manual_boxes"))

    def test_fresh_ready_enables_start_only(self):
        self.show_state(metadata(state="READY"))
        self.assertTrue(self.window.start_button.isEnabled())
        self.assertFalse(self.window.end_button.isEnabled())

    def test_measuring_allows_end_even_when_camera_data_is_old(self):
        self.show_state(metadata(state="MEASURING", timestamp=time.perf_counter() - 5))
        self.assertFalse(self.window.start_button.isEnabled())
        self.assertTrue(self.window.end_button.isEnabled())
        self.assertEqual(self.window.guidance_group.title(), "측정 자세 안내")

    def test_old_ready_frame_is_not_a_start_permission(self):
        self.show_state(metadata(state="READY", timestamp=time.perf_counter() - 5))
        self.assertFalse(self.window.start_button.isEnabled())
        self.assertIn("확인 불가", self.window.status_labels["HEIGHT"].text())

    def test_three_automatic_rows_and_three_static_guidance_items(self):
        self.show_state(metadata())
        self.assertEqual(list(self.window.status_labels), ["TRUNK", "HEIGHT", "LEFT_FOOT"])
        self.assertEqual(self.window.automatic_titles, AUTOMATIC_INSTRUCTIONS)
        self.assertEqual([item.text() for item in self.window.instruction_labels],
                         list(AUTOMATIC_INSTRUCTIONS.values()) + list(POSTURE_GUIDANCE))
        self.assertEqual([item.text() for item in self.window.manual_status_labels], ["수동 확인"] * 3)
        self.assertEqual(self.window.guidance_group.findChildren(QCheckBox), [])
        self.assertNotIn("직접 확인", self.window.progress.text())
        self.assertNotIn("왼발", self.window.guidance_group.title() + "".join(POSTURE_GUIDANCE))
        self.assertNotIn("오른발", "".join(POSTURE_GUIDANCE))

    def test_automatic_icons_follow_each_final_status(self):
        for key in ("TRUNK", "HEIGHT", "LEFT_FOOT"):
            for status, expected in (("PASS", "✓"), ("FAIL", "✕"), ("UNKNOWN", "?"), ("CHECKING", "확인 중")):
                with self.subTest(key=key, status=status):
                    statuses = {name: "PASS" for name in ("TRUNK", "HEIGHT", "LEFT_FOOT", "MOTION")}
                    statuses[key] = status
                    self.show_state(metadata(statuses=statuses, auto_status=status))
                    text = self.window.status_labels[key].text()
                    self.assertIn(expected, text)
                    if status in ("UNKNOWN", "CHECKING"):
                        self.assertNotIn("✕", text)
                        self.assertNotIn("✓", text)

    def test_each_nonpass_static_result_blocks_even_inconsistent_ready_metadata(self):
        for key in ("TRUNK", "HEIGHT", "LEFT_FOOT"):
            for status in ("FAIL", "UNKNOWN", "CHECKING"):
                with self.subTest(key=key, status=status):
                    value = metadata(state="READY")
                    value["statuses"][key] = status
                    self.show_state(value)
                    self.assertFalse(self.window.start_button.isEnabled())

    def test_unavailable_camera_or_references_clear_checks_and_start_permission(self):
        for condition in ("frame_available", "installation_confirmed", "cuff_reference_available", "support_reference_available"):
            with self.subTest(condition=condition):
                self.show_state(metadata(state="READY", **{condition: False}))
                self.assertFalse(self.window.start_button.isEnabled())
                self.assertTrue(all("?" in widget.text() for widget in self.window.status_labels.values()))

    def test_movement_stays_in_measurement_guidance_without_a_fourth_row(self):
        value = metadata(state="MEASURING", guidance="신체 움직임 오류가 감지되었습니다.")
        value["statuses"]["MOTION"] = "FAIL"
        self.show_state(value)
        self.assertEqual(self.window.guidance.text(), MEASURING_GUIDANCE)
        self.assertEqual(self.window.motion_status.text(), "움직임 감지")
        self.assertNotIn("MOTION", self.window.status_labels)
        self.assertTrue(self.window.end_button.isEnabled())

    def test_banner_and_six_instructions_are_fixed_for_each_phase(self):
        expected = list(AUTOMATIC_INSTRUCTIONS.values()) + list(POSTURE_GUIDANCE)
        for state in ("INITIALIZING", "POSTURE_CHECK", "READY", "MEASURING"):
            for status in ("PASS", "FAIL", "UNKNOWN", "CHECKING"):
                with self.subTest(state=state, status=status):
                    value = metadata(state=state, auto_status=status, guidance="이전 동적 안내")
                    value["statuses"]["TRUNK"] = status
                    self.show_state(value)
                    self.assertEqual(self.window.guidance.text(), MEASURING_GUIDANCE if state == "MEASURING" else PRE_MEASUREMENT_GUIDANCE)
                    self.assertEqual([item.text() for item in self.window.instruction_labels], expected)
                    self.assertEqual([item.text() for item in self.window.manual_status_labels], ["수동 확인"] * 3)

    def test_unavailable_data_has_separate_notice_without_changing_banner(self):
        self.show_state(metadata(state="READY", frame_available=False))
        self.assertEqual(self.window.guidance.text(), PRE_MEASUREMENT_GUIDANCE)
        self.assertIn("자세 확인 불가", self.window.availability_notice.text())
        self.assertFalse(self.window.start_button.isEnabled())

    def test_motion_status_distinguishes_pass_fail_unknown_checking_and_stale(self):
        for status, expected in (("PASS", "움직임 감시 중"), ("FAIL", "움직임 감지"), ("UNKNOWN", "움직임 확인 불가"), ("CHECKING", "움직임 확인 중")):
            with self.subTest(status=status):
                value = metadata(state="MEASURING")
                value["statuses"]["MOTION"] = status
                self.show_state(value)
                self.assertEqual(self.window.motion_status.text(), expected)
                self.assertTrue(self.window.end_button.isEnabled())
        self.show_state(metadata(state="MEASURING", timestamp=time.perf_counter() - 5))
        self.assertEqual(self.window.motion_status.text(), "움직임 확인 불가")
        self.assertEqual(self.window.guidance.text(), MEASURING_GUIDANCE)

    def test_guide_starts_enabled_and_can_be_toggled_off_and_on(self):
        self.show_state(metadata())
        self.assertEqual(self.window.overlay.text(), "자세 가이드 보기")
        self.assertTrue(self.window.overlay.isChecked())
        self.assertFalse(self.window.guide_legend.isHidden())
        self.window.overlay.setChecked(False)
        self.assertTrue(self.window.guide_legend.isHidden())
        self.assertEqual(self.window.bridge.poll(
            delay_ms=1, selection_token=None, click_callback=lambda *args: None,
            can_confirm=False, simulation=None, timestamp_sec=1.,
        ), ord("o"))
        self.window.overlay.setChecked(True)
        self.assertFalse(self.window.guide_legend.isHidden())

    def test_starting_another_worker_restores_guide_and_legend(self):
        self.window.overlay.setChecked(False)
        with patch("qt_app.CaptureWorker") as worker:
            self.window._start_worker("SIMULATION", setup_only=False)
            self.assertTrue(self.window.overlay.isChecked())
            self.assertFalse(self.window.guide_legend.isHidden())
            self.assertFalse(self.window.setup_overlay.isChecked())
            worker.return_value.start.assert_called_once()
        self.window.worker = self.window.bridge = None

    def test_measurement_note_places_posture_adjustment_before_measurement(self):
        self.show_state(metadata())
        self.assertFalse(self.window.chair_note.isHidden())
        self.show_state(metadata(state="MEASURING"))
        self.assertIn("자세 교정은 측정 전에", self.window.chair_note.text())
        self.assertNotIn("팔을 빼", self.window.chair_note.text())

    def test_setup_controls_are_not_visible_in_patient_flow(self):
        self.show_state(metadata())
        self.assertFalse(self.window.setup_button.isVisible())
        self.assertFalse(self.window.reference_buttons[0].isVisible())
        self.assertFalse(self.window.developer_button.isVisible())

    def test_completed_summary_uses_recorded_counts(self):
        self.window.bridge = UiBridge()
        self.window.bridge._summary_id = "test-session"
        self.window.bridge._summary = {
            "monitoring_duration_sec": 12.3, "warning_count": 3, "monitoring_gap_sec": 2.5,
        }
        self.window.bridge.publish(np.zeros((540, 960, 3), dtype=np.uint8),
                                   metadata(state="COMPLETED", session_id="test-session"))
        self.window.refresh()
        self.assertIs(self.window.pages.currentWidget(), self.window.result_page)
        self.assertIn("3개", self.window.result_text.text())
        self.assertIn("2.5초", self.window.result_text.text())

    def test_unknown_record_is_not_presented_as_zero_errors(self):
        self.show_state(metadata(state="COMPLETED"))
        self.assertIn("조회하지 못했습니다", self.window.result_text.text())

    def test_video_click_accounts_for_letterboxing(self):
        video = VideoLabel()
        video.resize(1000, 700)
        video.show()
        video.set_frame(np.zeros((540, 960, 3), dtype=np.uint8))
        self.application.processEvents()
        self.assertIsNone(video.map_click(500, 5))
        self.assertEqual(video.map_click(500, 350), (480, 270))
        received = []
        video.clicked.connect(lambda *point: received.append(point))
        QTest.mouseClick(video, Qt.MouseButton.LeftButton, pos=QPoint(500, 350))
        self.assertEqual(received, [])
        video.click_enabled = True
        QTest.mouseClick(video, Qt.MouseButton.LeftButton, pos=QPoint(500, 350))
        self.assertEqual(received, [(480, 270)])
        video.close()


if __name__ == "__main__":
    unittest.main()
