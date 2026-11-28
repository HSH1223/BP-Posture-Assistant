import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PySide6.QtWidgets import QApplication, QDialog

from developer_settings import DeveloperSettingsDialog
from posture_settings import SETTINGS_KEY, defaults, load_settings, save_settings
from test_posture_settings import factories


class TestDeveloperSettings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "posture_settings.json"
        self.factories = factories()
        save_settings(self.path, defaults(self.factories), factories=self.factories)
        self.dialog = DeveloperSettingsDialog(self.path, factories=self.factories)
        self.dialog.show()
        self.application.processEvents()

    def tearDown(self):
        self.dialog.close()
        self.dialog.deleteLater()
        self.application.processEvents()

    def load(self):
        return load_settings(self.path, factories=self.factories)

    def test_cancel_discards_unsaved_changes(self):
        before = self.path.read_bytes()
        self.dialog.editors[("trunk", "limit_deg")].setValue(5)
        self.dialog.reject()
        self.assertEqual(before, self.path.read_bytes())

    def test_save_validates_and_applies_revision(self):
        self.dialog.editors[("trunk", "limit_deg")].setValue(5)
        self.dialog.save()
        self.assertEqual(self.dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(self.load().parameters["trunk"]["limit_deg"], 5.)
        self.assertEqual(self.load().revision, 2)

    def test_invalid_cross_field_combination_stays_open_without_writing(self):
        before = self.path.read_bytes()
        self.dialog.editors[("motion", "window_size")].setValue(1)
        self.dialog.editors[("motion", "exceed_votes")].setValue(2)
        self.dialog.save()
        self.assertEqual(self.dialog.result(), QDialog.DialogCode.Rejected)
        self.assertIn("저장하지 못했습니다", self.dialog.message.text())
        self.assertEqual(before, self.path.read_bytes())

    def test_restore_defaults_is_only_a_draft_until_saved(self):
        before = self.path.read_bytes()
        self.dialog.editors[("trunk", "limit_deg")].setValue(5)
        self.dialog.restore_defaults()
        self.assertEqual(self.dialog.editors[("trunk", "limit_deg")].value(), 10.)
        self.assertEqual(before, self.path.read_bytes())

    def test_unchanged_display_does_not_round_saved_precision(self):
        parameters = self.load().parameters
        parameters["feet"]["ema_alpha"] = .3333333333333333
        save_settings(self.path, parameters, factories=self.factories)
        dialog = DeveloperSettingsDialog(self.path, factories=self.factories)
        try:
            dialog.save()
            self.assertEqual(self.load().parameters["feet"]["ema_alpha"], .3333333333333333)
        finally:
            dialog.close()

    def test_revision_conflict_does_not_overwrite_other_editor(self):
        parameters = self.load().parameters
        parameters["trunk"]["limit_deg"] = 7.
        save_settings(self.path, parameters, factories=self.factories)
        self.dialog.editors[("trunk", "limit_deg")].setValue(5)
        self.dialog.save()
        self.assertIn("다른 곳에서", self.dialog.message.text())
        self.assertEqual(self.load().parameters["trunk"]["limit_deg"], 7.)

    def test_existing_calibration_is_kept_after_editor_save(self):
        root = json.loads(self.path.read_text(encoding="utf-8"))
        root["cuff_reference"] = {"point": [.5, .4]}
        self.path.write_text(json.dumps(root), encoding="utf-8")
        self.dialog.save()
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["cuff_reference"], {"point": [.5, .4]})


if __name__ == "__main__":
    unittest.main()
