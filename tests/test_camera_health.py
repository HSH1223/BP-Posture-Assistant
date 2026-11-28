import unittest

import numpy as np

from camera_health import CameraHealth, CameraHealthSettings


def frame(value=120):
    return np.full((54, 96, 3), value, dtype=np.uint8)


class TestCameraHealth(unittest.TestCase):
    def test_live_frames_stay_available(self):
        guard = CameraHealth()
        for index in range(61):
            result = guard.update(frame(100 + index), index / 10)
            self.assertTrue(result.available)

    def test_black_screen_requires_half_a_second(self):
        guard = CameraHealth()
        self.assertTrue(guard.update(frame(0), 0).available)
        self.assertTrue(guard.update(frame(0), .49).available)
        result = guard.update(frame(0), .5)
        self.assertFalse(result.available)
        self.assertEqual(result.reason, "BLACK_FRAME_SUSPECTED")

    def test_small_bright_notice_on_black_screen_is_unusable(self):
        notice = frame(0)
        notice[20:22, 40:50] = 255
        guard = CameraHealth()
        guard.update(notice, 0)
        self.assertEqual(
            guard.update(notice, .5).reason,
            "BLACK_FRAME_SUSPECTED",
        )

    def test_static_nonblack_notice_is_frozen_after_two_seconds(self):
        notice = frame(100)
        notice[10:40, 20:80] = 220
        guard = CameraHealth()
        self.assertTrue(guard.update(notice, 0).available)
        self.assertTrue(guard.update(notice, 1.99).available)
        result = guard.update(notice, 2)
        self.assertFalse(result.available)
        self.assertEqual(result.reason, "FROZEN_FRAME_SUSPECTED")

    def test_short_duplicate_burst_is_allowed(self):
        guard = CameraHealth()
        for now in (0, .5, 1, 1.5):
            self.assertTrue(guard.update(frame(), now).available)
        self.assertTrue(guard.update(frame(121), 1.9).available)

    def test_still_person_with_pixel_noise_is_not_frozen(self):
        guard = CameraHealth()
        image = frame()
        for index in range(100):
            image[1, 1, 0] = 100 + index
            self.assertTrue(guard.update(image, index / 10).available)

    def test_recovery_requires_fresh_frames_and_time(self):
        guard = CameraHealth()
        guard.update(frame(0), 0)
        guard.update(frame(0), .5)
        self.assertEqual(
            guard.update(frame(120), 1).reason, "RECOVERING"
        )
        self.assertEqual(
            guard.update(frame(121), 1.4).reason, "RECOVERING"
        )
        self.assertTrue(guard.update(frame(122), 1.5).available)

    def test_one_recovery_frame_does_not_prove_live_video(self):
        guard = CameraHealth()
        guard.update(frame(0), 0)
        guard.update(frame(0), .5)
        guard.update(frame(), 1)
        self.assertFalse(guard.update(frame(), 1.5).available)

    def test_repeated_frozen_frame_does_not_recover(self):
        guard = CameraHealth()
        guard.update(frame(), 0)
        guard.update(frame(), 2)
        self.assertEqual(
            guard.update(frame(), 4).reason,
            "FROZEN_FRAME_SUSPECTED",
        )

    def test_black_screen_interrupts_recovery(self):
        guard = CameraHealth()
        guard.update(frame(0), 0)
        guard.update(frame(0), .5)
        guard.update(frame(), 1)
        self.assertFalse(guard.update(frame(0), 1.2).available)
        self.assertFalse(guard.update(frame(121), 1.4).available)
        self.assertFalse(guard.update(frame(122), 1.8).available)
        self.assertTrue(guard.update(frame(123), 1.9).available)

    def test_read_failure_is_immediately_unavailable(self):
        guard = CameraHealth()
        self.assertEqual(
            guard.update(None, 0, read_ok=False).reason,
            "SIGNAL_LOST",
        )

    def test_read_success_with_no_frame_is_invalid(self):
        result = CameraHealth().update(None, 0)
        self.assertEqual(result.reason, "INVALID_FRAME")
        self.assertFalse(result.available)

    def test_invalid_shapes_and_types_are_unavailable(self):
        for image in (
            np.zeros((0, 0, 3), dtype=np.uint8),
            np.zeros((54, 96), dtype=np.uint8),
            np.zeros((54, 96, 4), dtype=np.uint8),
            np.zeros((54, 96, 3), dtype=float),
        ):
            self.assertFalse(CameraHealth().update(image, 0).available)

    def test_reset_drops_previous_unavailable_history(self):
        guard = CameraHealth()
        guard.update(frame(0), 0)
        guard.update(frame(0), 1)
        guard.reset()
        self.assertTrue(guard.update(frame(), 0).available)

    def test_ordinary_dark_patch_does_not_black_out_the_whole_image(self):
        image = frame(100)
        image[:, :48] = 0
        self.assertTrue(CameraHealth().update(image, 0).available)

    def test_thresholds_are_configurable(self):
        guard = CameraHealth(CameraHealthSettings(frozen_sec=3))
        guard.update(frame(), 0)
        self.assertTrue(guard.update(frame(), 2).available)
        self.assertFalse(guard.update(frame(), 3).available)

    def test_invalid_timestamps_are_rejected(self):
        guard = CameraHealth()
        guard.update(frame(), 1)
        for value in (True, -.1, .5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                guard.update(frame(), value)

    def test_invalid_settings_are_rejected(self):
        for kwargs in (
            {"black_level": True},
            {"black_level": 256},
            {"black_fraction": 1.1},
            {"black_sec": 0},
            {"frozen_sec": float("nan")},
            {"recovery_sec": True},
        ):
            with self.assertRaises(ValueError):
                CameraHealthSettings(**kwargs)


if __name__ == "__main__":
    unittest.main()