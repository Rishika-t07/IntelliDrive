import unittest
from unittest.mock import patch

from ai_engine.head_pose_monitor import HeadPoseMonitor, core


class HeadCalibrationTest(unittest.TestCase):
    def test_downward_pitch_and_return_to_level(self):
        classifier = core.DirectionClassifier()
        for pitch, expected in [(9, "LEVEL"), (12.9, "LOOKING DOWN"),
                                (9, "LOOKING DOWN"), (7, "LEVEL"),
                                (-12.9, "LEVEL"), (-19, "LOOKING UP")]:
            self.assertEqual(classifier.update(0, pitch, 0)[2], expected)

    def setUp(self):
        self.monitor = HeadPoseMonitor()
        points = patch.object(core, "extract_head_points", return_value=object())
        pose = patch.object(core, "estimate_head_pose")
        points.start()
        self.addCleanup(points.stop)
        self.pose = pose.start()
        self.addCleanup(pose.stop)

    def frame(self, yaw=0, pitch=179):
        self.pose.return_value = dict(yaw=yaw, pitch=pitch, roll=0)
        return self.monitor.update(object(), 640, 480)

    def test_automatic_calibration_with_wraparound_noise_and_brief_loss(self):
        for i in range(50):
            if i == 20:
                self.monitor.update(None, 640, 480)
            result = self.frame(30 if i % 10 == 0 else 0, (-1) ** i * 179)
            if i < 49:
                self.assertFalse(result["calibrated"])
        self.assertTrue(result["calibrated"])
        self.assertEqual(result["direction"], "LOOKING FORWARD")
        self.assertLessEqual(abs(result["pitch"]), 2)
        for _ in range(core.SMOOTHING_FRAMES):
            result = self.frame(yaw=30)
        self.assertIn(result["horizontal"], ("TURNED LEFT", "TURNED RIGHT"))

    def test_motion_then_automatic_recovery_and_optional_reset(self):
        for i in range(80):
            self.assertFalse(self.frame(yaw=(-1) ** i * 20)["calibrated"])
        for _ in range(core.CALIBRATION_FRAMES):
            result = self.frame()
        self.assertTrue(result["calibrated"])
        self.monitor.start_calibration()
        self.assertFalse(self.monitor.calibrated)
        self.assertEqual(self.frame()["calibration_progress"], 1)

    def test_recovers_from_recurring_pose_spikes_without_manual_reset(self):
        for i in range(60):
            result = self.frame(yaw=35 if i % 4 == 0 else 2)
        self.assertTrue(result["calibrated"])
        self.assertEqual(result["direction"], "LOOKING FORWARD")
        for yaw, expected in [(30, "TURNED RIGHT"), (-30, "TURNED LEFT")]:
            for _ in range(core.SMOOTHING_FRAMES):
                result = self.frame(yaw=yaw)
            self.assertEqual(result["horizontal"], expected)

    def test_missing_pose_is_visible_during_startup(self):
        self.pose.return_value = None
        result = self.monitor.update(object(), 640, 480)
        self.assertEqual(result["direction"], "POSE UNAVAILABLE")
        self.assertFalse(result["calibrated"])

    def test_long_face_loss_discards_partial_calibration(self):
        for _ in range(30):
            self.frame()
        for _ in range(core.STABILITY_FRAMES):
            self.monitor.update(None, 640, 480)
        self.assertEqual(self.frame()["calibration_progress"], 1)
