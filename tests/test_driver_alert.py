import unittest
from unittest.mock import Mock, patch

from ai_engine.driver_alert import DriverAlerts, play_warning


class AlertTest(unittest.TestCase):
    def setUp(self):
        self.sounds = []
        self.alerts = DriverAlerts(self.sounds.append)
        self.head = dict(face_detected=True, pose_available=True, calibrated=True)
        self.phone = dict(available=True, confirmed=False)

    def frame(self, t, state="OPEN", risk="LOW", manual=False):
        return self.alerts.update(
            t, {"eye_state": state}, self.head, self.phone, {"risk_level": risk}, manual
        )

    def test_blink_closure_priority_and_recovery(self):
        self.assertIsNone(self.frame(0, "CLOSED"))
        self.assertIsNone(self.frame(0.2))
        self.phone["confirmed"] = True
        for t in (0.5, 1):
            self.assertIsNone(self.frame(t, "CLOSED"))
        self.assertIn("Eyes closed", self.frame(1.5, "CLOSED", "CRITICAL"))
        self.assertEqual(self.sounds, [True])
        self.assertEqual(self.frame(2), "Phone detected")
        self.phone["confirmed"] = False
        self.assertIsNone(self.frame(2.5))

    def test_head_persistence_and_cooldown(self):
        self.head["distracted"] = True
        for i in range(17):
            result = self.frame(i / 2)
            self.assertEqual(result, "Look forward" if i >= 4 else None)
        self.assertEqual(self.sounds, [False, False])

    def test_missing_face_without_score(self):
        for i in range(5):
            result = self.alerts.update(i / 2, None, {}, {}, None)
        self.assertEqual(result, "Face not visible")
        self.assertIsNone(self.frame(2.5))

    def test_manual_calibration_and_unavailable_phone_are_silent(self):
        self.phone.update(confirmed=True, available=False)
        for i in range(8):
            self.assertIsNone(self.frame(i / 2, "CLOSED", manual=True))
        for i in range(8, 16):
            self.assertIsNone(self.frame(i / 2))
        self.assertEqual(self.sounds, [])

    def test_interrupted_observations_restart_timers(self):
        self.frame(0, "CLOSED")
        self.assertIsNone(self.frame(3, "CLOSED"))
        self.alerts.reset()
        self.assertIsNone(self.frame(3.5, "CLOSED"))
        self.assertIsNone(self.frame(4, "CLOSED"))

    def test_score_escalation_and_critical_repeat(self):
        for i in range(7):
            result = self.frame(i / 2, risk="HIGH")
        self.assertEqual(result, "Low attention score")
        for i in range(7, 14):
            result = self.frame(i / 2, risk="CRITICAL")
        self.assertIn("CRITICAL", result)
        self.assertEqual(self.sounds, [False, True, True])

    def test_windows_audio_is_asynchronous(self):
        audio = Mock(SND_ALIAS=1, SND_ASYNC=2)
        with patch("ai_engine.driver_alert.winsound", audio):
            play_warning(True)
        audio.PlaySound.assert_called_once_with("SystemHand", 3)
