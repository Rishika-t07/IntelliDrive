import unittest
from unittest.mock import Mock, patch

from ai_engine.driver_alert import DriverAlerts, play_warning, VOICE_DIR, PROMPT_NAMES
import wave


class AlertTest(unittest.TestCase):
    def test_installed_prompts_and_routing(self):
        sound = Mock(SND_FILENAME=4, SND_ASYNC=2, SND_NODEFAULT=8)
        with patch("ai_engine.driver_alert.winsound", sound):
            for name in PROMPT_NAMES:
                with wave.open(str(VOICE_DIR / (name + ".wav")), "rb") as clip:
                    self.assertTrue(any(clip.readframes(clip.getnframes())))
            for label, name in [("Look forward", "forward"), ("Phone detected", "phone"),
                                ("Face not visible", "face"),
                                ("CRITICAL - Eyes closed", "eyes")]:
                DriverAlerts().voice.warning(label, label.startswith("CRITICAL"))
                sound.PlaySound.assert_called_with(str(VOICE_DIR / (name + ".wav")), 14)
            for name in ("countdown", "simulated", "cancelled"):
                DriverAlerts().voice.emergency(name)
                sound.PlaySound.assert_called_with(str(VOICE_DIR / (name + ".wav")), 14)

    def test_pending_warning_retries_after_speech(self):
        alerts = DriverAlerts()
        with patch.object(alerts.voice, "warning", side_effect=[False, True]) as speak:
            for i in range(5):
                alerts.update(i / 2, {"eye_state": "CLOSED"}, self.head, self.phone, None)
            self.assertEqual(speak.call_count, 2)

    def test_emergency_voice_priority_and_fallback(self):
        alerts = DriverAlerts()
        sound = Mock(SND_FILENAME=4, SND_ASYNC=2, SND_ALIAS=1, SND_NODEFAULT=8)
        with patch("ai_engine.driver_alert.winsound", sound), patch("wave.open") as reader:
            clip = reader.return_value.__enter__.return_value
            clip.getnframes.return_value = 48000
            clip.getframerate.return_value = 24000
            alerts.voice.emergency("simulated")
            alerts.voice.warning("Look forward", False)
            self.assertEqual(sound.PlaySound.call_count, 1)
            self.assertTrue(sound.PlaySound.call_args.args[0].endswith("simulated.wav"))
            reader.side_effect = FileNotFoundError
            alerts.voice.emergency("simulated")
            sound.PlaySound.assert_called_with("SystemAsterisk", 3)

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
