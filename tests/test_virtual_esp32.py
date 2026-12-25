import json
import unittest

import numpy as np

from ai_engine.emergency import EmergencySimulation
from ai_engine.virtual_esp32 import Outputs, draw_indicators, simulate


class VirtualBoardTest(unittest.TestCase):
    def setUp(self):
        self.sos = EmergencySimulation()
        self.phone = {"available": True}
        self.score = {"risk_level": "LOW"}

    def read(self, now, warning=None):
        return simulate(now, self.sos, warning, self.score, self.phone)

    def test_indicators(self):
        self.assertEqual(self.read(0), Outputs("NORMAL", green=True))
        self.assertTrue(self.read(1, "Look forward").yellow)
        self.assertTrue(self.read(2, "Phone detected").yellow)
        self.score = None
        self.assertEqual(self.read(3), Outputs("WAITING"))
        self.assertEqual(self.read(4, "CRITICAL - Eyes closed"),
                         Outputs("DROWSINESS", red=True, buzzer=True))

    def test_flash_only_during_active_simulated_sos(self):
        for step in range(21):
            self.sos.update(step / 2, {"eye_state": "CLOSED"}, self.score)
            if step == 10:
                self.assertEqual(self.read(5), Outputs("COUNTDOWN", red=True, buzzer=True))
        self.assertEqual(self.read(10), Outputs("SOS SIMULATED", yellow=True, red=True, buzzer=True))
        self.assertEqual(self.read(10.5), Outputs("SOS SIMULATED", buzzer=True))
        for now in (10.5, 11, 11.5):
            self.sos.update(now, {"eye_state": "OPEN"}, self.score)
        self.assertEqual(self.sos.simulated_count, 1)
        self.assertEqual(self.read(11.5), Outputs("NORMAL", green=True))

    def test_render_and_serial_format(self):
        outputs = self.read(0)
        frame = outputs.serial_frame()
        self.assertTrue(frame.endswith(b"\n"))
        self.assertTrue(json.loads(frame)["green"])
        for width in (480, 853):
            camera = np.zeros((720, width, 3), dtype=np.uint8)
            draw_indicators(camera[640:], outputs)
            self.assertFalse(camera[:640].any())
            self.assertTrue(camera[640:].any())
