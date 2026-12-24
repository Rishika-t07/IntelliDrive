import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ai_engine import combined_pipeline as pipeline
from ai_engine.driver_alert import DriverAlerts


class AutomaticEyeTest(unittest.TestCase):
    def test_live_loop_without_calibration_keys(self):
        def mock(name):
            return self.enterContext(patch.object(pipeline, name))

        path = Path(self.enterContext(TemporaryDirectory())) / "data" / "events.sqlite3"
        logger = pipeline.EventLog
        mock("EventLog").side_effect = lambda: logger(path)
        mock("DriverAlerts").return_value = DriverAlerts(notify=lambda urgent: None)
        camera = mock("Camera").return_value
        camera.read.return_value = True, np.zeros((48, 64, 3), np.uint8)
        mock("load_model").return_value = None
        head = mock("HeadPoseMonitor").return_value
        head.update.return_value = dict(calibrated=True, face_detected=True, pose_available=True)
        detect = mock("create_face_landmarker").return_value.detect_for_video
        face = SimpleNamespace(face_landmarks=[[object()]])
        detect.side_effect = [face] * 7 + [SimpleNamespace(face_landmarks=[]), face]
        mock("extract_eye_points").return_value = {"left": [], "right": []}
        mock("draw_eye_landmarks")
        ears = [0.30, 0.12, 0.30, 0.12, 0.12, 0.12, None, 0.30]
        mock("calculate_ear").side_effect = [value for value in ears for _ in range(2)]
        clock = mock("time")
        clock.monotonic.side_effect = [0, 0.1, 0.3, 1, 1.5, 2.1, 2.2, 2.3, 2.4]
        clock.perf_counter.return_value = 0
        clock.perf_counter_ns.return_value = 0
        ui = mock("cv2")
        ui.cvtColor.side_effect = lambda frame, code: frame
        ui.waitKey.side_effect = [-1] * 8 + [ord("q")]
        dashboard = mock("draw_dashboard")

        pipeline.main()
        frames = [call.args for call in dashboard.call_args_list]
        self.assertEqual(frames[0][1]["eye_state"], "OPEN")
        self.assertFalse(frames[0][1]["calibrated"])
        self.assertEqual(frames[0][5]["attention_score"], 100)
        self.assertEqual(frames[2][1]["blink_count"], 1)
        self.assertTrue(frames[5][1]["prolonged_closure"])
        self.assertEqual(frames[6][1]["eye_state"], "UNCERTAIN")
        self.assertIsNone(frames[6][5])
        self.assertIsNone(frames[7][1])
        self.assertEqual(frames[8][1]["eye_state"], "OPEN")
        self.assertTrue(path.is_file())
        db = sqlite3.connect(path)
        self.addCleanup(db.close)
        self.assertEqual(db.execute("SELECT event_type, outcome FROM events").fetchall(),
                         [("CRITICAL - Eyes closed", "interrupted")])
