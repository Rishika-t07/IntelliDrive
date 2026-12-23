import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ai_engine import combined_pipeline as pipeline


class AutomaticEyeTest(unittest.TestCase):
    def test_live_loop_without_calibration_keys(self):
        def mock(name):
            return self.enterContext(patch.object(pipeline, name))

        camera = mock("Camera").return_value
        camera.read.return_value = True, np.zeros((48, 64, 3), np.uint8)
        mock("load_model").return_value = None
        head = mock("HeadPoseMonitor").return_value
        head.update.return_value = dict(calibrated=True, face_detected=True, pose_available=True)
        detect = mock("create_face_landmarker").return_value.detect_for_video
        face = SimpleNamespace(face_landmarks=[[object()]])
        detect.side_effect = [face] * 6 + [SimpleNamespace(face_landmarks=[]), face]
        mock("extract_eye_points").return_value = {"left": [], "right": []}
        mock("draw_eye_landmarks")
        ears = [0.30, 0.12, 0.30, 0.12, 0.12, None, 0.30]
        mock("calculate_ear").side_effect = [value for value in ears for _ in range(2)]
        clock = mock("time")
        clock.monotonic.side_effect = [0, 0.1, 0.3, 1, 2.1, 2.2, 2.3, 2.4]
        clock.perf_counter.return_value = 0
        clock.perf_counter_ns.return_value = 0
        ui = mock("cv2")
        ui.cvtColor.side_effect = lambda frame, code: frame
        ui.waitKey.side_effect = [-1] * 7 + [ord("q")]
        dashboard = mock("draw_dashboard")

        pipeline.main()
        frames = [call.args for call in dashboard.call_args_list]
        self.assertEqual(frames[0][1]["eye_state"], "OPEN")
        self.assertFalse(frames[0][1]["calibrated"])
        self.assertEqual(frames[0][5]["attention_score"], 100)
        self.assertEqual(frames[2][1]["blink_count"], 1)
        self.assertTrue(frames[4][1]["prolonged_closure"])
        self.assertEqual(frames[5][1]["eye_state"], "UNCERTAIN")
        self.assertIsNone(frames[5][5])
        self.assertIsNone(frames[6][1])
        self.assertEqual(frames[7][1]["eye_state"], "OPEN")
