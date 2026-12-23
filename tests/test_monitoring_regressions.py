import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

from ai_engine.attention_score import calculate_attention_score
from ai_engine.combined_pipeline import (
    detect_phone_for_pipeline,
    draw_dashboard,
    process_phone_frame,
    PANEL_HEIGHT,
    PANEL_WIDTH,
)
from ai_engine.drowsiness_detection import DrowsinessDetector
from ai_engine.phone_detection import PhoneTracker


class EmptyPredictionModel:
    def __init__(self):
        self.predict_kwargs = None

    def predict(self, **kwargs):
        self.predict_kwargs = kwargs
        return [type("Result", (), {"boxes": None})()]


class FailingPredictionModel:
    def predict(self, **kwargs):
        raise TypeError("unexpected keyword argument 'augment'")


class DetectionPredictionModel:
    def __init__(self):
        self.calls = 0

    def predict(self, **kwargs):
        self.calls += 1
        coordinates = type(
            "Coordinates",
            (),
            {
                "cpu": lambda self: self,
                "numpy": lambda self: np.array([100, 100, 160, 200]),
            },
        )()
        box = SimpleNamespace(
            conf=np.array([0.91]),
            xyxy=[coordinates],
        )
        return [SimpleNamespace(boxes=[box])]


class MonitoringRegressionsTest(unittest.TestCase):
    def test_phone_prediction_does_not_pass_optional_augmentation(self):
        model = EmptyPredictionModel()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        self.assertEqual(detect_phone_for_pipeline(model, frame), [])
        self.assertNotIn("augment", model.predict_kwargs)

    def test_phone_inference_failure_is_reported_as_unavailable(self):
        tracker = PhoneTracker()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        with patch("builtins.print"):
            detections, status = process_phone_frame(
                FailingPredictionModel(),
                frame,
                1.0,
                tracker,
            )

        self.assertEqual(detections, [])
        self.assertFalse(status["available"])
        self.assertIn("augment", status["error"])
        self.assertEqual(status["candidate_count"], 0)
        self.assertEqual(tracker.total_events, 0)

    def test_no_candidate_is_distinct_from_unavailable(self):
        tracker = PhoneTracker()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        detections, status = process_phone_frame(
            EmptyPredictionModel(),
            frame,
            1.0,
            tracker,
        )

        self.assertEqual(detections, [])
        self.assertTrue(status["available"])
        self.assertFalse(status["confirmed"])

    def test_phone_tracker_confirms_repeated_sampled_detections(self):
        tracker = PhoneTracker()
        model = DetectionPredictionModel()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        first_detections, first_status = process_phone_frame(
            model,
            frame,
            1.0,
            tracker,
        )
        second_detections, second_status = process_phone_frame(
            model,
            frame,
            1.1,
            tracker,
        )

        self.assertEqual(len(first_detections), 1)
        self.assertFalse(first_status["confirmed"])
        self.assertEqual(len(second_detections), 1)
        self.assertTrue(second_status["confirmed"])
        self.assertEqual(model.calls, 2)

    def test_asymmetric_eye_calibration_counts_bilateral_blink(self):
        detector = DrowsinessDetector(smoothing_samples=1)
        detector.calibrate(
            [0.30] * 10,
            [0.12] * 10,
            left_open_samples=[0.27] * 10,
            right_open_samples=[0.33] * 10,
            left_closed_samples=[0.08] * 10,
            right_closed_samples=[0.16] * 10,
        )

        closed = detector.update(0.14, 0.20, timestamp=1.0)
        opened = detector.update(0.27, 0.33, timestamp=1.12)

        self.assertEqual(closed["eye_state"], "CLOSED")
        self.assertEqual(opened["eye_state"], "OPEN")
        self.assertEqual(opened["blink_count"], 1)
        self.assertTrue(opened["blink_detected"])
        self.assertNotEqual(
            opened["left_close_threshold"],
            opened["right_close_threshold"],
        )

    def test_prolonged_closure_remains_detected_not_counted_as_blink(self):
        detector = DrowsinessDetector(
            smoothing_samples=1,
            min_blink_duration=0.05,
            max_blink_duration=0.80,
            prolonged_closure_seconds=1.0,
        )
        detector.calibrate([0.30] * 10, [0.10] * 10)

        detector.update(0.10, 0.10, timestamp=1.0)
        prolonged = detector.update(0.10, 0.10, timestamp=2.05)
        reopened = detector.update(0.30, 0.30, timestamp=2.10)

        self.assertTrue(prolonged["prolonged_closure"])
        self.assertEqual(reopened["blink_count"], 0)

    def test_perclos_percentage_penalty_boundaries(self):
        for percent, penalty in (
            (None, 0), (0, 0), (0.5, 0), (1, 0), (1.01, 0),
            (24.99, 0), (25, 20), (39.99, 20), (40, 30), (100, 30),
        ):
            with self.subTest(percent=percent):
                score = calculate_attention_score({"perclos": percent})
                self.assertEqual(score["penalties"]["drowsiness"], penalty)
                self.assertEqual(score["attention_score"], 100 - penalty)

    def test_attention_score_reports_unavailable_phone_input(self):
        score = calculate_attention_score(
            drowsiness_output={"eyes_closed": False},
            head_pose_output={
                "face_detected": True,
                "pose_available": True,
                "calibrated": True,
            },
            phone_detection_available=False,
        )

        self.assertEqual(score["penalties"]["phone_usage"], 0)
        self.assertIn(
            "Phone detection unavailable; phone risk not scored",
            score["reasons"],
        )

    def test_dashboard_preserves_camera_and_panel_content(self):
        frame = np.arange(480 * 640 * 3, dtype=np.uint8).reshape(480, 640, 3)
        expected_labels = (
            "EAR limits L:", "EAR limits R:",
            "Status: A processing error that must remain visible.",
            "O: Open eyes", "R: Reset all",
        )
        rendered = {}
        put_text = cv2.putText

        def record_label(panel, text, origin, font, scale, color, thickness, line_type):
            result = put_text(panel, text, origin, font, scale, color, thickness, line_type)
            for label in expected_labels:
                if text.startswith(label):
                    x, y = origin
                    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
                    self.assertGreaterEqual(min(x, y - height), 0)
                    self.assertLessEqual(x + width, PANEL_WIDTH)
                    self.assertLess(y + baseline, PANEL_HEIGHT)
                    area = np.s_[y - height:y + baseline + 1, x:x + width]
                    rendered[label] = (area, panel[area].copy())
            return result

        mock_text = patch.object(cv2, "putText", side_effect=record_label)
        mock_text.start()
        self.addCleanup(mock_text.stop)
        eye_detector = DrowsinessDetector(smoothing_samples=1)
        eye_detector.calibrate([0.30] * 10, [0.10] * 10)
        eye_data = eye_detector.update(0.30, 0.30, timestamp=1.0)
        dashboard = draw_dashboard(
            frame,
            eye_data=eye_data,
            head_data={
                "face_detected": True,
                "pose_available": True,
                "calibrated": True,
                "direction": "LOOKING FORWARD",
                "horizontal": "FORWARD",
                "vertical": "LEVEL",
                "tilt": "STRAIGHT",
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
            },
            phone_data={
                "available": True,
                "error": None,
                "confirmed": False,
                "candidate_count": 1,
                "unique_phones": 0,
                "total_events": 0,
                "frame_shape": frame.shape,
            },
            phone_detections=[{
                "box": (120, 100, 180, 210),
                "confidence": 0.91,
            }],
            score_data={
                "attention_score": 100,
                "risk_level": "LOW",
            },
            open_count=0,
            closed_count=0,
            calibration_mode=None,
            message="Waiting for calibration.",
            fps=0.0,
            error_message="A processing error that must remain visible.",
        )

        camera_height = 640
        camera_width = frame.shape[1] * camera_height // frame.shape[0]
        self.assertEqual(dashboard.shape, (720, camera_width + 620, 3))
        np.testing.assert_array_equal(
            dashboard[:camera_height, :camera_width],
            cv2.resize(frame, (camera_width, camera_height)),
        )
        self.assertFalse(dashboard[camera_height:, :camera_width].any())

        # Later drawing operations (especially separators) must preserve the labels.
        panel = dashboard[:, camera_width:]
        self.assertCountEqual(rendered, expected_labels)
        for label, (area, pixels) in rendered.items():
            np.testing.assert_array_equal(panel[area], pixels, err_msg=label)


if __name__ == "__main__":
    unittest.main()
