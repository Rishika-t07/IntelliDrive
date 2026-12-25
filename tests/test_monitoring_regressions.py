import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

from ai_engine.attention_score import calculate_attention_score
from ai_engine.combined_pipeline import (
    detect_phone_for_pipeline,
    draw_dashboard,
    eye_status_label,
    process_phone_frame,
    PANEL_HEIGHT,
    PANEL_WIDTH,
)
from ai_engine.drowsiness_detection import DrowsinessDetector
from ai_engine.phone_detection import PhoneTracker, detect_phone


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
    box = [100, 100, 160, 200]
    confidence = 0.91

    def __init__(self):
        self.calls = 0

    def predict(self, **kwargs):
        self.calls += 1
        coordinates = type(
            "Coordinates",
            (),
            {
                "cpu": lambda self: self,
                "numpy": lambda coordinates: np.array(self.box),
            },
        )()
        box = SimpleNamespace(
            conf=np.array([self.confidence]),
            xyxy=[coordinates],
        )
        return [SimpleNamespace(boxes=[box])]


class MonitoringRegressionsTest(unittest.TestCase):
    def test_dashboard_names_the_closed_eye_without_counting_a_blink(self):
        detector = DrowsinessDetector(smoothing_samples=1)
        for i, (left, right, label) in enumerate([
            (0.30, 0.30, "EYES OPEN"),
            (0.12, 0.30, "LEFT EYE CLOSED"),
            (0.30, 0.12, "RIGHT EYE CLOSED"),
            (0.30, 0.30, "EYES OPEN"),
            (None, None, "UNCERTAIN"),
            (0.12, 0.12, "BOTH EYES CLOSED"),
        ]):
            data = detector.update(left, right, timestamp=i * 0.2)
            self.assertEqual(eye_status_label(data), label)
            self.assertEqual(data["blink_count"], 0)
            self.assertFalse(data["prolonged_closure"])
            if label in ("LEFT EYE CLOSED", "RIGHT EYE CLOSED"):
                self.assertEqual(data["eye_state"], "ONE_EYE_CLOSED")

    def test_intermittent_handset_on_either_side(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        model = DetectionPredictionModel()
        model.confidence = 0.549
        for x in (365, 175):
            tracker = PhoneTracker()
            model.box = [x, 240, x + 100, 438]
            for i, visible in enumerate((True, False, True, False, True, False)):
                _, status = process_phone_frame(
                    model if visible else EmptyPredictionModel(), frame, i / 10, tracker)
                self.assertEqual(status["confirmed"], i == 4)

    def test_sparse_or_weak_handset_hits_do_not_confirm(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        model = DetectionPredictionModel()
        model.box = [365, 240, 465, 438]
        for model.confidence, interval in ((0.549, 0.2), (0.25, 0.1)):
            tracker = PhoneTracker()
            for i in range(5):
                _, status = process_phone_frame(
                    model if i % 2 == 0 else EmptyPredictionModel(), frame, i * interval, tracker)
                self.assertFalse(status["confirmed"])

    def test_close_portrait_phone_needs_three_hits(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        model = DetectionPredictionModel()
        for box, confidence in [([343, 145, 493, 426], 0.37),
                                ([343, 145, 475, 451], 0.16)]:
            model.box, model.confidence = box, confidence
            tracker = PhoneTracker()
            for i in range(3):
                _, status = process_phone_frame(model, frame, i / 10, tracker)
                self.assertEqual(status["candidate_count"], 1)
                self.assertEqual(status["confirmed"], i == 2)
            _, status = process_phone_frame(EmptyPredictionModel(), frame, 0.3, tracker)
            self.assertFalse(status["confirmed"])

    def test_weak_small_or_broad_objects_are_still_rejected(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        model = DetectionPredictionModel()
        model.confidence = 0.16
        for box in ([100, 100, 155, 215], [100, 100, 300, 340]):
            model.box = box
            self.assertEqual(detect_phone_for_pipeline(model, frame), [])

    def test_partial_phone_needs_three_hits_and_watch_is_rejected(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        model = DetectionPredictionModel()
        for box, confidence in [([402, 247, 456, 356], 0.251),
                                ([265, 207, 354, 438], 0.417)]:
            tracker = PhoneTracker()
            model.box, model.confidence = box, confidence
            for i in range(3):
                _, status = process_phone_frame(model, frame, i / 10, tracker)
                self.assertTrue(status["available"])
                self.assertEqual(status["confirmed"], i == 2)
        model.box, model.confidence = [440, 220, 570, 310], 0.747
        self.assertEqual(detect_phone_for_pipeline(model, frame), [])

    def test_repeated_weak_hand_or_watch_never_becomes_a_phone(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        model = DetectionPredictionModel()
        tracker = PhoneTracker()
        for i in range(30):
            model.confidence = (0.563, 0.587, 0.555)[i % 3]
            boxes, data = process_phone_frame(model, frame, i / 10, tracker)
            self.assertTrue(data["available"])
            self.assertEqual(boxes, [])
            self.assertFalse(data["confirmed"])
            self.assertEqual(data["total_events"], 0)

        model.confidence = 0.91
        for t in (3.0, 3.1):
            _, data = process_phone_frame(model, frame, t, tracker)
        self.assertTrue(data["confirmed"])
        model.confidence = 0.563
        boxes, data = process_phone_frame(model, frame, 3.2, tracker)
        self.assertFalse(data["confirmed"])
        self.assertEqual(boxes, [])

    def test_close_watch_with_straps_and_similar_phone_boxes(self):
        model = DetectionPredictionModel()
        model.confidence = 0.555
        model.box = [420, 350, 612, 434]
        frame = np.full((480, 640, 3), (125, 145, 210), dtype=np.uint8)
        for angle in (-18, 0, 20):
            frame[:] = (125, 145, 210)
            def rectangle(size, color):
                corners = cv2.boxPoints(((510, 390), size, angle))
                cv2.fillConvexPoly(frame, corners.astype(np.int32), color)
            rectangle((44, 44), (240, 240, 240))
            self.assertEqual(len(detect_phone_for_pipeline(model, frame)), 1)
            rectangle((180, 40), (35, 30, 30))
            rectangle((44, 44), (240, 240, 240))
            tracker = PhoneTracker()
            for i in range(12):
                boxes, data = process_phone_frame(model, frame, i / 10, tracker)
                self.assertTrue(data["available"])
                self.assertEqual(boxes, [])
                self.assertFalse(data["confirmed"])
            self.assertEqual(tracker.total_events, 0)
            rectangle((160, 60), (240, 240, 240))
            self.assertEqual(len(detect_phone(model, frame)), 1)

    def test_watch_like_box_never_starts_phone_track(self):
        model = DetectionPredictionModel()
        # Approximate screenshot geometry after undoing dashboard scaling.
        model.box = [450, 416, 543, 480]
        model.confidence = 0.587
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        tracker = PhoneTracker()
        self.assertEqual(detect_phone(model, frame), [])
        for i in range(20):
            detections, status = process_phone_frame(model, frame, i / 10, tracker)
            self.assertTrue(status["available"])
            self.assertEqual(detections, [])
            self.assertFalse(status["confirmed"])
        self.assertEqual(tracker.total_events, 0)

    def test_phone_candidates_survive_compact_box_filter(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        model = DetectionPredictionModel()
        for box, confidence in [
            ([100, 100, 145, 190], 0.587),
            ([100, 100, 190, 145], 0.587),
            ([100, 100, 180, 170], 0.91),
            ([100, 100, 250, 240], 0.587),
        ]:
            model.box, model.confidence = box, confidence
            for detect in (detect_phone, detect_phone_for_pipeline):
                self.assertEqual(len(detect(model, frame)), 1)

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
            "SIMULATED SOS | This session: 0 | Saved total: 1",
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
            sos_count=0,
            saved_sos=1,
            warning="Look forward",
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
