
"""IntelliDrive combined driver-monitoring pipeline.

Uses one webcam and one MediaPipe FaceLandmarker for eye, head and phone AI.

Controls:
O = Open-eye calibration
C = Closed-eye calibration
N = Recalibrate head position
R = Reset all calibration and tracking
Q = Quit
"""

import time
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np

from ai_engine.camera import Camera
from ai_engine.driver_alert import DriverAlerts
from ai_engine.event_log import EventLog
from ai_engine.emergency import EmergencySimulation
from ai_engine.notifications import contact_label, preview
from ai_engine.drowsiness_detection import DrowsinessDetector
from ai_engine.eye_detection import extract_eye_points, draw_eye_landmarks
from ai_engine.ear_calculation import calculate_ear
from ai_engine.head_pose import create_face_landmarker
from ai_engine.head_pose_monitor import HeadPoseMonitor
from ai_engine import phone_detection
from ai_engine.phone_detection import load_model, PhoneTracker
from ai_engine.attention_score import calculate_attention_score


WINDOW_NAME = "IntelliDrive - Combined Driver Monitoring"

# Faster eye calibration
CALIBRATION_SAMPLES = 30

# Dashboard layout
PANEL_WIDTH = 620
CAMERA_DISPLAY_HEIGHT = 640
PANEL_HEIGHT = 720

# Phone detection
PHONE_INFERENCE_INTERVAL = 2
PHONE_CONFIDENCE_THRESHOLD = 0.20
PHONE_IMAGE_SIZE = phone_detection.IMAGE_SIZE


def create_eye_detector():
    """Configure faster blink response for the combined pipeline."""

    return DrowsinessDetector(
        smoothing_samples=1,
        min_blink_duration=0.05,
        max_blink_duration=0.80,
        prolonged_closure_seconds=1.0,
    )


def safe_value(value, digits=2):

    if value is None:
        return "N/A"

    try:
        number = float(value)

        return (
            f"{number:.{digits}f}"
            if np.isfinite(number)
            else "N/A"
        )

    except (TypeError, ValueError):
        return "N/A"


def detect_phone_for_pipeline(model, frame):
    """Phone detection with a lower candidate threshold."""

    results = model.predict(
        source=frame,
        imgsz=PHONE_IMAGE_SIZE,
        conf=PHONE_CONFIDENCE_THRESHOLD,
        iou=phone_detection.IOU_THRESHOLD,
        classes=[phone_detection.PHONE_CLASS_ID],
        max_det=phone_detection.MAX_DETECTIONS,
        verbose=False,
    )

    detections = []

    frame_height, frame_width = frame.shape[:2]

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            confidence = float(box.conf[0])

            coordinates = box.xyxy[0].cpu().numpy()

            x1, y1, x2, y2 = map(int, coordinates)

            x1 = max(0, min(x1, frame_width - 1))
            y1 = max(0, min(y1, frame_height - 1))
            x2 = max(0, min(x2, frame_width - 1))
            y2 = max(0, min(y2, frame_height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            if phone_detection.is_watch_like((x1, y1, x2, y2), confidence, frame):
                continue

            detections.append({
                "class_name": "Mobile Phone",
                "confidence": confidence,
                "box": (x1, y1, x2, y2),
            })

    return phone_detection.remove_duplicate_detections(
        detections
    )


def unavailable_phone_data(error, total_events=0):
    """Represent phone detection failure without implying no phone exists."""

    return {
        "available": False,
        "error": str(error),
        "confirmed": False,
        "confirmed_ids": set(),
        "confirmed_tracks": [],
        "unique_phones": 0,
        "candidate_count": 0,
        "total_events": total_events,
    }


def process_phone_frame(model, frame, timestamp, tracker):
    """Run phone inference independently from the other monitoring systems."""

    try:
        detections = detect_phone_for_pipeline(model, frame)
        phone_data = tracker.update(
            detections,
            timestamp,
            frame.shape
        )
        associate_phone_tracks(detections, tracker)
    except Exception as error:
        print("[ERROR] Phone detection unavailable:", repr(error))
        return (
            [],
            unavailable_phone_data(error, tracker.total_events),
        )

    phone_data["available"] = True
    phone_data["error"] = None
    phone_data["frame_shape"] = frame.shape

    return detections, phone_data


def associate_phone_tracks(detections, tracker):
    """Attach track IDs to detections for the existing drawing function."""

    for detection in detections:

        best_track = None
        best_iou = 0.0

        for track in tracker.tracks.values():

            overlap = phone_detection.calculate_iou(
                detection["box"],
                track["box"]
            )

            if overlap > best_iou:
                best_iou = overlap
                best_track = track

        detection["track_id"] = (
            best_track["id"]
            if best_track is not None and best_iou > 0.05
            else None
        )


def wrap_text(
    panel,
    text,
    x,
    y,
    max_width,
    color,
    scale=0.36,
    thickness=1,
    line_height=19,
    max_lines=2
):
    """Wrap text according to actual pixel width."""

    font = cv2.FONT_HERSHEY_SIMPLEX

    words = str(text).split()

    lines = []
    current = ""

    for word in words:

        candidate = (
            word if not current
            else current + " " + word
        )

        width = cv2.getTextSize(
            candidate,
            font,
            scale,
            thickness
        )[0][0]

        if width <= max_width:

            current = candidate

        else:

            if current:
                lines.append(current)

            current = word

    if current:
        lines.append(current)

    if len(lines) > max_lines:

        lines = lines[:max_lines]

        last = lines[-1]

        while last and cv2.getTextSize(
            last + "...",
            font,
            scale,
            thickness
        )[0][0] > max_width:

            last = last[:-1]

        lines[-1] = last.rstrip() + "..."

    for line in lines:

        cv2.putText(
            panel,
            line,
            (x, y),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA
        )

        y += line_height

    return y


# =====================================================
# UPDATED DASHBOARD ONLY
# =====================================================

def eye_status_label(eye_data):
    """Describe the driver's eye state without changing detector outputs."""
    state = eye_data.get("eye_state", "UNKNOWN")
    if state == "ONE_EYE_CLOSED":
        pair = (eye_data.get("left_eye_state"), eye_data.get("right_eye_state"))
        return {
            ("CLOSED", "OPEN"): "LEFT EYE CLOSED",
            ("OPEN", "CLOSED"): "RIGHT EYE CLOSED",
        }.get(pair, "ONE EYE CLOSED")
    return {"OPEN": "EYES OPEN", "CLOSED": "BOTH EYES CLOSED"}.get(state, state)


def draw_dashboard(
    camera_frame,
    eye_data,
    head_data,
    phone_data,
    phone_detections,
    score_data,
    open_count,
    closed_count,
    calibration_mode,
    message,
    fps,
    error_message=None,
    warning=None,
    sos_summary=None,
    sos_count=None,
    saved_sos=None
):
    """Fixed-size, readable dashboard. Detection logic is not changed."""

    # Keep the camera aspect ratio and put the dashboard beside it.
    display_width = int(
        camera_frame.shape[1]
        * CAMERA_DISPLAY_HEIGHT
        / camera_frame.shape[0]
    )

    camera_view = cv2.resize(
        camera_frame,
        (display_width, CAMERA_DISPLAY_HEIGHT)
    )

    if camera_view.shape[0] < PANEL_HEIGHT:
        padded = np.zeros(
            (PANEL_HEIGHT, display_width, 3),
            dtype=np.uint8
        )
        padded[:camera_view.shape[0]] = camera_view
        camera_view = padded

    panel = np.zeros(
        (PANEL_HEIGHT, PANEL_WIDTH, 3),
        dtype=np.uint8
    )
    panel[:] = (27, 27, 27)

    white = (235, 235, 235)
    muted = (165, 165, 165)
    yellow = (0, 220, 255)
    green = (75, 225, 100)
    orange = (0, 165, 255)
    red = (70, 70, 255)
    blue = (205, 225, 255)
    separator_color = (78, 78, 78)

    margin = 18
    gap = 24
    col_width = (PANEL_WIDTH - 2 * margin - gap) // 2
    left_x = margin
    right_x = margin + col_width + gap
    full_width = PANEL_WIDTH - 2 * margin

    def text(
        value,
        px,
        py,
        color=white,
        scale=0.36,
        thickness=1,
        max_width=None,
        max_lines=2,
        line_height=19
    ):
        if max_width is None:
            max_width = full_width

        return wrap_text(
            panel,
            str(value),
            px,
            py,
            max_width,
            color,
            scale=scale,
            thickness=thickness,
            line_height=line_height,
            max_lines=max_lines
        )

    def rule(y):
        cv2.line(
            panel,
            (margin, y),
            (PANEL_WIDTH - margin, y),
            separator_color,
            1
        )

    def section_title(value, px, py, width):
        text(
            value,
            px,
            py,
            yellow,
            scale=0.43,
            thickness=1,
            max_width=width,
            max_lines=1
        )

    # HEADER
    text(
        "INTELLIDRIVE",
        margin,
        34,
        yellow,
        scale=0.67,
        thickness=2,
        max_width=260,
        max_lines=1
    )

    text(
        "AI-POWERED DRIVER MONITORING" if sos_count is None
        else f"SIMULATED SOS  |  This session: {sos_count}  |  Saved total: {saved_sos if saved_sos is not None else 'N/A'}",
        margin + 205,
        32,
        yellow if sos_count or saved_sos else white,
        scale=0.38 if sos_count is not None else 0.32,
        max_width=full_width - 205,
        max_lines=1
    )

    text(
        f"ALERT: {warning}" if warning else (sos_summary or "Real-time eye, head-position and mobile-phone monitoring"),
        margin,
        61,
        red if warning else (yellow if sos_summary else muted),
        scale=0.52 if warning else (0.41 if sos_summary else 0.34),
        thickness=2 if warning else 1,
        max_lines=1
    )

    rule(82)

    # DRIVER ATTENTION
    section_title("DRIVER ATTENTION", margin, 111, full_width)

    if score_data is None:
        text(
            "Attention score: NOT READY",
            margin,
            142,
            orange,
            scale=0.43,
            thickness=2,
            max_lines=1
        )
        text(
            "Waiting for reliable eye tracking and a calibrated head pose.",
            margin,
            169,
            orange,
            scale=0.33,
            max_lines=1
        )
    else:
        risk = score_data.get("risk_level", "UNKNOWN")
        risk_color = (
            green if risk == "LOW"
            else orange if risk == "MODERATE"
            else red
        )
        text(
            f"ATTENTION SCORE: {score_data.get('attention_score', 'N/A')} / 100",
            margin,
            143,
            risk_color,
            scale=0.46,
            thickness=2,
            max_lines=1
        )
        text(
            f"RISK LEVEL: {risk}",
            margin,
            170,
            risk_color,
            scale=0.38,
            thickness=1,
            max_lines=1
        )

    rule(191)

    # EYE AND HEAD MONITORING IN TWO COLUMNS
    section_title("EYE MONITORING", left_x, 222, col_width)
    section_title("HEAD POSITION", right_x, 222, col_width)

    # Eye monitoring column
    ey = 254
    row_gap = 22  # Keep both EAR threshold rows above the phone divider.

    if eye_data is None:
        text(
            "Status: MANUAL CALIBRATION" if calibration_mode else "Waiting for eye landmarks...",
            left_x,
            ey,
            white,
            scale=0.32,
            max_width=col_width
        )
    else:
        state = eye_data.get("eye_state", "UNKNOWN")
        text(
            f"Eye state: {eye_status_label(eye_data)}",
            left_x,
            ey,
            green if state == "OPEN" else orange,
            scale=0.35,
            max_width=col_width
        )
        ey += row_gap
        text(
            f"Left eye: {eye_data.get('left_eye_state', 'UNKNOWN')}",
            left_x,
            ey,
            white,
            scale=0.32,
            max_width=col_width
        )
        ey += row_gap
        text(
            f"Right eye: {eye_data.get('right_eye_state', 'UNKNOWN')}",
            left_x,
            ey,
            white,
            scale=0.32,
            max_width=col_width
        )
        ey += row_gap
        text(
            f"Left EAR: {safe_value(eye_data.get('left_ear'), 3)}",
            left_x,
            ey,
            blue,
            scale=0.32,
            max_width=col_width
        )
        ey += row_gap
        text(
            f"Right EAR: {safe_value(eye_data.get('right_ear'), 3)}",
            left_x,
            ey,
            blue,
            scale=0.32,
            max_width=col_width
        )
        ey += row_gap
        text(
            f"Blink count: {eye_data.get('blink_count', 0)}",
            left_x,
            ey,
            white,
            scale=0.34,
            max_width=col_width
        )
        ey += row_gap
        text(
            f"Last blink: {safe_value(eye_data.get('last_closure_duration'))} sec",
            left_x,
            ey,
            white,
            scale=0.30,
            max_width=col_width
        )
        ey += row_gap
        perclos = safe_value(eye_data.get("perclos"), 1)
        perclos_label = "Collecting" if perclos == "N/A" else f"{perclos}%"
        text(
            f"PERCLOS: {perclos_label}",
            left_x,
            ey,
            white,
            scale=0.32,
            max_width=col_width
        )
        ey += row_gap
        prolonged = bool(eye_data.get("prolonged_closure", False))
        text(
            "Prolonged closure: YES" if prolonged else "Prolonged closure: NO",
            left_x,
            ey,
            red if prolonged else green,
            scale=0.30,
            max_width=col_width
        )
        ey += row_gap
        text(
            f"EAR limits L: {safe_value(eye_data.get('left_close_threshold'), 3)} / "
            f"{safe_value(eye_data.get('left_open_threshold'), 3)}",
            left_x,
            ey,
            muted,
            scale=0.27,
            max_width=col_width
        )
        ey += 19
        text(
            f"EAR limits R: {safe_value(eye_data.get('right_close_threshold'), 3)} / "
            f"{safe_value(eye_data.get('right_open_threshold'), 3)}",
            left_x,
            ey,
            muted,
            scale=0.27,
            max_width=col_width
        )

    # Head monitoring column
    hy = 254

    if head_data is None:
        text(
            "Waiting for face landmarks...",
            right_x,
            hy,
            orange,
            scale=0.33,
            max_width=col_width
        )
    else:
        text(
            f"Main direction: {head_data.get('direction', 'UNKNOWN')}",
            right_x,
            hy,
            green,
            scale=0.32,
            max_width=col_width
        )
        hy += row_gap
        text(
            f"Horizontal: {head_data.get('horizontal', 'UNKNOWN')}",
            right_x,
            hy,
            blue,
            scale=0.31,
            max_width=col_width
        )
        hy += row_gap
        text(
            f"Vertical: {head_data.get('vertical', 'UNKNOWN')}",
            right_x,
            hy,
            blue,
            scale=0.31,
            max_width=col_width
        )
        hy += row_gap
        text(
            f"Head tilt: {head_data.get('tilt', 'UNKNOWN')}",
            right_x,
            hy,
            blue,
            scale=0.31,
            max_width=col_width
        )
        hy += row_gap
        text(
            f"Yaw: {safe_value(head_data.get('yaw'), 1)} deg",
            right_x,
            hy,
            white,
            scale=0.32,
            max_width=col_width
        )
        hy += row_gap
        text(
            f"Pitch: {safe_value(head_data.get('pitch'), 1)} deg",
            right_x,
            hy,
            white,
            scale=0.32,
            max_width=col_width
        )
        hy += row_gap
        text(
            f"Roll: {safe_value(head_data.get('roll'), 1)} deg",
            right_x,
            hy,
            white,
            scale=0.32,
            max_width=col_width
        )
        hy += row_gap
        head_calibrated = bool(head_data.get("calibrated", False))
        text(
            "Neutral calibration: COMPLETE"
            if head_calibrated
            else (
                f"Stay still: {head_data.get('calibration_progress', 0)}/"
                f"{head_data.get('calibration_required', 45)} samples"
            ),
            right_x,
            hy,
            green if head_calibrated else orange,
            scale=0.29,
            max_width=col_width
        )
        hy += row_gap
        face_present = bool(head_data.get("face_detected", False))
        text(
            "Face: DETECTED" if face_present else "Face: NOT DETECTED",
            right_x,
            hy,
            green if face_present else red,
            scale=0.31,
            max_width=col_width
        )

    # Vertical guide between columns
    cv2.line(
        panel,
        (right_x - 13, 211),
        (right_x - 13, 473),
        separator_color,
        1
    )

    rule(478)

    # PHONE DETECTION
    section_title("MOBILE PHONE DETECTION", margin, 510, full_width)

    phone_available = bool(phone_data.get("available", False))
    confirmed = bool(phone_data.get("confirmed", False))
    candidates = int(phone_data.get("candidate_count", 0))

    if not phone_available:
        phone_status = "DETECTION UNAVAILABLE"
        phone_color = orange
    elif confirmed:
        phone_status = "PHONE CONFIRMED"
        phone_color = red
    elif candidates:
        phone_status = "PHONE CANDIDATE FOUND"
        phone_color = orange
    else:
        phone_status = "NO PHONE CANDIDATE IN SAMPLED FRAME"
        phone_color = green

    text(
        f"Detection status: {phone_status}",
        margin,
        540,
        phone_color,
        scale=0.36,
        max_lines=1
    )

    text(
        f"Confirmed phones: {phone_data.get('unique_phones', 0)}   "
        f"Candidates: {candidates}",
        margin,
        567,
        white,
        scale=0.33,
        max_lines=1
    )

    confidences = [
        detection.get("confidence", 0.0)
        for detection in phone_detections
    ]
    highest = max(confidences) * 100 if confidences else None

    text(
        "Highest candidate confidence: "
        + (f"{highest:.1f}%" if highest is not None else "N/A"),
        right_x,
        567,
        blue,
        scale=0.31,
        max_width=col_width
    )

    text(
        f"Confirmed detection events: {phone_data.get('total_events', 0)}",
        margin,
        594,
        white,
        scale=0.32,
        max_lines=1
    )

    # CALIBRATION STATUS AND CONTROLS
    rule(619)

    if calibration_mode:
        step = {"open": "Open eyes", "waiting": "Press C next", "closed": "Close eyes"}
        calibration_label = (
            f"Manual calibration: {step[calibration_mode]} | "
            f"Open {open_count}/{CALIBRATION_SAMPLES} | "
            f"Closed {closed_count}/{CALIBRATION_SAMPLES}"
        )
    elif eye_data is None:
        calibration_label = "Eye monitoring: waiting for face"
    elif eye_data.get("calibrated"):
        calibration_label = "Eye monitoring: personalized EAR thresholds"
    else:
        calibration_label = "Eye monitoring: automatic (default EAR thresholds)"

    text(
        calibration_label,
        margin,
        646,
        orange if calibration_mode else white,
        scale=0.30,
        max_lines=1
    )

    status_message = error_message if error_message else message
    if warning and sos_summary and not error_message and not calibration_mode:
        status_message = sos_summary
    status_color = red if error_message else muted

    text(
        f"Status: {status_message}",
        margin,
        672,
        status_color,
        scale=0.29,
        max_lines=1
    )

    text(
        "O: Open eyes   C: Closed eyes (optional calibration)   N: Recalibrate head",
        margin,
        690,
        white,
        scale=0.29,
        max_lines=1
    )

    text(
        f"R: Reset all   Q: Quit   Processing FPS: {fps:.1f}",
        margin,
        709,
        muted,
        scale=0.28,
        max_lines=1
    )

    return np.hstack((camera_view, panel))


# =====================================================
# ORIGINAL PIPELINE - UNCHANGED
# =====================================================

def main():

    camera = Camera()
    alerts = DriverAlerts()
    emergency = EmergencySimulation()
    history = EventLog()
    recipient = contact_label()

    eye_detector = create_eye_detector()
    head_monitor = HeadPoseMonitor()
    phone_tracker = PhoneTracker()

    open_samples = []
    closed_samples = []
    open_left_samples = []
    open_right_samples = []
    closed_left_samples = []
    closed_right_samples = []

    calibration_mode = None

    message = (
        "Eyes start automatically. O then C is optional for personalized thresholds."
    )

    phone_model = None
    landmarker = None

    last_timestamp_ms = 0
    frame_index = 0

    last_phone_inference_frame = -PHONE_INFERENCE_INTERVAL

    last_phone_detections = []

    last_phone_data = unavailable_phone_data("Phone model is loading.")

    last_eye_data = None
    last_head_data = None
    last_score_data = None

    last_frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    last_error = None
    smoothed_fps = 0.0

    try:

        print("[INFO] Loading YOLO model...")
        try:
            phone_model = load_model()
            last_phone_data = unavailable_phone_data(
                "Waiting for the first phone inference."
            )
        except Exception as model_error:
            last_phone_data = unavailable_phone_data(model_error)
            print(
                "[ERROR] Phone model unavailable; continuing without it:",
                repr(model_error)
            )

        print("[INFO] Starting one shared webcam...")
        camera.start()

        print("[INFO] Creating one shared MediaPipe FaceLandmarker...")
        landmarker = create_face_landmarker()

        print("\n===== INTELLIDRIVE COMBINED AI PIPELINE =====")
        print("Optional manual calibration - O: collect 30 open-eye samples")
        print("Optional manual calibration - C: collect 30 closed-eye samples")
        print("N: recalibrate neutral head position")
        print("R: reset eye/head calibration and phone tracking")
        print("Q: quit")
        print("Phone YOLO confidence threshold:", PHONE_CONFIDENCE_THRESHOLD)
        print("=============================================\n")

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        cv2.resizeWindow(
            WINDOW_NAME,
            int(CAMERA_DISPLAY_HEIGHT * 4 / 3) + PANEL_WIDTH,
            PANEL_HEIGHT
        )

        while True:

            frame_start = time.perf_counter()
            frame_index += 1

            try:

                success, raw_frame = camera.read()

                if not success or raw_frame is None:
                    emergency.interrupt()
                    history.interrupt(time.monotonic())
                    alerts.reset()
                    eye_detector.reset_after_tracking_loss()
                    last_score_data = None

                    last_error = (
                        "Camera frame unavailable. Retrying..."
                    )

                    display = draw_dashboard(
                        last_frame,
                        last_eye_data,
                        last_head_data,
                        last_phone_data,
                        last_phone_detections,
                        last_score_data,
                        len(open_samples),
                        len(closed_samples),
                        calibration_mode,
                        message,
                        smoothed_fps,
                        last_error,
                        sos_count=emergency.simulated_count,
                        saved_sos=history.saved_sos
                    )

                    cv2.imshow(
                        WINDOW_NAME,
                        display
                    )

                    if cv2.waitKey(30) & 0xFF in (
                        ord("q"), ord("Q")
                    ):
                        break

                    time.sleep(0.03)
                    continue

                last_frame = raw_frame.copy()

                height, width = raw_frame.shape[:2]
                timestamp = time.monotonic()

                # ONE MEDIAPIPE INFERENCE
                rgb = cv2.cvtColor(
                    raw_frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                timestamp_ms = max(
                    time.perf_counter_ns() // 1_000_000,
                    last_timestamp_ms + 1
                )

                last_timestamp_ms = timestamp_ms

                face_results = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                face_landmarks = (
                    face_results.face_landmarks[0]
                    if face_results.face_landmarks
                    else None
                )

                # HEAD POSE
                last_head_data = head_monitor.update(
                    face_landmarks,
                    width,
                    height
                )

                # EYE LANDMARKS AND EAR
                left_ear = None
                right_ear = None

                annotated_frame = raw_frame.copy()

                if face_landmarks is not None:

                    eyes = extract_eye_points(
                        face_landmarks,
                        width,
                        height
                    )

                    if eyes is not None:

                        draw_eye_landmarks(
                            annotated_frame,
                            eyes
                        )

                        left_ear = calculate_ear(
                            eyes["left"]
                        )

                        right_ear = calculate_ear(
                            eyes["right"]
                        )

                valid_ears = (
                    left_ear is not None
                    and right_ear is not None
                    and 0 < left_ear <= 1
                    and 0 < right_ear <= 1
                )

                # EYE CALIBRATION
                if calibration_mode is not None and valid_ears:

                    average_ear = (
                        left_ear + right_ear
                    ) / 2.0

                    if calibration_mode == "open":

                        open_samples.append(average_ear)
                        open_left_samples.append(left_ear)
                        open_right_samples.append(right_ear)

                        if len(open_samples) >= CALIBRATION_SAMPLES:

                            open_samples = open_samples[
                                :CALIBRATION_SAMPLES
                            ]

                            calibration_mode = "waiting"

                            message = (
                                "Open-eye samples complete. Press C next."
                            )

                    elif calibration_mode == "closed":

                        closed_samples.append(average_ear)
                        closed_left_samples.append(left_ear)
                        closed_right_samples.append(right_ear)

                        if len(closed_samples) >= CALIBRATION_SAMPLES:

                            closed_samples = closed_samples[
                                :CALIBRATION_SAMPLES
                            ]

                            try:

                                calibration = eye_detector.calibrate(
                                    open_samples,
                                    closed_samples,
                                    left_open_samples=open_left_samples,
                                    right_open_samples=open_right_samples,
                                    left_closed_samples=closed_left_samples,
                                    right_closed_samples=closed_right_samples
                                )

                                message = (
                                    "Eye calibration complete. "
                                    f"Close threshold {calibration['close_threshold']:.3f}."
                                )

                                print(
                                    "[INFO] Eye calibration:",
                                    calibration
                                )

                            except ValueError as calibration_error:

                                message = (
                                    f"Using defaults. Calibration failed: {calibration_error}"
                                )

                                print("[WARNING]", message)

                                open_samples.clear()
                                closed_samples.clear()
                                open_left_samples.clear()
                                open_right_samples.clear()
                                closed_left_samples.clear()
                                closed_right_samples.clear()

                            calibration_mode = None

                # NORMAL EYE MONITORING
                # Default EAR thresholds are usable before optional personalization.
                if calibration_mode is None:

                    if face_landmarks is None:

                        eye_detector.reset_after_tracking_loss(
                            timestamp
                        )

                        last_eye_data = None

                    else:

                        last_eye_data = eye_detector.update(
                            left_ear,
                            right_ear,
                            timestamp
                        )

                else:

                    last_eye_data = None

                # PHONE DETECTION
                if (
                    phone_model is not None
                    and
                    frame_index - last_phone_inference_frame
                    >= PHONE_INFERENCE_INTERVAL
                ):

                    (
                        last_phone_detections,
                        last_phone_data
                    ) = process_phone_frame(
                        phone_model,
                        raw_frame,
                        timestamp,
                        phone_tracker
                    )

                    last_phone_inference_frame = frame_index

                # DRAW PHONE TRACKING RESULTS
                phone_detection.draw_detections(
                    annotated_frame,
                    last_phone_detections
                )

                # ATTENTION SCORE
                if (
                    last_eye_data is not None
                    and last_eye_data["eye_state"] != "UNCERTAIN"
                    and last_head_data is not None
                    and last_head_data.get("calibrated", False)
                    and last_head_data.get("face_detected", False)
                    and last_head_data.get("pose_available", False)
                ):

                    last_score_data = calculate_attention_score(
                        drowsiness_output=last_eye_data,
                        head_pose_output=last_head_data,
                        phone_detected=last_phone_data.get(
                            "confirmed",
                            False
                        ),
                        phone_detection_available=last_phone_data.get(
                            "available",
                            False
                        ),
                    )

                else:

                    last_score_data = None

                warning = alerts.update(
                    timestamp, last_eye_data, last_head_data, last_phone_data,
                    last_score_data, calibrating=calibration_mode is not None,
                )
                was_counting = emergency.deadline is not None
                if calibration_mode is not None:
                    emergency.interrupt("Interrupted - manual calibration")
                banner, outcome = emergency.update(timestamp, last_eye_data, last_score_data)
                active = alerts.active.copy()
                if emergency.deadline is not None:
                    if not was_counting:
                        alerts.voice.emergency("countdown")
                    active.add(emergency.EVENT)
                elif outcome:
                    history.finish(emergency.EVENT, timestamp, outcome)
                    alerts.voice.emergency("simulated" if outcome == "simulated" else "cancelled")
                    if outcome == "simulated":
                        print(preview(recipient, datetime.now().astimezone()))
                elif was_counting:
                    alerts.voice.emergency("cancelled")
                history.update(timestamp, active, alerts.observable, last_score_data)

                # FPS
                elapsed = max(
                    time.perf_counter() - frame_start,
                    0.0001
                )

                current_fps = 1.0 / elapsed

                smoothed_fps = (
                    current_fps
                    if smoothed_fps == 0
                    else 0.8 * smoothed_fps + 0.2 * current_fps
                )

                last_error = None

                display = draw_dashboard(
                    annotated_frame,
                    last_eye_data,
                    last_head_data,
                    last_phone_data,
                    last_phone_detections,
                    last_score_data,
                    len(open_samples),
                    len(closed_samples),
                    calibration_mode,
                    message,
                    smoothed_fps,
                    warning=banner or warning,
                    sos_summary=emergency.summary,
                    sos_count=emergency.simulated_count,
                    saved_sos=history.saved_sos
                )

                cv2.imshow(
                    WINDOW_NAME,
                    display
                )

            except Exception as frame_error:
                emergency.interrupt()
                history.interrupt(time.monotonic())
                alerts.reset()
                eye_detector.reset_after_tracking_loss()
                last_score_data = None

                last_error = str(frame_error)

                print(
                    "[ERROR] Frame processing error:",
                    repr(frame_error)
                )

                display = draw_dashboard(
                    last_frame,
                    last_eye_data,
                    last_head_data,
                    last_phone_data,
                    last_phone_detections,
                    last_score_data,
                    len(open_samples),
                    len(closed_samples),
                    calibration_mode,
                    message,
                    smoothed_fps,
                    last_error,
                    sos_count=emergency.simulated_count,
                    saved_sos=history.saved_sos
                )

                cv2.imshow(
                    WINDOW_NAME,
                    display
                )

            # KEYBOARD CONTROLS
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):

                print("[INFO] Q pressed. Closing pipeline.")
                break

            elif key == ord(" ") and emergency.acknowledge():
                alerts.voice.emergency("cancelled")
                history.finish(emergency.EVENT, time.monotonic(), "acknowledged")
                print("[SIMULATION] Countdown cancelled with SPACE.")

            elif key in (ord("o"), ord("O")):

                eye_detector = create_eye_detector()

                open_samples.clear()
                closed_samples.clear()
                open_left_samples.clear()
                open_right_samples.clear()
                closed_left_samples.clear()
                closed_right_samples.clear()

                calibration_mode = "open"

                last_eye_data = None
                last_score_data = None

                message = (
                    "Keep both eyes open. Collecting 30 valid samples."
                )

                print("[INFO] Open-eye calibration started.")

            elif key in (ord("c"), ord("C")):

                if len(open_samples) < CALIBRATION_SAMPLES:

                    message = (
                        "Complete open-eye calibration first by pressing O."
                    )

                    print(
                        "[WARNING] Open-eye calibration is incomplete."
                    )

                else:

                    closed_samples.clear()
                    closed_left_samples.clear()
                    closed_right_samples.clear()

                    calibration_mode = "closed"

                    last_eye_data = None
                    last_score_data = None

                    message = (
                        "Close both eyes naturally. "
                        "Collecting 30 valid samples."
                    )

                    print("[INFO] Closed-eye calibration started.")

            elif key in (ord("n"), ord("N")):

                head_monitor.start_calibration(
                    "Please face forward and stay still for neutral calibration."
                )

                last_head_data = None
                last_score_data = None

                message = (
                    "Head calibration restarted. Please stay still."
                )

                print("[INFO] Head neutral calibration restarted.")

            elif key in (ord("r"), ord("R")):
                emergency.interrupt()
                emergency.latched = None
                history.interrupt(time.monotonic())
                alerts.reset()

                eye_detector = create_eye_detector()

                head_monitor.reset_calibration(
                    "Please face forward and stay still for neutral calibration."
                )

                phone_tracker = PhoneTracker()

                open_samples.clear()
                closed_samples.clear()
                open_left_samples.clear()
                open_right_samples.clear()
                closed_left_samples.clear()
                closed_right_samples.clear()

                calibration_mode = None

                last_eye_data = None
                last_head_data = None
                last_score_data = None

                last_phone_detections = []

                last_phone_data = unavailable_phone_data(
                    "Phone inference will resume after reset."
                )

                last_phone_inference_frame = (
                    -PHONE_INFERENCE_INTERVAL
                )

                message = (
                    "All calibration and tracking states reset."
                )

                print("[INFO] All states reset.")

    except KeyboardInterrupt:

        print("[INFO] Keyboard interrupt received.")

    except Exception as startup_error:

        print(
            "[ERROR] Pipeline startup failed:",
            repr(startup_error)
        )

        raise

    finally:
        history.close()

        if landmarker is not None:

            try:
                landmarker.close()

            except Exception as error:
                print("[WARNING] Face Landmarker cleanup:", error)

        try:
            camera.release()

        except Exception as error:
            print("[WARNING] Camera cleanup:", error)

        cv2.destroyAllWindows()

        print("[INFO] Combined IntelliDrive pipeline stopped.")


if __name__ == "__main__":
    main()
