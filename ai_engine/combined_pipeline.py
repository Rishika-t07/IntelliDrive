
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

import cv2
import mediapipe as mp
import numpy as np

from ai_engine.camera import Camera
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
PANEL_WIDTH = 560
CAMERA_DISPLAY_HEIGHT = 720
PANEL_HEIGHT = 760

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
        augment=phone_detection.USE_AUGMENTATION,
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

            detections.append({
                "class_name": "Mobile Phone",
                "confidence": confidence,
                "box": (x1, y1, x2, y2),
            })

    return phone_detection.remove_duplicate_detections(
        detections
    )


def associate_phone_tracks(detections, tracker):
    """Attach track IDs to detections for the existing drawing function."""

    for detection in detections:

        best_track = None
        best_iou = 0.0

        for track in tracker.tracks:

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
    error_message=None
):
    """Display camera and readable information in separate areas."""

    display_width = int(
        camera_frame.shape[1]
        * CAMERA_DISPLAY_HEIGHT
        / camera_frame.shape[0]
    )

    camera_view = cv2.resize(
        camera_frame,
        (display_width, CAMERA_DISPLAY_HEIGHT)
    )

    if PANEL_HEIGHT > CAMERA_DISPLAY_HEIGHT:

        padded_view = np.zeros(
            (PANEL_HEIGHT, display_width, 3),
            dtype=np.uint8
        )

        padded_view[:CAMERA_DISPLAY_HEIGHT] = camera_view

        camera_view = padded_view

    panel = np.zeros(
        (PANEL_HEIGHT, PANEL_WIDTH, 3),
        dtype=np.uint8
    )

    panel[:] = (27, 27, 27)

    x = 18
    max_width = PANEL_WIDTH - 36
    y = 28

    white = (230, 230, 230)
    muted = (155, 155, 155)
    yellow = (0, 220, 255)
    green = (75, 225, 100)
    orange = (0, 165, 255)
    red = (70, 70, 255)
    blue = (190, 220, 255)

    def line(
        text,
        color=white,
        scale=0.35,
        gap=19,
        max_lines=2,
        thickness=1
    ):
        nonlocal y

        y = wrap_text(
            panel,
            text,
            x,
            y,
            max_width,
            color,
            scale=scale,
            thickness=thickness,
            line_height=gap,
            max_lines=max_lines
        )

        y += 2

    def section(title):
        nonlocal y

        y += 5

        line(
            title,
            yellow,
            0.40,
            21,
            1,
            1
        )

    def divider():
        nonlocal y

        y += 3

        cv2.line(
            panel,
            (x, y),
            (PANEL_WIDTH - 18, y),
            (75, 75, 75),
            1
        )

        y += 13

    # HEADER
    line(
        "INTELLIDRIVE - DRIVER MONITORING",
        yellow,
        0.46,
        23,
        1,
        2
    )

    line(
        "One shared camera | Eye + Head + Phone AI",
        muted,
        0.32,
        18,
        1
    )

    divider()

    # DRIVER ATTENTION
    section("DRIVER ATTENTION")

    if score_data is None:

        line(
            "Attention score: NOT READY",
            orange,
            0.39,
            21,
            1,
            2
        )

        line(
            "Risk level: CALIBRATION REQUIRED",
            orange,
            0.35,
            19,
            1
        )

    else:

        risk = score_data["risk_level"]

        risk_color = (
            green if risk == "LOW"
            else orange if risk == "MODERATE"
            else red
        )

        line(
            f"Attention score: {score_data['attention_score']} / 100",
            risk_color,
            0.42,
            22,
            1,
            2
        )

        line(
            f"Risk level: {risk}",
            risk_color,
            0.36,
            19,
            1
        )

    divider()

    # EYE MONITORING
    section("DROWSINESS AND EYE MONITORING")

    if eye_data is None:

        line(
            "Eye status: NOT CALIBRATED",
            orange
        )

        line(
            f"Open-eye samples: {open_count}/{CALIBRATION_SAMPLES}"
        )

        line(
            f"Closed-eye samples: {closed_count}/{CALIBRATION_SAMPLES}"
        )

    else:

        state = eye_data.get(
            "eye_state",
            "UNKNOWN"
        )

        line(
            f"Eye state: {state}",
            green if state == "OPEN" else orange
        )

        line(
            f"Left eye: {eye_data.get('left_eye_state', 'UNKNOWN')} | "
            f"Right eye: {eye_data.get('right_eye_state', 'UNKNOWN')}",
            white,
            0.33
        )

        line(
            f"Left EAR: {safe_value(eye_data.get('left_ear'), 3)} | "
            f"Right EAR: {safe_value(eye_data.get('right_ear'), 3)}",
            white,
            0.33
        )

        line(
            f"Blink count: {eye_data.get('blink_count', 0)} | "
            f"Last closure: {safe_value(eye_data.get('last_closure_duration'))} sec",
            blue,
            0.33
        )

        line(
            f"Current closure: {safe_value(eye_data.get('closure_duration'))} sec",
            white,
            0.33
        )

        perclos = safe_value(
            eye_data.get("perclos"),
            1
        )

        line(
            f"PERCLOS: {'Collecting' if perclos == 'N/A' else perclos + '%'}",
            white,
            0.34
        )

        prolonged = bool(
            eye_data.get("prolonged_closure", False)
        )

        line(
            "Drowsiness: PROLONGED CLOSURE"
            if prolonged
            else "Drowsiness: No prolonged closure",
            red if prolonged else green,
            0.32
        )

    line(
        f"Calibration samples: Open {open_count}/{CALIBRATION_SAMPLES} | "
        f"Closed {closed_count}/{CALIBRATION_SAMPLES}",
        muted,
        0.31
    )

    divider()

    # HEAD DIRECTION
    section("HEAD DIRECTION MONITORING")

    if head_data:

        line(
            f"Main direction: {head_data.get('direction', 'UNKNOWN')}",
            green,
            0.34
        )

        line(
            f"Horizontal direction: {head_data.get('horizontal', 'UNKNOWN')}",
            blue,
            0.33
        )

        line(
            f"Vertical direction: {head_data.get('vertical', 'UNKNOWN')}",
            blue,
            0.33
        )

        line(
            f"Head tilt: {head_data.get('tilt', 'UNKNOWN')}",
            blue,
            0.33
        )

        line(
            f"Yaw: {safe_value(head_data.get('yaw'), 1)} | "
            f"Pitch: {safe_value(head_data.get('pitch'), 1)} | "
            f"Roll: {safe_value(head_data.get('roll'), 1)}",
            white,
            0.31
        )

        if head_data.get("calibrated"):

            line(
                "Neutral position: CALIBRATED",
                green,
                0.32
            )

        else:

            line(
                f"Stay still for calibration: "
                f"{head_data.get('calibration_progress', 0)}/"
                f"{head_data.get('calibration_required', 45)} samples",
                orange,
                0.31
            )

    else:

        line(
            "Waiting for face landmarks...",
            orange
        )

    divider()

    # PHONE DETECTION
    section("PHONE DETECTION")

    confirmed = bool(
        phone_data.get("confirmed", False)
    )

    candidates = int(
        phone_data.get("candidate_count", 0)
    )

    if confirmed:

        line(
            "Phone status: CONFIRMED",
            red,
            0.36,
            20,
            1,
            1
        )

    elif candidates:

        line(
            "Phone status: CANDIDATE FOUND",
            orange,
            0.36
        )

    else:

        line(
            "Phone status: NO PHONE CANDIDATE",
            green,
            0.34
        )

    line(
        f"Confirmed phones: {phone_data.get('unique_phones', 0)} | "
        f"Candidates: {candidates}",
        white,
        0.32
    )

    confidences = [
        detection.get("confidence", 0.0)
        for detection in phone_detections
    ]

    highest = (
        max(confidences) * 100
        if confidences
        else None
    )

    line(
        f"Highest candidate confidence: {safe_value(highest, 1)}"
        + ("%" if highest is not None else ""),
        white,
        0.32
    )

    line(
        f"Confirmed detection events: {phone_data.get('total_events', 0)}",
        white,
        0.32
    )

    line(
        f"YOLO candidate threshold: {PHONE_CONFIDENCE_THRESHOLD:.2f}",
        muted,
        0.30
    )

    # FOOTER CONTROLS
    footer_y = PANEL_HEIGHT - 70

    cv2.line(
        panel,
        (x, footer_y - 12),
        (PANEL_WIDTH - 18, footer_y - 12),
        (75, 75, 75),
        1
    )

    line_y = footer_y + 8

    calibration_label = (
        "OPEN" if calibration_mode == "open"
        else "CLOSED" if calibration_mode == "closed"
        else "READY"
    )

    wrap_text(
        panel,
        f"Eye calibration: {calibration_label} | {message}",
        x,
        line_y,
        max_width,
        orange if calibration_mode else muted,
        scale=0.29,
        line_height=16,
        max_lines=2
    )

    cv2.putText(
        panel,
        "O: Open eyes | C: Closed eyes | N: Head recalibrate",
        (x, PANEL_HEIGHT - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.27,
        white,
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        panel,
        f"R: Reset all | Q: Quit | FPS: {fps:.1f}",
        (x, PANEL_HEIGHT - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.27,
        muted,
        1,
        cv2.LINE_AA
    )

    if error_message:

        cv2.putText(
            panel,
            f"ERROR: {str(error_message)[:55]}",
            (x, PANEL_HEIGHT - 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.27,
            red,
            1,
            cv2.LINE_AA
        )

    return np.hstack(
        (camera_view, panel)
    )


def main():

    camera = Camera()

    eye_detector = create_eye_detector()
    head_monitor = HeadPoseMonitor()
    phone_tracker = PhoneTracker()

    open_samples = []
    closed_samples = []

    calibration_mode = None

    message = (
        "Press O for open-eye samples, then C for closed-eye samples."
    )

    phone_model = None
    landmarker = None

    last_timestamp_ms = 0
    frame_index = 0

    last_phone_inference_frame = -PHONE_INFERENCE_INTERVAL

    last_phone_detections = []

    last_phone_data = {
        "confirmed": False,
        "confirmed_tracks": [],
        "unique_phones": 0,
        "candidate_count": 0,
        "total_events": 0,
    }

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
        phone_model = load_model()

        print("[INFO] Starting one shared webcam...")
        camera.start()

        print("[INFO] Creating one shared MediaPipe FaceLandmarker...")
        landmarker = create_face_landmarker()

        print("\n===== INTELLIDRIVE COMBINED AI PIPELINE =====")
        print("O: collect 30 open-eye samples")
        print("C: collect 30 closed-eye samples")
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
                        last_error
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

                        if len(open_samples) >= CALIBRATION_SAMPLES:

                            open_samples = open_samples[
                                :CALIBRATION_SAMPLES
                            ]

                            calibration_mode = None

                            message = (
                                "Open-eye samples complete. Press C next."
                            )

                    elif calibration_mode == "closed":

                        closed_samples.append(average_ear)

                        if len(closed_samples) >= CALIBRATION_SAMPLES:

                            closed_samples = closed_samples[
                                :CALIBRATION_SAMPLES
                            ]

                            try:

                                calibration = eye_detector.calibrate(
                                    open_samples,
                                    closed_samples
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
                                    f"Calibration failed: {calibration_error}"
                                )

                                print("[WARNING]", message)

                                open_samples.clear()
                                closed_samples.clear()

                            calibration_mode = None

                # NORMAL EYE MONITORING
                if (
                    eye_detector.calibrated
                    and calibration_mode is None
                ):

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
                    frame_index - last_phone_inference_frame
                    >= PHONE_INFERENCE_INTERVAL
                ):

                    last_phone_detections = detect_phone_for_pipeline(
                        phone_model,
                        raw_frame
                    )

                    last_phone_data = phone_tracker.update(
                        last_phone_detections,
                        timestamp,
                        raw_frame.shape
                    )

                    associate_phone_tracks(
                        last_phone_detections,
                        phone_tracker
                    )

                    last_phone_inference_frame = frame_index

                # DRAW PHONE TRACKING RESULTS
                phone_detection.draw_detections(
                    annotated_frame,
                    last_phone_detections,
                    last_phone_data
                )

                # ATTENTION SCORE
                if (
                    eye_detector.calibrated
                    and last_eye_data is not None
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
                    )

                else:

                    last_score_data = None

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
                    smoothed_fps
                )

                cv2.imshow(
                    WINDOW_NAME,
                    display
                )

            except Exception as frame_error:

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
                    last_error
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

            elif key in (ord("o"), ord("O")):

                eye_detector = create_eye_detector()

                open_samples.clear()
                closed_samples.clear()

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

                eye_detector = create_eye_detector()

                head_monitor.reset_calibration(
                    "Please face forward and stay still for neutral calibration."
                )

                phone_tracker = PhoneTracker()

                open_samples.clear()
                closed_samples.clear()

                calibration_mode = None

                last_eye_data = None
                last_head_data = None
                last_score_data = None

                last_phone_detections = []

                last_phone_data = {
                    "confirmed": False,
                    "confirmed_tracks": [],
                    "unique_phones": 0,
                    "candidate_count": 0,
                    "total_events": 0,
                }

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
