import cv2
import mediapipe as mp
import time
import numpy as np
from pathlib import Path

from ai_engine.camera import Camera
from ai_engine.eye_detection import extract_eye_points, draw_eye_landmarks
from ai_engine.ear_calculation import calculate_ear, calculate_average_ear
from ai_engine.drowsiness_detection import DrowsinessDetector


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"

PANEL_WIDTH = 460
CALIBRATION_SAMPLES = 60


def create_face_landmarker():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Face Landmarker model not found: {MODEL_PATH}"
        )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1
    )

    return mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    )


def draw_text(
    image,
    text,
    position,
    color=(245, 245, 245),
    scale=0.55,
    thickness=1
):

    cv2.putText(
        image,
        str(text),
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_wrapped_text(
    image,
    text,
    x,
    y,
    max_width,
    scale,
    color=(220, 220, 220),
    thickness=1,
    line_gap=20
):

    words = str(text).split()

    if not words:
        return y

    lines = []
    current = ""

    for word in words:

        candidate = f"{current} {word}".strip()

        text_width = cv2.getTextSize(
            candidate,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            thickness
        )[0][0]

        if text_width <= max_width or not current:
            current = candidate

        else:
            lines.append(current)
            current = word

    if current:
        lines.append(current)

    for line in lines:

        draw_text(
            image,
            line,
            (x, y),
            color,
            scale,
            thickness
        )

        y += line_gap

    return y


def draw_divider(image, x1, x2, y, color=(85, 85, 85)):

    cv2.line(
        image,
        (x1, y),
        (x2, y),
        color,
        1,
        cv2.LINE_AA
    )


def create_monitoring_display(
    frame,
    eye_data=None,
    calibration_mode=None,
    open_count=0,
    closed_count=0,
    message="",
    calibrated=False
):

    height, width, _ = frame.shape

    canvas = np.zeros(
        (height, width + PANEL_WIDTH, 3),
        dtype=np.uint8
    )

    canvas[:, :width] = frame

    panel_x = width
    panel_right = width + PANEL_WIDTH

    cv2.rectangle(
        canvas,
        (panel_x, 0),
        (panel_right, height),
        (31, 31, 31),
        -1
    )

    scale_factor = min(
        1.0,
        max(0.62, height / 680.0)
    )

    title_scale = 0.78 * scale_factor
    subtitle_scale = 0.43 * scale_factor
    heading_scale = 0.47 * scale_factor
    value_scale = 0.49 * scale_factor
    small_scale = 0.38 * scale_factor

    line_gap = max(
        18,
        int(25 * scale_factor)
    )

    section_gap = max(
        8,
        int(13 * scale_factor)
    )

    left = panel_x + 20
    right = panel_right - 18
    usable_width = right - left

    y = max(
        25,
        int(31 * scale_factor)
    )

    # =========================================
    # HEADER
    # =========================================

    draw_text(
        canvas,
        "INTELLIDRIVE",
        (left, y),
        (0, 220, 255),
        title_scale,
        2
    )

    y += int(30 * scale_factor)

    draw_text(
        canvas,
        "DRIVER EYE MONITORING",
        (left, y),
        (225, 225, 225),
        subtitle_scale,
        1
    )

    y += int(17 * scale_factor)

    draw_divider(
        canvas,
        left,
        right,
        y
    )

    y += section_gap + int(10 * scale_factor)

    # =========================================
    # SECTION 1: EYE MEASUREMENTS
    # =========================================

    draw_text(
        canvas,
        "1. EYE MEASUREMENTS",
        (left, y),
        (0, 220, 255),
        heading_scale,
        1
    )

    y += line_gap

    if eye_data is not None:

        left_ear = eye_data.get("left_ear")
        right_ear = eye_data.get("right_ear")

        average_ear = calculate_average_ear(
            left_ear,
            right_ear
        )

        left_text = (
            f"{left_ear:.3f}"
            if left_ear is not None else "N/A"
        )

        right_text = (
            f"{right_ear:.3f}"
            if right_ear is not None else "N/A"
        )

        average_text = (
            f"{average_ear:.3f}"
            if average_ear is not None else "N/A"
        )

    else:

        left_text = "Waiting"
        right_text = "Waiting"
        average_text = "Waiting"

    draw_text(
        canvas,
        f"Left EAR:       {left_text}",
        (left, y),
        (90, 235, 110),
        value_scale,
        1
    )

    y += line_gap

    draw_text(
        canvas,
        f"Right EAR:      {right_text}",
        (left, y),
        (90, 235, 110),
        value_scale,
        1
    )

    y += line_gap

    draw_text(
        canvas,
        f"Average EAR:    {average_text}",
        (left, y),
        (0, 215, 255),
        value_scale,
        1
    )

    y += section_gap

    draw_divider(
        canvas,
        left,
        right,
        y
    )

    y += section_gap + int(5 * scale_factor)

    # =========================================
    # SECTION 2: EYE STATUS
    # =========================================

    draw_text(
        canvas,
        "2. EYE STATUS",
        (left, y),
        (0, 220, 255),
        heading_scale,
        1
    )

    y += line_gap

    if eye_data is not None:

        left_state = eye_data.get(
            "left_eye_state",
            "UNKNOWN"
        )

        right_state = eye_data.get(
            "right_eye_state",
            "UNKNOWN"
        )

        state = eye_data.get(
            "eye_state",
            "UNCERTAIN"
        )

        blink_count = eye_data.get(
            "blink_count",
            0
        )

        prolonged = eye_data.get(
            "prolonged_closure",
            False
        )

    else:

        left_state = "WAITING"
        right_state = "WAITING"
        state = "WAITING"
        blink_count = 0
        prolonged = False

    draw_text(
        canvas,
        f"Left eye:       {left_state}",
        (left, y),
        (240, 240, 240),
        value_scale,
        1
    )

    y += line_gap

    draw_text(
        canvas,
        f"Right eye:      {right_state}",
        (left, y),
        (240, 240, 240),
        value_scale,
        1
    )

    y += line_gap

    # =========================================
    # UPDATED OVERALL EYE STATUS
    # =========================================

    if state == "OPEN":

        status_color = (80, 235, 100)
        status_text = "EYES OPEN"

    elif state == "CLOSED":

        if prolonged:

            status_color = (50, 80, 255)
            status_text = "PROLONGED CLOSURE"

        else:

            status_color = (0, 165, 255)
            status_text = "BOTH EYES CLOSED"

    elif state == "ONE_EYE_CLOSED":

        status_color = (0, 200, 255)

        if left_state == "CLOSED":

            status_text = "LEFT EYE CLOSED"

        elif right_state == "CLOSED":

            status_text = "RIGHT EYE CLOSED"

        else:

            status_text = "ONE EYE CLOSED"

    else:

        status_color = (0, 200, 255)
        status_text = "TRACKING UNCERTAIN"

    draw_text(
        canvas,
        f"Eye status:     {status_text}",
        (left, y),
        status_color,
        value_scale,
        1
    )

    y += line_gap

    draw_text(
        canvas,
        f"Blink count:    {blink_count}",
        (left, y),
        (255, 180, 80),
        value_scale,
        1
    )

    y += section_gap

    draw_divider(
        canvas,
        left,
        right,
        y
    )

    y += section_gap + int(5 * scale_factor)

    # =========================================
    # SECTION 3: CLOSURE STATISTICS
    # =========================================

    draw_text(
        canvas,
        "3. CLOSURE STATISTICS",
        (left, y),
        (0, 220, 255),
        heading_scale,
        1
    )

    y += line_gap

    if eye_data is not None:

        current_closure = eye_data.get(
            "closure_duration",
            0.0
        )

        last_closure = eye_data.get(
            "last_closure_duration",
            0.0
        )

        longest_closure = eye_data.get(
            "longest_closure_duration",
            0.0
        )

        perclos = eye_data.get("perclos")

        tracking = eye_data.get(
            "tracking_status",
            "UNKNOWN"
        )

    else:

        current_closure = 0.0
        last_closure = 0.0
        longest_closure = 0.0
        perclos = None
        tracking = "WAITING"

    draw_text(
        canvas,
        f"Current closure: {current_closure:.2f} s",
        (left, y),
        (220, 190, 255),
        value_scale,
        1
    )

    y += line_gap

    draw_text(
        canvas,
        f"Last closure:    {last_closure:.2f} s",
        (left, y),
        (220, 190, 255),
        value_scale,
        1
    )

    y += line_gap

    draw_text(
        canvas,
        f"Longest closure: {longest_closure:.2f} s",
        (left, y),
        (255, 180, 80),
        value_scale,
        1
    )

    y += line_gap

    if perclos is not None:

        perclos_text = f"PERCLOS:         {perclos:.1f}%"

    else:

        perclos_text = "PERCLOS:         Collecting"

    draw_text(
        canvas,
        perclos_text,
        (left, y),
        (0, 215, 255),
        value_scale,
        1
    )

    y += line_gap

    draw_text(
        canvas,
        f"Tracking:        {tracking}",
        (left, y),
        (0, 220, 255),
        small_scale,
        1
    )

    y += section_gap

    draw_divider(
        canvas,
        left,
        right,
        y
    )

    y += section_gap + int(5 * scale_factor)

    # =========================================
    # SECTION 4: CALIBRATION
    # =========================================

    draw_text(
        canvas,
        "4. CALIBRATION",
        (left, y),
        (0, 220, 255),
        heading_scale,
        1
    )

    y += line_gap

    if calibrated:

        calibration_label = "COMPLETED"
        calibration_color = (80, 235, 100)

    else:

        calibration_label = "NOT COMPLETED"
        calibration_color = (0, 165, 255)

    draw_text(
        canvas,
        f"Status: {calibration_label}",
        (left, y),
        calibration_color,
        value_scale,
        1
    )

    y += line_gap

    draw_text(
        canvas,
        f"Open-eye samples:   {open_count}/{CALIBRATION_SAMPLES}",
        (left, y),
        (235, 235, 235),
        small_scale,
        1
    )

    y += line_gap

    draw_text(
        canvas,
        f"Closed-eye samples: {closed_count}/{CALIBRATION_SAMPLES}",
        (left, y),
        (235, 235, 235),
        small_scale,
        1
    )

    y += line_gap

    detector_ref = getattr(
        create_monitoring_display,
        "_detector",
        None
    )

    close_threshold = getattr(
        detector_ref,
        "close_threshold",
        None
    )

    open_threshold = getattr(
        detector_ref,
        "open_threshold",
        None
    )

    if close_threshold is not None:

        draw_text(
            canvas,
            f"Close threshold: {close_threshold:.3f}",
            (left, y),
            (190, 190, 190),
            small_scale,
            1
        )

        y += line_gap

    if open_threshold is not None:

        draw_text(
            canvas,
            f"Open threshold:  {open_threshold:.3f}",
            (left, y),
            (190, 190, 190),
            small_scale,
            1
        )

        y += line_gap

    # =========================================
    # CALIBRATION INSTRUCTIONS
    # =========================================

    if calibration_mode == "open":

        prompt = (
            "Collecting: look at camera, eyes OPEN."
        )

    elif calibration_mode == "closed":

        prompt = (
            "Collecting: keep both eyes CLOSED."
        )

    else:

        prompt = (
            "Keys: O = open | C = closed | R = reset | Q = quit"
        )

    bottom_y = height - max(
        12,
        int(12 * scale_factor)
    )

    if y < bottom_y - line_gap:

        draw_wrapped_text(
            canvas,
            prompt,
            left,
            min(y, bottom_y - line_gap),
            usable_width,
            small_scale,
            (0, 220, 255),
            1,
            max(16, int(19 * scale_factor))
        )

    # =========================================
    # MESSAGE DISPLAY
    # =========================================

    if message:

        message_y = max(
            int(18 * scale_factor),
            height - max(35, int(38 * scale_factor))
        )

        strip_top = max(
            0,
            message_y - int(18 * scale_factor)
        )

        cv2.rectangle(
            canvas,
            (panel_x + 8, strip_top),
            (panel_right - 8, height - 3),
            (24, 24, 24),
            -1
        )

        draw_wrapped_text(
            canvas,
            message,
            left,
            message_y,
            usable_width,
            small_scale,
            (100, 240, 130),
            1,
            max(15, int(18 * scale_factor))
        )

    return canvas


def main():

    camera = Camera()

    detector = DrowsinessDetector()

    open_samples = []
    closed_samples = []

    calibration_mode = None

    message = ""

    try:

        camera.start()

        with create_face_landmarker() as landmarker:

            print("[INFO] IntelliDrive monitoring started.")

            print("[INFO] Press O for open-eye calibration.")

            print("[INFO] Press C for closed-eye calibration.")

            print("[INFO] Press R to reset calibration.")

            print("[INFO] Press Q to exit.")

            while True:

                success, frame = camera.read()

                if not success:

                    print(
                        "[WARNING] Camera frame unavailable."
                    )

                    break

                height, width, _ = frame.shape

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp = time.monotonic()

                timestamp_ms = (
                    time.perf_counter_ns() // 1_000_000
                )

                results = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                eye_data = None

                raw_left_ear = None
                raw_right_ear = None

                # =================================
                # FACE AND EYE LANDMARK DETECTION
                # =================================

                if results.face_landmarks:

                    face_landmarks = (
                        results.face_landmarks[0]
                    )

                    eyes = extract_eye_points(
                        face_landmarks,
                        width,
                        height
                    )

                    if eyes is not None:

                        draw_eye_landmarks(
                            frame,
                            eyes
                        )

                        raw_left_ear = calculate_ear(
                            eyes["left"]
                        )

                        raw_right_ear = calculate_ear(
                            eyes["right"]
                        )

                # =================================
                # CALIBRATION SAMPLE COLLECTION
                # =================================

                valid_ears = (
                    raw_left_ear is not None
                    and raw_right_ear is not None
                )

                if calibration_mode is not None and valid_ears:

                    average_ear = (
                        raw_left_ear + raw_right_ear
                    ) / 2.0

                    if calibration_mode == "open":

                        open_samples.append(
                            average_ear
                        )

                        if len(open_samples) >= CALIBRATION_SAMPLES:

                            open_samples = open_samples[
                                :CALIBRATION_SAMPLES
                            ]

                            calibration_mode = None

                            message = (
                                "Open-eye samples collected."
                            )

                    elif calibration_mode == "closed":

                        closed_samples.append(
                            average_ear
                        )

                        if len(closed_samples) >= CALIBRATION_SAMPLES:

                            closed_samples = closed_samples[
                                :CALIBRATION_SAMPLES
                            ]

                            calibration_mode = None

                            message = (
                                "Closed-eye samples collected."
                            )

                    # CALIBRATION COMPLETION

                    if (
                        len(open_samples) >= CALIBRATION_SAMPLES
                        and len(closed_samples) >= CALIBRATION_SAMPLES
                    ):

                        try:

                            calibration_result = detector.calibrate(
                                open_samples,
                                closed_samples
                            )

                            message = (
                                "Calibration completed. "
                                f"Close threshold: "
                                f"{calibration_result['close_threshold']:.3f}"
                            )

                            print(
                                "[INFO] Calibration:",
                                calibration_result
                            )

                        except ValueError as error:

                            message = (
                                f"Calibration failed: {error}"
                            )

                            print(
                                "[WARNING]",
                                error
                            )

                            open_samples.clear()
                            closed_samples.clear()

                # =================================
                # NORMAL EYE MONITORING
                # =================================

                if valid_ears:

                    if calibration_mode is None:

                        eye_data = detector.update(
                            raw_left_ear,
                            raw_right_ear,
                            timestamp
                        )

                elif results.face_landmarks:

                    eye_data = detector.update(
                        None,
                        None,
                        timestamp
                    )

                else:

                    detector.reset_after_tracking_loss(
                        timestamp
                    )

                # =================================
                # DISPLAY THRESHOLD INFORMATION
                # =================================

                create_monitoring_display._detector = detector

                # =================================
                # CREATE MONITORING DISPLAY
                # =================================

                display = create_monitoring_display(
                    frame,
                    eye_data,
                    calibration_mode,
                    open_count=len(open_samples),
                    closed_count=len(closed_samples),
                    message=message,
                    calibrated=getattr(
                        detector,
                        "calibrated",
                        False
                    )
                )

                cv2.imshow(
                    "IntelliDrive - Driver Monitoring",
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                # =================================
                # KEYBOARD CONTROLS
                # =================================

                if key == ord("q"):

                    break

                elif key == ord("o"):

                    open_samples.clear()

                    calibration_mode = "open"

                    message = (
                        "Collecting open-eye samples: "
                        "keep both eyes open."
                    )

                elif key == ord("c"):

                    closed_samples.clear()

                    calibration_mode = "closed"

                    message = (
                        "Collecting closed-eye samples: "
                        "close both eyes naturally."
                    )

                elif key == ord("r"):

                    detector = DrowsinessDetector()

                    open_samples.clear()
                    closed_samples.clear()

                    calibration_mode = None

                    message = (
                        "Calibration and monitoring reset."
                    )

    except KeyboardInterrupt:

        print(
            "[INFO] Program interrupted."
        )

    except Exception as error:

        print(
            f"[ERROR] {error}"
        )

        raise

    finally:

        camera.release()

        cv2.destroyAllWindows()

        print(
            "[INFO] IntelliDrive monitoring stopped."
        )


if __name__ == "__main__":

    main()