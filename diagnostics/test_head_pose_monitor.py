
"""IntelliDrive Head Pose Monitor test.

The camera is displayed on the left.
The information dashboard is displayed on the right.

Temporary camera or processing errors do not automatically
close the window. Press Q in the window to quit.
"""

import time

import cv2
import mediapipe as mp
import numpy as np

from ai_engine.camera import Camera
from ai_engine import head_pose
from ai_engine.head_pose_monitor import HeadPoseMonitor


WINDOW_NAME = "IntelliDrive - Head Pose Monitor Test"
PANEL_WIDTH = 450


def safe_angle(value):

    if value is None:
        return "N/A"

    try:
        return f"{float(value):+.1f} deg"
    except (TypeError, ValueError):
        return "N/A"


def put_text_fit(
    image,
    text,
    x,
    y,
    max_width,
    color,
    scale=0.43,
    thickness=1
):
    """Draw text without exceeding the information panel width."""

    text = str(text)
    font = cv2.FONT_HERSHEY_SIMPLEX

    while text:

        text_width = cv2.getTextSize(
            text,
            font,
            scale,
            thickness
        )[0][0]

        if text_width <= max_width:
            break

        if len(text) <= 3:
            text = "..."
            break

        text = text[:-4] + "..."

    cv2.putText(
        image,
        text,
        (x, y),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_separator(panel, y):

    cv2.line(
        panel,
        (18, y),
        (PANEL_WIDTH - 18, y),
        (75, 75, 75),
        1
    )


def create_display(camera_frame, output=None, error_message=None):

    frame_height, frame_width = camera_frame.shape[:2]

    # Separate dashboard panel.
    # It does not overlap the camera image.
    panel = np.zeros(
        (frame_height, PANEL_WIDTH, 3),
        dtype=np.uint8
    )

    panel[:] = (27, 27, 27)

    white = (225, 225, 225)
    muted = (165, 165, 165)
    yellow = (0, 220, 255)
    green = (80, 230, 100)
    orange = (0, 170, 255)
    red = (60, 60, 255)
    blue = (180, 220, 255)

    x = 18
    max_width = PANEL_WIDTH - 36

    # HEADER

    put_text_fit(
        panel,
        "INTELLIDRIVE",
        x,
        31,
        max_width,
        yellow,
        scale=0.70,
        thickness=2
    )

    put_text_fit(
        panel,
        "HEAD POSITION MONITOR",
        x,
        55,
        max_width,
        white,
        scale=0.39
    )

    draw_separator(panel, 69)

    if output is None:
        output = {}

    # -----------------------------------------------
    # 1. FACE TRACKING
    # -----------------------------------------------

    put_text_fit(
        panel,
        "FACE TRACKING",
        x,
        94,
        max_width,
        yellow,
        scale=0.43
    )

    face_detected = output.get(
        "face_detected",
        False
    )

    face_status = (
        "FACE DETECTED"
        if face_detected
        else "FACE NOT DETECTED"
    )

    put_text_fit(
        panel,
        f"Face status: {face_status}",
        x,
        116,
        max_width,
        green if face_detected else red,
        scale=0.37
    )

    # -----------------------------------------------
    # 2. HEAD ROTATION ANGLES
    # -----------------------------------------------

    put_text_fit(
        panel,
        "HEAD ROTATION ANGLES",
        x,
        150,
        max_width,
        yellow,
        scale=0.43
    )

    put_text_fit(
        panel,
        f"Yaw (left / right): {safe_angle(output.get('yaw'))}",
        x,
        173,
        max_width,
        white,
        scale=0.36
    )

    put_text_fit(
        panel,
        f"Pitch (up / down): {safe_angle(output.get('pitch'))}",
        x,
        195,
        max_width,
        white,
        scale=0.36
    )

    put_text_fit(
        panel,
        f"Roll (side tilt): {safe_angle(output.get('roll'))}",
        x,
        217,
        max_width,
        white,
        scale=0.36
    )

    draw_separator(panel, 231)

    # -----------------------------------------------
    # 3. ESTIMATED HEAD DIRECTION
    # -----------------------------------------------

    put_text_fit(
        panel,
        "ESTIMATED HEAD DIRECTION",
        x,
        256,
        max_width,
        yellow,
        scale=0.43
    )

    direction = output.get(
        "direction",
        "WAITING FOR CAMERA"
    )

    put_text_fit(
        panel,
        f"Main direction: {direction}",
        x,
        279,
        max_width,
        green if direction == "LOOKING FORWARD" else orange,
        scale=0.37
    )

    put_text_fit(
        panel,
        f"Horizontal direction: {output.get('horizontal', 'UNKNOWN')}",
        x,
        302,
        max_width,
        blue,
        scale=0.34
    )

    put_text_fit(
        panel,
        f"Vertical direction: {output.get('vertical', 'UNKNOWN')}",
        x,
        324,
        max_width,
        blue,
        scale=0.34
    )

    put_text_fit(
        panel,
        f"Head tilt: {output.get('tilt', 'UNKNOWN')}",
        x,
        346,
        max_width,
        blue,
        scale=0.34
    )

    draw_separator(panel, 360)

    # -----------------------------------------------
    # 4. NEUTRAL CALIBRATION
    # -----------------------------------------------

    put_text_fit(
        panel,
        "NEUTRAL CALIBRATION",
        x,
        385,
        max_width,
        yellow,
        scale=0.43
    )

    calibrated = output.get(
        "calibrated",
        False
    )

    calibration_active = output.get(
        "calibration_active",
        True
    )

    progress = output.get(
        "calibration_progress",
        0
    )

    required = output.get(
        "calibration_required",
        45
    )

    if calibrated:

        put_text_fit(
            panel,
            "Neutral position: CALIBRATED",
            x,
            408,
            max_width,
            green,
            scale=0.36
        )

    else:

        put_text_fit(
            panel,
            f"Calibration progress: {progress}/{required}",
            x,
            408,
            max_width,
            orange,
            scale=0.36
        )

        instruction = (
            "PLEASE STAY STILL. CALIBRATING NEUTRAL POSITION."
            if calibration_active and progress > 0
            else "FACE THE CAMERA AND KEEP YOUR HEAD STILL."
        )

        put_text_fit(
            panel,
            instruction,
            x,
            431,
            max_width,
            orange,
            scale=0.31
        )

    status = output.get(
        "status",
        "Waiting for camera..."
    )

    # Show processing error instead of overlapping the status.
    if error_message:

        put_text_fit(
            panel,
            f"Processing error: {error_message}",
            x,
            frame_height - 37,
            max_width,
            red,
            scale=0.28
        )

    else:

        put_text_fit(
            panel,
            f"Status: {status}",
            x,
            454,
            max_width,
            white,
            scale=0.29
        )

    put_text_fit(
        panel,
        "N: Recalibrate   R: Reset   Q: Quit",
        x,
        frame_height - 12,
        max_width,
        muted,
        scale=0.31
    )

    # Camera and panel side by side.
    return np.hstack((camera_frame, panel))


def make_waiting_frame(message="Waiting for camera..."):

    frame = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    cv2.putText(
        frame,
        message[:65],
        (35, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (230, 230, 230),
        2,
        cv2.LINE_AA
    )

    return frame


def main():

    camera = Camera()
    monitor = HeadPoseMonitor()

    landmarker = None
    camera_ready = False

    last_frame = make_waiting_frame()
    last_output = None
    last_error = None

    last_timestamp = 0
    last_warning_time = 0.0

    print("\n========================================")
    print(" INTELLIDRIVE - HEAD POSE MONITOR TEST")
    print("========================================")
    print("[INFO] Please face the camera and keep your head still.")
    print("[INFO] Wait for neutral calibration to reach 45/45.")
    print("[INFO] N = Recalibrate | R = Reset | Q = Quit")
    print("[INFO] The test window stays open until Q is pressed.\n")

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        1090,
        480
    )

    # CAMERA INITIALIZATION

    try:

        camera.start()
        camera_ready = True

    except Exception as error:

        last_error = f"Camera startup failed: {error}"
        print("[ERROR]", last_error)

    # MEDIAPIPE INITIALIZATION

    try:

        landmarker = head_pose.create_face_landmarker()

    except Exception as error:

        last_error = (
            f"Face Landmarker initialization failed: {error}"
        )

        print("[ERROR]", last_error)

    try:

        # Continue running even if a temporary processing error occurs.
        while True:

            try:

                if camera_ready and landmarker is not None:

                    success, frame = camera.read()

                    if success and frame is not None:

                        last_frame = frame.copy()

                        height, width = frame.shape[:2]

                        rgb_frame = cv2.cvtColor(
                            frame,
                            cv2.COLOR_BGR2RGB
                        )

                        mp_image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb_frame
                        )

                        timestamp_ms = (
                            time.perf_counter_ns() // 1_000_000
                        )

                        timestamp_ms = max(
                            timestamp_ms,
                            last_timestamp + 1
                        )

                        last_timestamp = timestamp_ms

                        results = landmarker.detect_for_video(
                            mp_image,
                            timestamp_ms
                        )

                        face_landmarks = (
                            results.face_landmarks[0]
                            if results.face_landmarks
                            else None
                        )

                        last_output = monitor.update(
                            face_landmarks,
                            width,
                            height
                        )

                        last_error = None

                    else:

                        last_error = (
                            "Camera frame unavailable. Retrying..."
                        )

                        current_time = time.time()

                        if current_time - last_warning_time >= 3.0:

                            print("[WARNING]", last_error)
                            last_warning_time = current_time

                        time.sleep(0.03)

                else:

                    time.sleep(0.03)

            except Exception as error:

                # Do not exit the window after a processing error.
                last_error = str(error)

                print(
                    "[ERROR] Frame processing error:",
                    repr(error)
                )

                time.sleep(0.03)

            display = create_display(
                last_frame,
                last_output,
                last_error
            )

            cv2.imshow(
                WINDOW_NAME,
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):

                print("[INFO] Q pressed. Closing test.")
                break

            elif key in (ord("n"), ord("N")):

                monitor.start_calibration(
                    "Manual recalibration: please face the camera and keep still."
                )

                last_output = None

                print(
                    "[INFO] Recalibration started. "
                    "Please keep your head still."
                )

            elif key in (ord("r"), ord("R")):

                monitor.reset_calibration(
                    "Calibration reset. Please face the camera and keep still."
                )

                last_output = None

                print(
                    "[INFO] Calibration reset. "
                    "Please keep your head still."
                )

    except KeyboardInterrupt:

        print("[INFO] Keyboard interrupt received.")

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

        print("[INFO] Head Pose Monitor test ended.")


if __name__ == "__main__":
    main()
