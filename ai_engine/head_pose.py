import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path
from collections import deque

from ai_engine.camera import Camera


# =========================================================
# INTELLIDRIVE - HEAD POSE AND DRIVER DISTRACTION MONITOR
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"

WINDOW_NAME = "IntelliDrive - Head Pose Estimation"

PANEL_WIDTH = 480

# Face detection settings
FACE_DETECTION_CONFIDENCE = 0.35
FACE_PRESENCE_CONFIDENCE = 0.35
FACE_TRACKING_CONFIDENCE = 0.35

# Calibration and smoothing
CALIBRATION_FRAMES = 45
SMOOTHING_FRAMES = 7

# Automatic calibration stability settings
STABILITY_FRAMES = 15
MAX_STABLE_YAW_RANGE = 8.0
MAX_STABLE_PITCH_RANGE = 8.0
MAX_STABLE_ROLL_RANGE = 10.0

# Direction thresholds
YAW_ENTER = 18.0
YAW_EXIT = 10.0

PITCH_ENTER = 18.0
PITCH_EXIT = 10.0
DOWN_ENTER = 12.0
DOWN_EXIT = 8.0

ROLL_ENTER = 22.0
ROLL_EXIT = 12.0

# Direction signs
YAW_SIGN = 1
PITCH_SIGN = -1
ROLL_SIGN = 1


# =========================================================
# FACE MODEL POINTS
# =========================================================

FACE_3D_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)

LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def normalize_angle(angle):
    return (float(angle) + 180.0) % 360.0 - 180.0


def angle_difference(current, reference):
    return normalize_angle(float(current) - float(reference))


def get_median(values):
    return float(np.median(np.asarray(values, dtype=np.float64)))


def create_camera_matrix(width, height):

    focal_length = float(width)

    camera_matrix = np.array([
        [focal_length, 0.0, width / 2.0],
        [0.0, focal_length, height / 2.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    distortion = np.zeros((4, 1), dtype=np.float64)

    return camera_matrix, distortion


# =========================================================
# CREATE MEDIAPIPE FACE LANDMARKER
# =========================================================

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
        num_faces=1,
        min_face_detection_confidence=FACE_DETECTION_CONFIDENCE,
        min_face_presence_confidence=FACE_PRESENCE_CONFIDENCE,
        min_tracking_confidence=FACE_TRACKING_CONFIDENCE
    )

    return mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    )


# =========================================================
# EXTRACT HEAD LANDMARKS
# =========================================================

def extract_head_points(face_landmarks, width, height):

    points = []

    for landmark_id in LANDMARK_IDS:

        landmark = face_landmarks[landmark_id]

        x = float(landmark.x) * width
        y = float(landmark.y) * height

        if not np.isfinite(x) or not np.isfinite(y):
            return None

        if x < 0 or x >= width or y < 0 or y >= height:
            return None

        points.append((x, y))

    points = np.asarray(points, dtype=np.float64)

    if points.shape != (6, 2):
        return None

    return points


# =========================================================
# ESTIMATE HEAD ROTATION
# =========================================================

def estimate_head_pose(image_points, camera_matrix, distortion):

    success, rotation_vector, translation_vector = cv2.solvePnP(
        FACE_3D_POINTS,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)

    pitch = normalize_angle(angles[0])
    yaw = normalize_angle(angles[1])
    roll = normalize_angle(angles[2])

    if not all(np.isfinite(v) for v in (pitch, yaw, roll)):
        return None

    return {
        "yaw": yaw,
        "pitch": pitch,
        "roll": roll
    }


# =========================================================
# DRAW LANDMARKS
# =========================================================

def draw_landmarks(frame, points):

    if points is None:
        return

    for point in points:

        cv2.circle(
            frame,
            (int(point[0]), int(point[1])),
            5,
            (0, 255, 255),
            -1
        )


# =========================================================
# DIRECTION CLASSIFIER
# =========================================================

class DirectionClassifier:

    def __init__(self):

        self.horizontal = "FORWARD"
        self.vertical = "LEVEL"
        self.tilt = "STRAIGHT"

    @staticmethod
    def classify_axis(
        value,
        current_state,
        positive_label,
        negative_label,
        enter_threshold,
        exit_threshold
    ):

        if current_state == positive_label:

            if value < exit_threshold:
                return "NEUTRAL"

            return positive_label

        if current_state == negative_label:

            if value > -exit_threshold:
                return "NEUTRAL"

            return negative_label

        if value >= enter_threshold:
            return positive_label

        if value <= -enter_threshold:
            return negative_label

        return "NEUTRAL"

    def update(self, yaw, pitch, roll):

        yaw_value = yaw * YAW_SIGN
        pitch_value = pitch * PITCH_SIGN
        roll_value = roll * ROLL_SIGN

        horizontal = self.classify_axis(
            yaw_value,
            self.horizontal,
            "TURNED RIGHT",
            "TURNED LEFT",
            YAW_ENTER,
            YAW_EXIT
        )

        downward = pitch_value < 0
        vertical = self.classify_axis(
            pitch_value,
            self.vertical,
            "LOOKING UP",
            "LOOKING DOWN",
            DOWN_ENTER if downward else PITCH_ENTER,
            DOWN_EXIT if downward else PITCH_EXIT
        )

        tilt = self.classify_axis(
            roll_value,
            self.tilt,
            "TILTED RIGHT",
            "TILTED LEFT",
            ROLL_ENTER,
            ROLL_EXIT
        )

        self.horizontal = (
            "FORWARD" if horizontal == "NEUTRAL" else horizontal
        )

        self.vertical = (
            "LEVEL" if vertical == "NEUTRAL" else vertical
        )

        self.tilt = (
            "STRAIGHT" if tilt == "NEUTRAL" else tilt
        )

        movements = []

        if self.horizontal != "FORWARD":
            movements.append(self.horizontal)

        if self.vertical != "LEVEL":
            movements.append(self.vertical)

        if not movements and self.tilt != "STRAIGHT":
            movements.append(self.tilt)

        direction = (
            " + ".join(movements)
            if movements
            else "LOOKING FORWARD"
        )

        return direction, self.horizontal, self.vertical, self.tilt

    def reset(self):

        self.horizontal = "FORWARD"
        self.vertical = "LEVEL"
        self.tilt = "STRAIGHT"


# =========================================================
# DISPLAY TEXT
# =========================================================

def draw_text(
    image,
    text,
    x,
    y,
    color=(230, 230, 230),
    scale=0.50,
    thickness=1
):

    cv2.putText(
        image,
        str(text),
        (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


# =========================================================
# MONITORING DASHBOARD
# =========================================================

def create_display(
    frame,
    points,
    yaw,
    pitch,
    roll,
    direction,
    horizontal,
    vertical,
    tilt,
    face_detected,
    calibration_active,
    calibration_count,
    calibrated,
    status_message,
    lost_frames
):

    height, width = frame.shape[:2]

    display = np.zeros(
        (height, width + PANEL_WIDTH, 3),
        dtype=np.uint8
    )

    display[:, :width] = frame

    panel_x = width
    panel_right = width + PANEL_WIDTH

    cv2.rectangle(
        display,
        (panel_x, 0),
        (panel_right, height),
        (27, 27, 27),
        -1
    )

    scale_factor = min(1.0, height / 720.0)

    title_scale = max(0.48, 0.76 * scale_factor)
    heading_scale = max(0.34, 0.46 * scale_factor)
    normal_scale = max(0.32, 0.41 * scale_factor)
    small_scale = max(0.29, 0.35 * scale_factor)

    gap = max(17, int(27 * scale_factor))
    small_gap = max(15, int(22 * scale_factor))

    x = panel_x + 20
    right_x = panel_right - 18
    content_width = panel_right - x - 18

    yellow = (0, 220, 255)
    white = (225, 225, 225)
    green = (80, 230, 100)
    orange = (0, 170, 255)
    red = (50, 50, 255)
    muted = (150, 150, 150)
    separator = (75, 75, 75)

    def put(text, y, color=white, scale=normal_scale, thickness=1):

        text = str(text)

        while text and cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            thickness
        )[0][0] > content_width:

            text = text[:-2] + "…"

        draw_text(
            display,
            text,
            x,
            y,
            color,
            scale,
            thickness
        )

    def rule(y):

        cv2.line(
            display,
            (x, y),
            (right_x, y),
            separator,
            1
        )

    # HEADER

    y = max(25, int(34 * scale_factor))

    put("INTELLIDRIVE", y, yellow, title_scale, 2)

    y += gap

    put(
        "HEAD POSITION MONITORING",
        y,
        white,
        small_scale
    )

    y += max(12, int(17 * scale_factor))

    rule(y)

    y += gap

    # 1. FACE TRACKING

    put(
        "1. FACE TRACKING",
        y,
        yellow,
        heading_scale,
        1
    )

    y += gap

    if face_detected:

        put(
            "Face status: FACE DETECTED",
            y,
            green,
            normal_scale
        )

    else:

        put(
            "Face status: NOT DETECTED",
            y,
            red,
            normal_scale
        )

    y += small_gap

    put(
        f"Lost frames: {lost_frames}",
        y,
        muted,
        small_scale
    )

    y += max(12, int(16 * scale_factor))

    rule(y)

    y += gap

    # 2. HEAD ROTATION ANGLES

    put(
        "2. HEAD ROTATION ANGLES",
        y,
        yellow,
        heading_scale,
        1
    )

    y += gap

    if yaw is None or pitch is None or roll is None:

        put(
            "Waiting for a clear face...",
            y,
            orange,
            normal_scale
        )

        y += small_gap

        put(
            "Keep your face within the camera view.",
            y,
            white,
            small_scale
        )

    else:

        put(
            f"Yaw (Left / Right): {yaw:+.1f} deg",
            y,
            yellow,
            normal_scale
        )

        y += small_gap

        put(
            f"Pitch (Up / Down): {pitch:+.1f} deg",
            y,
            yellow,
            normal_scale
        )

        y += small_gap

        put(
            f"Roll (Side Tilt): {roll:+.1f} deg",
            y,
            yellow,
            normal_scale
        )

    y += max(12, int(16 * scale_factor))

    rule(y)

    y += gap

    # 3. ESTIMATED HEAD DIRECTION

    put(
        "3. ESTIMATED HEAD DIRECTION",
        y,
        yellow,
        heading_scale,
        1
    )

    y += gap

    if not calibrated:

        if calibration_active:
            calibration_message = (
                f"Automatic calibration: "
                f"{calibration_count}/{CALIBRATION_FRAMES}"
            )
        else:
            calibration_message = "Waiting for a stable face position..."

        put(
            calibration_message,
            y,
            orange,
            small_scale
        )

    elif not face_detected or yaw is None:

        put(
            "Direction unavailable - face not detected",
            y,
            red,
            small_scale
        )

    else:

        direction_color = (
            green
            if direction == "LOOKING FORWARD"
            else orange
        )

        put(
            direction,
            y,
            direction_color,
            normal_scale,
            2
        )

        y += small_gap

        put(
            f"Horizontal: {horizontal}",
            y,
            white,
            small_scale
        )

        y += small_gap

        put(
            f"Vertical: {vertical}",
            y,
            white,
            small_scale
        )

        y += small_gap

        put(
            f"Side tilt: {tilt}",
            y,
            white,
            small_scale
        )

    y += max(12, int(16 * scale_factor))

    rule(y)

    y += gap

    # 4. CALIBRATION AND CONTROLS

    put(
        "4. CALIBRATION",
        y,
        yellow,
        heading_scale,
        1
    )

    y += gap

    if calibration_active:

        calibration_text = (
            f"Auto calibration: {calibration_count}/{CALIBRATION_FRAMES}"
        )
        calibration_color = orange

    elif calibrated:

        calibration_text = "Neutral position: CALIBRATED"
        calibration_color = green

    else:

        calibration_text = "Waiting for face / stable position"
        calibration_color = orange

    put(
        calibration_text,
        y,
        calibration_color,
        small_scale
    )

    y += small_gap

    put(
        "N - Recalibrate   R - Reset   Q - Quit",
        y,
        white,
        small_scale
    )

    # STATUS MESSAGE

    if status_message:

        status_y = height - max(7, int(9 * scale_factor))
        status_scale = max(0.27, 0.32 * scale_factor)

        status_text = str(status_message)

        while status_text and cv2.getTextSize(
            status_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            status_scale,
            1
        )[0][0] > content_width:

            status_text = status_text[:-2] + "…"

        if status_y - y >= max(10, int(13 * scale_factor)):

            draw_text(
                display,
                status_text,
                x,
                status_y,
                green,
                status_scale,
                1
            )

    return display


# =========================================================
# MAIN PROGRAM
# =========================================================

def main():

    camera = Camera()

    neutral_yaw = None
    neutral_pitch = None
    neutral_roll = None

    # Automatic calibration begins as soon as the program starts.
    calibration_active = True

    calibration_yaw = []
    calibration_pitch = []
    calibration_roll = []

    stability_history = deque(maxlen=STABILITY_FRAMES)

    yaw_history = deque(maxlen=SMOOTHING_FRAMES)
    pitch_history = deque(maxlen=SMOOTHING_FRAMES)
    roll_history = deque(maxlen=SMOOTHING_FRAMES)

    classifier = DirectionClassifier()

    status_message = (
        "Automatic calibration: face the camera and keep your head still."
    )

    lost_frames = 0

    def clear_calibration_samples():

        calibration_yaw.clear()
        calibration_pitch.clear()
        calibration_roll.clear()
        stability_history.clear()

    def is_head_stable():

        if len(stability_history) < STABILITY_FRAMES:
            return False

        values = np.asarray(stability_history, dtype=np.float64)

        yaw_range = float(np.ptp(values[:, 0]))
        pitch_range = float(np.ptp(values[:, 1]))
        roll_range = float(np.ptp(values[:, 2]))

        return (
            yaw_range <= MAX_STABLE_YAW_RANGE
            and pitch_range <= MAX_STABLE_PITCH_RANGE
            and roll_range <= MAX_STABLE_ROLL_RANGE
        )

    try:

        camera.start()

        with create_face_landmarker() as landmarker:

            print("\n======================================")
            print(" INTELLIDRIVE - HEAD POSE MONITORING")
            print("======================================")
            print("Automatic neutral-position calibration is ON.")
            print("Look directly at the camera and keep your head still.")
            print("N = Optional manual recalibration")
            print("R = Reset calibration")
            print("Q = Quit")
            print("======================================\n")

            while True:

                success, frame = camera.read()

                if not success or frame is None:

                    print("[WARNING] Camera frame unavailable.")
                    break

                height, width = frame.shape[:2]

                camera_matrix, distortion = create_camera_matrix(
                    width,
                    height
                )

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = time.perf_counter_ns() // 1_000_000

                results = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                face_detected = False
                points = None
                pose = None

                yaw = None
                pitch = None
                roll = None

                direction = "NO FACE DETECTED"
                horizontal = "UNKNOWN"
                vertical = "UNKNOWN"
                tilt = "UNKNOWN"

                # FACE DETECTION

                if results.face_landmarks:

                    points = extract_head_points(
                        results.face_landmarks[0],
                        width,
                        height
                    )

                    if points is not None:

                        face_detected = True
                        lost_frames = 0

                        draw_landmarks(frame, points)

                        pose = estimate_head_pose(
                            points,
                            camera_matrix,
                            distortion
                        )

                if not face_detected:

                    lost_frames += 1

                    if lost_frames == 1:

                        status_message = (
                            "Face lost. Move back into camera view."
                        )

                    # Do not keep partial calibration samples across
                    # a tracking interruption.

                    if calibration_active:
                        clear_calibration_samples()

                # PROCESS HEAD ANGLES

                if pose is not None:

                    raw_yaw = pose["yaw"]
                    raw_pitch = pose["pitch"]
                    raw_roll = pose["roll"]

                    if calibration_active:

                        stability_history.append(
                            (raw_yaw, raw_pitch, raw_roll)
                        )

                        if is_head_stable():

                            calibration_yaw.append(raw_yaw)
                            calibration_pitch.append(raw_pitch)
                            calibration_roll.append(raw_roll)

                            status_message = (
                                "Hold still. Setting your neutral position..."
                            )

                        else:

                            calibration_yaw.clear()
                            calibration_pitch.clear()
                            calibration_roll.clear()

                            status_message = (
                                "Face the camera and keep your head still."
                            )

                        if len(calibration_yaw) >= CALIBRATION_FRAMES:

                            neutral_yaw = get_median(calibration_yaw)
                            neutral_pitch = get_median(calibration_pitch)
                            neutral_roll = get_median(calibration_roll)

                            calibration_active = False

                            clear_calibration_samples()

                            yaw_history.clear()
                            pitch_history.clear()
                            roll_history.clear()

                            classifier.reset()

                            status_message = (
                                "Automatic calibration completed."
                            )

                            print(
                                "[INFO] Automatic neutral position calibrated."
                            )

                    if neutral_yaw is not None:

                        relative_yaw = angle_difference(
                            raw_yaw,
                            neutral_yaw
                        )

                        relative_pitch = angle_difference(
                            raw_pitch,
                            neutral_pitch
                        )

                        relative_roll = angle_difference(
                            raw_roll,
                            neutral_roll
                        )

                        yaw_history.append(relative_yaw)
                        pitch_history.append(relative_pitch)
                        roll_history.append(relative_roll)

                        yaw = get_median(yaw_history)
                        pitch = get_median(pitch_history)
                        roll = get_median(roll_history)

                        (
                            direction,
                            horizontal,
                            vertical,
                            tilt
                        ) = classifier.update(
                            yaw,
                            pitch,
                            roll
                        )

                    else:

                        yaw = raw_yaw
                        pitch = raw_pitch
                        roll = raw_roll

                        direction = "AUTOMATIC CALIBRATION"

                # DISPLAY

                display = create_display(
                    frame,
                    points,
                    yaw,
                    pitch,
                    roll,
                    direction,
                    horizontal,
                    vertical,
                    tilt,
                    face_detected,
                    calibration_active,
                    len(calibration_yaw),
                    neutral_yaw is not None,
                    status_message,
                    lost_frames
                )

                cv2.imshow(WINDOW_NAME, display)

                # KEYBOARD CONTROLS

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    break

                elif key == ord("n"):

                    if pose is not None:

                        calibration_active = True

                        neutral_yaw = None
                        neutral_pitch = None
                        neutral_roll = None

                        clear_calibration_samples()

                        yaw_history.clear()
                        pitch_history.clear()
                        roll_history.clear()

                        classifier.reset()

                        status_message = (
                            "Manual recalibration: face camera and hold still."
                        )

                        print(
                            "[INFO] Manual recalibration started. "
                            "Face the camera and keep your head still."
                        )

                    else:

                        status_message = (
                            "Cannot calibrate: face not detected."
                        )

                        print(
                            "[WARNING] Face not detected. "
                            "Cannot start calibration."
                        )

                elif key == ord("r"):

                    neutral_yaw = None
                    neutral_pitch = None
                    neutral_roll = None

                    calibration_active = True

                    clear_calibration_samples()

                    yaw_history.clear()
                    pitch_history.clear()
                    roll_history.clear()

                    classifier.reset()

                    status_message = (
                        "Calibration reset. Face the camera and hold still."
                    )

                    print(
                        "[INFO] Calibration reset. "
                        "Automatic calibration restarted."
                    )

    except KeyboardInterrupt:

        print("[INFO] Program interrupted.")

    except Exception as error:

        print(f"[ERROR] {error}")
        raise

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("[INFO] Head pose monitoring stopped.")


if __name__ == "__main__":
    main()
