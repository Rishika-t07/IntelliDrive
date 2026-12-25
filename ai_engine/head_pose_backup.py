
import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path
from collections import deque

from ai_engine.camera import Camera


# =========================================================
# INTELLIDRIVE - HEAD POSE MONITOR
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"

WINDOW_NAME = "IntelliDrive - Head Pose Monitoring"

PANEL_WIDTH = 480

FACE_DETECTION_CONFIDENCE = 0.35
FACE_PRESENCE_CONFIDENCE = 0.35
FACE_TRACKING_CONFIDENCE = 0.35

CALIBRATION_FRAMES = 45
STABILITY_FRAMES = 15
SMOOTHING_FRAMES = 5

MAX_STABLE_YAW_RANGE = 8.0
MAX_STABLE_PITCH_RANGE = 8.0
MAX_STABLE_ROLL_RANGE = 10.0

# Lower thresholds for easier movement recognition.
YAW_ENTER = 12.0
YAW_EXIT = 7.0

PITCH_ENTER = 12.0
PITCH_EXIT = 7.0

ROLL_ENTER = 22.0
ROLL_EXIT = 12.0

YAW_SIGN = 1
PITCH_SIGN = -1
ROLL_SIGN = 1

CONFIRM_FRAMES = 3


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
# MEDIAPIPE FACE LANDMARKER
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

    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


# =========================================================
# LANDMARK EXTRACTION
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
# HEAD POSE ESTIMATION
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
# DRAW FACE LANDMARKS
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

        self.stable_direction = "LOOKING FORWARD"
        self.candidate_direction = "LOOKING FORWARD"
        self.candidate_frames = 0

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

            if value <= -enter_threshold:
                return negative_label

            if value < exit_threshold:
                return "NEUTRAL"

            return positive_label

        if current_state == negative_label:

            if value >= enter_threshold:
                return positive_label

            if value > -exit_threshold:
                return "NEUTRAL"

            return negative_label

        if value >= enter_threshold:
            return positive_label

        if value <= -enter_threshold:
            return negative_label

        return "NEUTRAL"

    def update(self, yaw, pitch, roll):

        yaw_value = float(yaw) * YAW_SIGN
        pitch_value = float(pitch) * PITCH_SIGN
        roll_value = float(roll) * ROLL_SIGN

        # Horizontal movement

        horizontal = self.classify_axis(
            yaw_value,
            self.horizontal,
            "TURNED RIGHT",
            "TURNED LEFT",
            YAW_ENTER,
            YAW_EXIT
        )

        # Vertical movement

        vertical = self.classify_axis(
            pitch_value,
            self.vertical,
            "LOOKING UP",
            "LOOKING DOWN",
            PITCH_ENTER,
            PITCH_EXIT
        )

        # Side tilt is tracked separately.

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

        # Choose one primary direction.
        # Compare normalized yaw and pitch magnitudes.

        horizontal_strength = (
            abs(yaw_value) / YAW_ENTER
            if self.horizontal != "FORWARD"
            else 0.0
        )

        vertical_strength = (
            abs(pitch_value) / PITCH_ENTER
            if self.vertical != "LEVEL"
            else 0.0
        )

        if horizontal_strength == 0 and vertical_strength == 0:

            proposed = "LOOKING FORWARD"

        elif horizontal_strength >= vertical_strength:

            proposed = self.horizontal

        else:

            proposed = self.vertical

        # Require consecutive matching frames.

        if proposed == self.candidate_direction:

            self.candidate_frames += 1

        else:

            self.candidate_direction = proposed
            self.candidate_frames = 1

        if self.candidate_frames >= CONFIRM_FRAMES:

            self.stable_direction = self.candidate_direction

        return (
            self.stable_direction,
            self.horizontal,
            self.vertical,
            self.tilt
        )

    def reset(self):

        self.horizontal = "FORWARD"
        self.vertical = "LEVEL"
        self.tilt = "STRAIGHT"

        self.stable_direction = "LOOKING FORWARD"
        self.candidate_direction = "LOOKING FORWARD"
        self.candidate_frames = 0


# =========================================================
# REUSABLE HEAD POSE MONITOR
# =========================================================

class HeadPoseMonitor:

    def __init__(self):

        self.neutral_yaw = None
        self.neutral_pitch = None
        self.neutral_roll = None

        self.calibration_active = True

        self.calibration_yaw = []
        self.calibration_pitch = []
        self.calibration_roll = []

        self.stability_history = deque(maxlen=STABILITY_FRAMES)

        self.yaw_history = deque(maxlen=SMOOTHING_FRAMES)
        self.pitch_history = deque(maxlen=SMOOTHING_FRAMES)
        self.roll_history = deque(maxlen=SMOOTHING_FRAMES)

        self.classifier = DirectionClassifier()

        self.lost_frames = 0

    @property
    def calibrated(self):
        return self.neutral_yaw is not None

    def reset_calibration(self):

        self.neutral_yaw = None
        self.neutral_pitch = None
        self.neutral_roll = None

        self.calibration_active = True

        self.calibration_yaw.clear()
        self.calibration_pitch.clear()
        self.calibration_roll.clear()

        self.stability_history.clear()

        self.yaw_history.clear()
        self.pitch_history.clear()
        self.roll_history.clear()

        self.classifier.reset()

    def _clear_calibration_samples(self):

        self.calibration_yaw.clear()
        self.calibration_pitch.clear()
        self.calibration_roll.clear()
        self.stability_history.clear()

    def _is_head_stable(self):

        if len(self.stability_history) < STABILITY_FRAMES:
            return False

        values = np.asarray(
            self.stability_history,
            dtype=np.float64
        )

        return (
            np.ptp(values[:, 0]) <= MAX_STABLE_YAW_RANGE
            and np.ptp(values[:, 1]) <= MAX_STABLE_PITCH_RANGE
            and np.ptp(values[:, 2]) <= MAX_STABLE_ROLL_RANGE
        )

    def _empty_result(self, status):

        return {
            "face_detected": False,
            "calibrated": self.calibrated,
            "calibration_active": self.calibration_active,
            "calibration_count": len(self.calibration_yaw),
            "yaw": None,
            "pitch": None,
            "roll": None,
            "direction": "NO FACE DETECTED",
            "horizontal": "UNKNOWN",
            "vertical": "UNKNOWN",
            "tilt": "UNKNOWN",
            "distracted": None,
            "status": status,
            "lost_frames": self.lost_frames
        }

    def update(self, face_landmarks, frame_width, frame_height):

        if face_landmarks is None:

            self.lost_frames += 1

            if self.calibration_active:
                self._clear_calibration_samples()

            self.classifier.reset()

            return self._empty_result("Face not detected")

        points = extract_head_points(
            face_landmarks,
            frame_width,
            frame_height
        )

        if points is None:

            self.lost_frames += 1

            if self.calibration_active:
                self._clear_calibration_samples()

            self.classifier.reset()

            return self._empty_result("Face landmarks unreliable")

        self.lost_frames = 0

        camera_matrix, distortion = create_camera_matrix(
            frame_width,
            frame_height
        )

        pose = estimate_head_pose(
            points,
            camera_matrix,
            distortion
        )

        if pose is None:
            return self._empty_result("Head pose unavailable")

        raw_yaw = pose["yaw"]
        raw_pitch = pose["pitch"]
        raw_roll = pose["roll"]

        status = "Monitoring"

        # AUTOMATIC CALIBRATION

        if self.calibration_active:

            self.stability_history.append(
                (raw_yaw, raw_pitch, raw_roll)
            )

            if self._is_head_stable():

                self.calibration_yaw.append(raw_yaw)
                self.calibration_pitch.append(raw_pitch)
                self.calibration_roll.append(raw_roll)

                status = "Calibrating neutral position"

            else:

                self.calibration_yaw.clear()
                self.calibration_pitch.clear()
                self.calibration_roll.clear()

                status = "Keep your head still and face the camera"

            if len(self.calibration_yaw) >= CALIBRATION_FRAMES:

                self.neutral_yaw = get_median(self.calibration_yaw)
                self.neutral_pitch = get_median(self.calibration_pitch)
                self.neutral_roll = get_median(self.calibration_roll)

                self.calibration_active = False

                self._clear_calibration_samples()

                self.yaw_history.clear()
                self.pitch_history.clear()
                self.roll_history.clear()

                self.classifier.reset()

                status = "Calibration completed"

        if not self.calibrated:

            return {
                "face_detected": True,
                "calibrated": False,
                "calibration_active": True,
                "calibration_count": len(self.calibration_yaw),
                "yaw": raw_yaw,
                "pitch": raw_pitch,
                "roll": raw_roll,
                "direction": "AUTOMATIC CALIBRATION",
                "horizontal": "UNKNOWN",
                "vertical": "UNKNOWN",
                "tilt": "UNKNOWN",
                "distracted": None,
                "status": status,
                "lost_frames": self.lost_frames
            }

        # RELATIVE ANGLES

        yaw = angle_difference(raw_yaw, self.neutral_yaw)
        pitch = angle_difference(raw_pitch, self.neutral_pitch)
        roll = angle_difference(raw_roll, self.neutral_roll)

        self.yaw_history.append(yaw)
        self.pitch_history.append(pitch)
        self.roll_history.append(roll)

        yaw = get_median(self.yaw_history)
        pitch = get_median(self.pitch_history)
        roll = get_median(self.roll_history)

        direction, horizontal, vertical, tilt = (
            self.classifier.update(yaw, pitch, roll)
        )

        distracted = direction != "LOOKING FORWARD"

        return {
            "face_detected": True,
            "calibrated": True,
            "calibration_active": False,
            "calibration_count": CALIBRATION_FRAMES,
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "direction": direction,
            "horizontal": horizontal,
            "vertical": vertical,
            "tilt": tilt,
            "distracted": distracted,
            "status": status,
            "lost_frames": self.lost_frames
        }


# =========================================================
# DISPLAY HELPERS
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


def create_display(frame, points, result, status_message):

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

    scale = min(1.0, height / 720.0)

    title_scale = max(0.48, 0.76 * scale)
    heading_scale = max(0.34, 0.46 * scale)
    normal_scale = max(0.32, 0.41 * scale)
    small_scale = max(0.29, 0.35 * scale)

    gap = max(17, int(27 * scale))
    small_gap = max(15, int(22 * scale))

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

    def put(text, y, color=white, text_scale=normal_scale, thickness=1):

        text = str(text)

        while text and cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            text_scale,
            thickness
        )[0][0] > content_width:

            text = text[:-2] + "…"

        draw_text(
            display,
            text,
            x,
            y,
            color,
            text_scale,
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

    face_detected = result["face_detected"]
    calibrated = result["calibrated"]

    y = max(25, int(34 * scale))

    # HEADER

    put("INTELLIDRIVE", y, yellow, title_scale, 2)

    y += gap

    put(
        "HEAD POSITION MONITORING",
        y,
        white,
        small_scale
    )

    y += max(12, int(17 * scale))

    rule(y)

    y += gap

    # FACE TRACKING

    put("1. FACE TRACKING", y, yellow, heading_scale)

    y += gap

    if face_detected:

        put("Face status: FACE DETECTED", y, green)

    else:

        put("Face status: NOT DETECTED", y, red)

    y += small_gap

    put(
        f"Lost frames: {result['lost_frames']}",
        y,
        muted,
        small_scale
    )

    y += max(12, int(16 * scale))

    rule(y)

    y += gap

    # ANGLES

    put("2. HEAD ROTATION ANGLES", y, yellow, heading_scale)

    y += gap

    if result["yaw"] is None:

        put("Waiting for a clear face...", y, orange)

    else:

        put(
            f"Yaw (Left / Right): {result['yaw']:+.1f} deg",
            y,
            yellow
        )

        y += small_gap

        put(
            f"Pitch (Up / Down): {result['pitch']:+.1f} deg",
            y,
            yellow
        )

        y += small_gap

        put(
            f"Roll (Side Tilt): {result['roll']:+.1f} deg",
            y,
            yellow
        )

    y += max(12, int(16 * scale))

    rule(y)

    y += gap

    # PRIMARY DIRECTION

    put("3. ESTIMATED HEAD DIRECTION", y, yellow, heading_scale)

    y += gap

    if not calibrated:

        calibration_message = (
            f"Automatic calibration: "
            f"{result['calibration_count']}/{CALIBRATION_FRAMES}"
        )

        put(calibration_message, y, orange, small_scale)

    elif not face_detected:

        put("Direction unavailable", y, red)

    else:

        direction = result["direction"]

        direction_color = (
            green if direction == "LOOKING FORWARD" else orange
        )

        put(
            direction,
            y,
            direction_color,
            normal_scale,
            2
        )

    y += max(12, int(16 * scale))

    rule(y)

    y += gap

    # CALIBRATION

    put("4. CALIBRATION", y, yellow, heading_scale)

    y += gap

    if result["calibration_active"]:

        put(
            f"Automatic calibration: "
            f"{result['calibration_count']}/{CALIBRATION_FRAMES}",
            y,
            orange,
            small_scale
        )

    elif calibrated:

        put(
            "Neutral position: CALIBRATED",
            y,
            green,
            small_scale
        )

    else:

        put("Waiting for face", y, orange, small_scale)

    y += small_gap

    put(
        "N - Recalibrate   R - Reset   Q - Quit",
        y,
        white,
        small_scale
    )

    # STATUS MESSAGE

    if status_message:

        status_y = height - max(7, int(9 * scale))
        status_scale = max(0.27, 0.32 * scale)

        status_text = str(status_message)

        while status_text and cv2.getTextSize(
            status_text,
            cv2.FONT_HERSHEY_SIMPLEX,
            status_scale,
            1
        )[0][0] > content_width:

            status_text = status_text[:-2] + "…"

        if status_y - y >= max(10, int(13 * scale)):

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
    monitor = HeadPoseMonitor()

    status_message = (
        "Automatic calibration: face the camera and keep your head still."
    )

    try:

        camera.start()

        with create_face_landmarker() as landmarker:

            print("\n======================================")
            print(" INTELLIDRIVE - HEAD POSE MONITORING")
            print("======================================")
            print("Automatic neutral-position calibration is ON.")
            print("Face the camera and keep your head still.")
            print("N = Recalibrate")
            print("R = Reset calibration")
            print("Q = Quit")
            print("======================================\n")

            while True:

                success, frame = camera.read()

                if not success or frame is None:

                    print("[WARNING] Camera frame unavailable.")
                    break

                height, width = frame.shape[:2]

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = time.perf_counter_ns() // 1_000_000

                results = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                face_landmarks = (
                    results.face_landmarks[0]
                    if results.face_landmarks
                    else None
                )

                result = monitor.update(
                    face_landmarks,
                    width,
                    height
                )

                points = None

                if face_landmarks is not None:

                    points = extract_head_points(
                        face_landmarks,
                        width,
                        height
                    )

                    draw_landmarks(frame, points)

                if result["status"] == "Calibration completed":

                    status_message = "Automatic calibration completed."

                    print("[INFO] Neutral position calibrated.")

                elif not result["face_detected"]:

                    status_message = result["status"]

                elif result["calibration_active"]:

                    status_message = result["status"]

                else:

                    status_message = "Head pose monitoring active."

                display = create_display(
                    frame,
                    points,
                    result,
                    status_message
                )

                cv2.imshow(WINDOW_NAME, display)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    break

                elif key == ord("n"):

                    if result["face_detected"]:

                        monitor.reset_calibration()

                        status_message = (
                            "Recalibration started. Face the camera and hold still."
                        )

                        print("[INFO] Manual recalibration started.")

                    else:

                        status_message = (
                            "Cannot recalibrate: face not detected."
                        )

                elif key == ord("r"):

                    monitor.reset_calibration()

                    status_message = (
                        "Calibration reset. Face the camera and hold still."
                    )

                    print("[INFO] Calibration reset.")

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
