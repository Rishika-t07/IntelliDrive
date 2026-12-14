
import cv2
import time
from pathlib import Path
from collections import deque
from math import hypot
from ultralytics import YOLO

from ai_engine.camera import Camera


# =========================================================
# INTELLIDRIVE - PHONE DETECTION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"

WINDOW_NAME = "IntelliDrive - Mobile Phone Detection"

PANEL_WIDTH = 430

# COCO class ID for cell phone
PHONE_CLASS_ID = 67

# Detection settings
CONFIDENCE_THRESHOLD = 0.28
IMAGE_SIZE = 1024
IOU_THRESHOLD = 0.40
MAX_DETECTIONS = 10

# Keep augmentation disabled initially for better FPS.
# We can test augmented inference separately.
USE_AUGMENTATION = False

# Tracking and confirmation settings
TRACK_HISTORY = 5
MIN_TRACK_HITS = 3
TRACK_TIMEOUT = 1.2
MATCH_IOU_THRESHOLD = 0.15
MAX_CENTER_DISTANCE_RATIO = 0.12

# Duplicate removal
DUPLICATE_IOU = 0.25
DUPLICATE_CONTAINMENT = 0.70


# =========================================================
# LOAD MODEL
# =========================================================

def load_model():
    print("\n[INFO] Loading YOLOv8 Nano...")

    if MODEL_PATH.exists():
        model = YOLO(str(MODEL_PATH))
    else:
        model = YOLO("yolov8n.pt")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(MODEL_PATH))

    print("[INFO] Model loaded successfully.")
    return model


# =========================================================
# BOX CALCULATIONS
# =========================================================

def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_containment(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))

    return intersection / min(area_a, area_b)


def box_center(box):
    x1, y1, x2, y2 = box
    return (
        (x1 + x2) / 2,
        (y1 + y2) / 2
    )


# =========================================================
# REMOVE DUPLICATE DETECTIONS
# =========================================================

def remove_duplicate_detections(detections):
    if not detections:
        return []

    detections = sorted(
        detections,
        key=lambda item: item["confidence"],
        reverse=True
    )

    unique = []

    for candidate in detections:
        duplicate = False

        for accepted in unique:
            iou = calculate_iou(
                candidate["box"],
                accepted["box"]
            )

            containment = calculate_containment(
                candidate["box"],
                accepted["box"]
            )

            if (
                iou >= DUPLICATE_IOU or
                containment >= DUPLICATE_CONTAINMENT
            ):
                duplicate = True
                break

        if not duplicate:
            unique.append(candidate)

    return unique


# =========================================================
# PHONE DETECTION
# =========================================================

def detect_phone(model, frame):
    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        classes=[PHONE_CLASS_ID],
        max_det=MAX_DETECTIONS,
        augment=USE_AUGMENTATION,
        verbose=False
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
                "box": (x1, y1, x2, y2)
            })

    return remove_duplicate_detections(detections)


# =========================================================
# TEMPORAL OBJECT TRACKING
# =========================================================

class PhoneTracker:

    def __init__(self):
        self.tracks = []
        self.next_id = 1

        self.total_events = 0
        self.previous_confirmed = False

    def update(self, detections, timestamp, frame_shape):
        frame_height, frame_width = frame_shape[:2]

        frame_diagonal = hypot(
            frame_width,
            frame_height
        )

        matched_track_ids = set()

        # Match each detection with an existing track.
        for detection in detections:
            best_track = None
            best_score = -1

            detection_center = box_center(
                detection["box"]
            )

            for track in self.tracks:
                if track["id"] in matched_track_ids:
                    continue

                iou = calculate_iou(
                    detection["box"],
                    track["box"]
                )

                track_center = box_center(track["box"])

                center_distance = hypot(
                    detection_center[0] - track_center[0],
                    detection_center[1] - track_center[1]
                )

                distance_ratio = (
                    center_distance / max(1, frame_diagonal)
                )

                if (
                    iou >= MATCH_IOU_THRESHOLD or
                    distance_ratio <= MAX_CENTER_DISTANCE_RATIO
                ):
                    score = iou - distance_ratio * 0.2

                    if score > best_score:
                        best_score = score
                        best_track = track

            if best_track is not None:
                best_track["box"] = detection["box"]
                best_track["confidence"] = detection["confidence"]
                best_track["last_seen"] = timestamp
                best_track["history"].append(True)

                matched_track_ids.add(best_track["id"])

            else:
                new_track = {
                    "id": self.next_id,
                    "box": detection["box"],
                    "confidence": detection["confidence"],
                    "last_seen": timestamp,
                    "history": deque(
                        [True],
                        maxlen=TRACK_HISTORY
                    )
                }

                self.tracks.append(new_track)
                matched_track_ids.add(self.next_id)
                self.next_id += 1

        # Add negative observations to tracks that were not matched.
        for track in self.tracks:
            if track["id"] not in matched_track_ids:
                track["history"].append(False)

        # Remove tracks that have disappeared.
        self.tracks = [
            track for track in self.tracks
            if timestamp - track["last_seen"] <= TRACK_TIMEOUT
        ]

        confirmed_tracks = []

        for track in self.tracks:
            positive_hits = sum(track["history"])

            if (
                positive_hits >= MIN_TRACK_HITS and
                timestamp - track["last_seen"] <= 0.5
            ):
                confirmed_tracks.append(track)

        confirmed = len(confirmed_tracks) > 0

        if confirmed and not self.previous_confirmed:
            self.total_events += 1

        self.previous_confirmed = confirmed

        return {
            "confirmed": confirmed,
            "confirmed_tracks": confirmed_tracks,
            "candidate_count": len(detections),
            "unique_phones": len(confirmed_tracks),
            "total_events": self.total_events
        }


# =========================================================
# DRAW DETECTIONS
# =========================================================

def draw_detections(frame, detections, tracking_status):
    confirmed_ids = {
        track["id"]
        for track in tracking_status["confirmed_tracks"]
    }

    for detection in detections:
        track_id = detection.get("track_id")

        x1, y1, x2, y2 = detection["box"]
        confidence = detection["confidence"]

        if track_id in confirmed_ids:
            color = (0, 200, 0)
            label = f"PHONE #{track_id} {confidence * 100:.1f}%"
        else:
            color = (0, 165, 255)
            label = f"CANDIDATE {confidence * 100:.1f}%"

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        text_size = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            2
        )[0]

        label_top = max(0, y1 - 30)

        cv2.rectangle(
            frame,
            (x1, label_top),
            (min(frame.shape[1] - 1, x1 + text_size[0] + 10), y1),
            color,
            -1
        )

        cv2.putText(
            frame,
            label,
            (x1 + 5, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    return frame


# =========================================================
# DASHBOARD
# =========================================================

def create_dashboard(
    frame,
    tracking_status,
    detections,
    fps
):
    height, width = frame.shape[:2]

    dashboard_height = max(height, 650)
    dashboard_width = width + PANEL_WIDTH

    display = cv2.copyMakeBorder(
        frame,
        0,
        dashboard_height - height,
        0,
        PANEL_WIDTH,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25)
    )

    panel_x = width

    yellow = (0, 220, 255)
    white = (235, 235, 235)
    green = (70, 230, 100)
    red = (50, 50, 255)
    orange = (0, 165, 255)
    grey = (160, 160, 160)

    def put(text, y, color=white, scale=0.52, thickness=1):
        cv2.putText(
            display,
            str(text),
            (panel_x + 22, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA
        )

    def separator(y):
        cv2.line(
            display,
            (panel_x + 20, y),
            (panel_x + PANEL_WIDTH - 20, y),
            (75, 75, 75),
            1
        )

    confirmed = tracking_status["confirmed"]
    confirmed_tracks = tracking_status["confirmed_tracks"]

    # Header
    put("INTELLIDRIVE", 45, yellow, 0.85, 2)
    put("MOBILE PHONE DETECTION", 80, white, 0.45)
    separator(105)

    # Status
    put("PHONE DETECTION STATUS", 145, yellow, 0.52)

    if confirmed:
        put("PHONE DETECTED", 195, red, 0.72, 2)
        put(
            "Phone detection confirmed across frames",
            230,
            white,
            0.39
        )
    else:
        put("NO PHONE CONFIRMED", 195, green, 0.62, 2)
        put(
            "Checking for a consistent phone object...",
            230,
            grey,
            0.37
        )

    put(
        f"Confirmed phones: {len(confirmed_tracks)}",
        275,
        white,
        0.43
    )

    put(
        f"Current candidates: {len(detections)}",
        305,
        orange if detections else grey,
        0.43
    )

    separator(335)

    # Detection details
    put("DETECTION DETAILS", 375, yellow, 0.52)

    if confirmed_tracks:
        for index, track in enumerate(confirmed_tracks[:4]):
            put(
                f"Phone #{track['id']}: "
                f"{track['confidence'] * 100:.1f}% confidence",
                420 + index * 32,
                green,
                0.40
            )

    elif detections:
        for index, detection in enumerate(detections[:4]):
            put(
                f"Candidate {index + 1}: "
                f"{detection['confidence'] * 100:.1f}%",
                420 + index * 32,
                orange,
                0.40
            )

    else:
        put(
            "No phone candidate in current frame",
            420,
            grey,
            0.39
        )

    separator(565)

    # Compact system information
    put("SYSTEM STATUS", 605, yellow, 0.52)

    put(f"Processing speed: {fps:.1f} FPS", 640, white, 0.40)
    put(
        f"Detection events: {tracking_status['total_events']}",
        670,
        white,
        0.40
    )

    put(
        f"Model: YOLOv8 Nano | Input: {IMAGE_SIZE}",
        dashboard_height - 45,
        grey,
        0.36
    )

    put(
        "Q - Quit",
        dashboard_height - 15,
        grey,
        0.40
    )

    return display


# =========================================================
# MAIN PROGRAM
# =========================================================

def main():
    camera = Camera()
    tracker = PhoneTracker()

    previous_time = time.perf_counter()
    fps = 0.0

    try:
        model = load_model()
        camera.start()

        print("\n====================================")
        print(" INTELLIDRIVE PHONE DETECTION")
        print("====================================")
        print("Model: YOLOv8 Nano")
        print("Confidence:", CONFIDENCE_THRESHOLD)
        print("Image size:", IMAGE_SIZE)
        print("Augmentation:", USE_AUGMENTATION)
        print("Duplicate removal: ENABLED")
        print("Object tracking: ENABLED")
        print("Confirmation: 3 detections in 5 observations")
        print("Press Q to quit.")
        print("====================================\n")

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print("[WARNING] Camera frame unavailable.")
                break

            timestamp = time.perf_counter()

            # Detect phone candidates.
            detections = detect_phone(model, frame)

            # Match detections across frames.
            tracking_status = tracker.update(
                detections,
                timestamp,
                frame.shape
            )

            # Associate current detections with their tracks for drawing.
            for detection in detections:
                best_track = None
                best_iou = 0.0

                for track in tracker.tracks:
                    iou = calculate_iou(
                        detection["box"],
                        track["box"]
                    )

                    if iou > best_iou:
                        best_iou = iou
                        best_track = track

                if best_track is not None and best_iou > 0.05:
                    detection["track_id"] = best_track["id"]
                else:
                    detection["track_id"] = None

            frame = draw_detections(
                frame,
                detections,
                tracking_status
            )

            # Calculate FPS.
            elapsed = timestamp - previous_time

            if elapsed > 0:
                current_fps = 1.0 / elapsed

                if fps == 0:
                    fps = current_fps
                else:
                    fps = 0.8 * fps + 0.2 * current_fps

            previous_time = timestamp

            # Dashboard
            display = create_dashboard(
                frame,
                tracking_status,
                detections,
                fps
            )

            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    except KeyboardInterrupt:
        print("[INFO] Program interrupted.")

    except Exception as error:
        print("[ERROR]", error)
        raise

    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("[INFO] Phone detection stopped.")


if __name__ == "__main__":
    main()
