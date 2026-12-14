
import cv2
import time
from pathlib import Path
from collections import deque
from ultralytics import YOLO

from ai_engine.camera import Camera


# =========================================================
# INTELLIDRIVE - PHONE DETECTION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"

WINDOW_NAME = "IntelliDrive - Phone Detection"

PHONE_CLASS_ID = 67

# Detection settings
CONFIDENCE_THRESHOLD = 0.18
IMAGE_SIZE = 960
IOU_THRESHOLD = 0.50
MAX_DETECTIONS = 10

# ByteTrack settings
TRACKER_CONFIG = "bytetrack.yaml"
TRACK_HISTORY = 3
MIN_TRACK_HITS = 2
TRACK_TIMEOUT = 1.0
CONFIRMED_TIMEOUT = 0.6

# Dashboard
PANEL_WIDTH = 390
MIN_DASHBOARD_HEIGHT = 650


# =========================================================
# LOAD MODEL
# =========================================================

def load_model():
    print("\n[INFO] Loading YOLOv8 Nano...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Place yolov8n.pt inside the models folder."
        )

    model = YOLO(str(MODEL_PATH))

    print("[INFO] Model loaded successfully.")
    return model


# =========================================================
# PHONE DETECTION + BYTE TRACKING
# =========================================================

def detect_phone(model, frame):
    results = model.track(
        source=frame,
        persist=True,
        tracker=TRACKER_CONFIG,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        classes=[PHONE_CLASS_ID],
        max_det=MAX_DETECTIONS,
        verbose=False
    )

    detections = []

    for result in results:

        if result.boxes is None:
            continue

        boxes = result.boxes

        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()

        if boxes.id is not None:
            track_ids = boxes.id.int().cpu().tolist()
        else:
            track_ids = [None] * len(coordinates)

        frame_height, frame_width = frame.shape[:2]

        for coords, confidence, track_id in zip(
            coordinates, confidences, track_ids
        ):

            x1, y1, x2, y2 = map(int, coords)

            x1 = max(0, min(x1, frame_width - 1))
            y1 = max(0, min(y1, frame_height - 1))
            x2 = max(0, min(x2, frame_width - 1))
            y2 = max(0, min(y2, frame_height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append({
                "box": (x1, y1, x2, y2),
                "confidence": float(confidence),
                "track_id": track_id,
                "confirmed": False
            })

    return detections


# =========================================================
# TRACK CONFIRMATION
# =========================================================

class PhoneTracker:

    def __init__(self):
        self.history = {}
        self.last_seen = {}

        self.total_events = 0
        self.previous_confirmed = False

    def update(self, detections, timestamp):

        # Mark all existing tracks as missing in this frame.
        for track_id in list(self.history):
            self.history[track_id].append(False)

        # Update tracks detected in this frame.
        for detection in detections:

            track_id = detection["track_id"]

            if track_id is None:
                continue

            if track_id not in self.history:
                self.history[track_id] = deque(
                    [True],
                    maxlen=TRACK_HISTORY
                )
            else:
                self.history[track_id][-1] = True

            self.last_seen[track_id] = timestamp

        # Remove expired tracks.
        expired_ids = [
            track_id
            for track_id, last_time in self.last_seen.items()
            if timestamp - last_time > TRACK_TIMEOUT
        ]

        for track_id in expired_ids:
            self.history.pop(track_id, None)
            self.last_seen.pop(track_id, None)

        # Find confirmed tracks.
        confirmed_ids = set()

        for track_id, observations in self.history.items():

            hits = sum(observations)

            recently_seen = (
                timestamp - self.last_seen[track_id]
                <= CONFIRMED_TIMEOUT
            )

            if hits >= MIN_TRACK_HITS and recently_seen:
                confirmed_ids.add(track_id)

        # Mark individual detections.
        for detection in detections:
            track_id = detection["track_id"]

            detection["confirmed"] = (
                track_id is not None
                and track_id in confirmed_ids
            )

        confirmed = len(confirmed_ids) > 0

        # Count new detection events.
        if confirmed and not self.previous_confirmed:
            self.total_events += 1

        self.previous_confirmed = confirmed

        return {
            "confirmed": confirmed,
            "confirmed_ids": confirmed_ids,
            "unique_phones": len(confirmed_ids),
            "candidate_count": len(detections),
            "total_events": self.total_events
        }


# =========================================================
# DRAW PHONE BOXES
# =========================================================

def draw_detections(frame, detections):

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        confidence = detection["confidence"]
        track_id = detection["track_id"]

        if detection["confirmed"]:
            color = (0, 200, 0)

            label = (
                f"PHONE #{track_id} "
                f"{confidence * 100:.0f}%"
            )

        else:
            color = (0, 165, 255)

            label = (
                f"CANDIDATE "
                f"{confidence * 100:.0f}%"
            )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        text_y = max(22, y1 - 10)

        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA
        )

    return frame


# =========================================================
# OUTPUT DASHBOARD
# =========================================================

def create_dashboard(frame, detections, status, fps):

    frame_height, frame_width = frame.shape[:2]

    dashboard_height = max(
        frame_height,
        MIN_DASHBOARD_HEIGHT
    )

    dashboard_width = frame_width + PANEL_WIDTH

    display = cv2.copyMakeBorder(
        frame,
        0,
        dashboard_height - frame_height,
        0,
        PANEL_WIDTH,
        cv2.BORDER_CONSTANT,
        value=(22, 27, 37)
    )

    panel_x = frame_width

    white = (235, 240, 245)
    muted = (155, 165, 180)
    blue = (255, 190, 80)
    green = (80, 220, 110)
    red = (60, 70, 255)
    orange = (0, 165, 255)

    # Panel background.
    cv2.rectangle(
        display,
        (panel_x, 0),
        (dashboard_width, dashboard_height),
        (22, 27, 37),
        -1
    )

    # Panel heading.
    cv2.putText(
        display,
        "INTELLIDRIVE",
        (panel_x + 22, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        blue,
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        display,
        "MOBILE PHONE MONITOR",
        (panel_x + 22, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        muted,
        1,
        cv2.LINE_AA
    )

    def line(y):
        cv2.line(
            display,
            (panel_x + 20, y),
            (dashboard_width - 20, y),
            (65, 75, 90),
            1
        )

    def text(label, y, color=white, scale=0.48, thickness=1):
        if y < dashboard_height - 12:
            cv2.putText(
                display,
                str(label),
                (panel_x + 22, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA
            )

    # Detection status.
    line(95)

    text("DETECTION STATUS", 130, blue, 0.52, 1)

    if status["confirmed"]:
        text("PHONE DETECTED", 175, red, 0.70, 2)
        text("Tracked detection confirmed", 205, white, 0.40)
    elif status["candidate_count"] > 0:
        text("PHONE CANDIDATE", 175, orange, 0.65, 2)
        text("Waiting for tracking confirmation", 205, muted, 0.38)
    else:
        text("NO PHONE DETECTED", 175, green, 0.60, 2)
        text("No phone candidate in this frame", 205, muted, 0.38)

    line(230)

    # Detection counts.
    text("DETECTION SUMMARY", 265, blue, 0.52, 1)

    text(
        f"Confirmed phones: {status['unique_phones']}",
        305,
        green,
        0.46
    )

    text(
        f"Current candidates: {status['candidate_count']}",
        335,
        orange if status["candidate_count"] else muted,
        0.46
    )

    line(360)

    # Individual detections.
    text("CURRENT DETECTIONS", 395, blue, 0.52, 1)

    if detections:

        y = 435

        for index, detection in enumerate(detections[:4]):

            track_id = detection["track_id"]
            confidence = detection["confidence"] * 100

            if detection["confirmed"]:
                label = f"Phone #{track_id}: {confidence:.1f}%"
                color = green
            else:
                label = f"Candidate {index + 1}: {confidence:.1f}%"
                color = orange

            text(label, y, color, 0.42)
            y += 28

    else:
        text("No current detections", 435, muted, 0.42)

    line(555)

    # System information.
    text("SYSTEM INFORMATION", 590, blue, 0.52, 1)

    text(f"Processing speed: {fps:.1f} FPS", 625, white, 0.42)

    text(
        f"Detection events: {status['total_events']}",
        655,
        white,
        0.42
    )

    text(
        f"YOLOv8 Nano | Input: {IMAGE_SIZE}",
        dashboard_height - 48,
        muted,
        0.36
    )

    text(
        "Q - Quit",
        dashboard_height - 20,
        muted,
        0.40
    )

    return display


# =========================================================
# MAIN PROGRAM
# =========================================================

def main():

    camera = Camera()
    tracker = PhoneTracker()

    fps = 0.0

    try:

        model = load_model()

        camera.start()

        print("\n===================================")
        print(" INTELLIDRIVE PHONE DETECTION")
        print("===================================")
        print("Model: YOLOv8 Nano")
        print("Tracker: ByteTrack")
        print("Confidence:", CONFIDENCE_THRESHOLD)
        print("Image size:", IMAGE_SIZE)
        print("Confirmation: 2 of last 3 observations")
        print("Press Q to quit.")
        print("===================================\n")

        cv2.namedWindow(
            WINDOW_NAME,
            cv2.WINDOW_NORMAL
        )

        while True:

            success, frame = camera.read()

            if not success or frame is None:
                print("[WARNING] Camera frame unavailable.")
                break

            start_time = time.perf_counter()

            # Detect and track phones.
            detections = detect_phone(model, frame)

            timestamp = time.perf_counter()

            # Update temporal confirmation.
            status = tracker.update(
                detections,
                timestamp
            )

            # Draw detections.
            frame = draw_detections(
                frame,
                detections
            )

            # Calculate inference + processing FPS.
            elapsed = timestamp - start_time

            if elapsed > 0:
                current_fps = 1.0 / elapsed

                if fps == 0:
                    fps = current_fps
                else:
                    fps = 0.8 * fps + 0.2 * current_fps

            # Build output dashboard.
            display = create_dashboard(
                frame,
                detections,
                status,
                fps
            )

            cv2.imshow(
                WINDOW_NAME,
                display
            )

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
