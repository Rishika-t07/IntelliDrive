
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

WINDOW_NAME = "IntelliDrive - Phone Detection"

PHONE_CLASS_ID = 67

# YOLO settings
CONFIDENCE_THRESHOLD = 0.20
IMAGE_SIZE = 512
IOU_THRESHOLD = 0.50
MAX_DETECTIONS = 10

# Duplicate suppression
DUPLICATE_IOU_THRESHOLD = 0.30
DUPLICATE_CONTAINMENT_THRESHOLD = 0.75

# Tracking
MIN_TRACK_CONFIDENCE = 0.70
MIN_UPRIGHT_CONFIDENCE = 0.20
MIN_CLOSE_PHONE_CONFIDENCE = 0.12
TRACK_HISTORY = 3
PORTRAIT_WINDOW = 5
PORTRAIT_MIN_CONFIDENCE = 0.45
MIN_TRACK_HITS = 2
TRACK_TIMEOUT = 0.8
CONFIRMED_TIMEOUT = 0.5

MATCH_IOU_THRESHOLD = 0.10
MAX_CENTER_DISTANCE_RATIO = 0.10

# Dashboard
PANEL_WIDTH = 360
PANEL_HEIGHT = 660
MAX_DASHBOARD_DETECTIONS = 6


# =========================================================
# LOAD MODEL
# =========================================================

def load_model():

    print("\n[INFO] Loading YOLOv8 Nano...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Expected location: models/yolov8n.pt"
        )

    model = YOLO(str(MODEL_PATH))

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

    unique_detections = []

    for candidate in detections:

        is_duplicate = False

        for accepted in unique_detections:

            iou = calculate_iou(
                candidate["box"],
                accepted["box"]
            )

            containment = calculate_containment(
                candidate["box"],
                accepted["box"]
            )

            if (
                iou >= DUPLICATE_IOU_THRESHOLD
                or
                containment >= DUPLICATE_CONTAINMENT_THRESHOLD
            ):
                is_duplicate = True
                break

        if not is_duplicate:
            unique_detections.append(candidate)

    return unique_detections


# =========================================================
# PHONE DETECTION
# =========================================================

def close_phone_shape(box, frame_shape):
    """A nearby portrait phone can appear wider when held at an angle."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    return (1.65 * width <= height <= 3.2 * width
            and width * height >= 0.085 * frame_shape[0] * frame_shape[1])


def is_watch_like(box, confidence, frame):
    """Screen compact, low-confidence boxes before they can start phone tracks."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    frame_height, frame_width = frame.shape[:2]
    area = width * height
    fraction = area / (frame_width * frame_height)
    if confidence < 0.80 and fraction <= 0.05 and max(width, height) <= 1.55 * min(width, height):
        return True
    if confidence >= 0.75 or fraction > 0.08:
        return False

    # A close watch may include both straps in the predicted phone box.
    # Require a bright, square dial plus opposing dark strap patches.
    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(crop, (175, 175, 175), (255, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        size = cv2.contourArea(contour)
        if not 0.055 * area <= size <= 0.32 * area:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < 8 or max(w, h) > 1.35 * min(w, h) or size < 0.72 * w * h:
            continue
        if not (0.25 * width < cx < 0.75 * width and 0.25 * height < cy < 0.75 * height):
            continue
        side = int((w + h) / 2)
        rotation = cv2.getRotationMatrix2D((cx, cy), angle, 1)
        rotation[:, 2] += (side - cx, side - cy)
        aligned = cv2.warpAffine(gray, rotation, (2 * side, 2 * side), borderValue=255)
        for view in (aligned, aligned.T):
            strip = view[3 * side // 4:5 * side // 4]
            if (strip[:, :side // 3] < 100).mean() > 0.55 and (
                strip[:, -side // 3:] < 100
            ).mean() > 0.55:
                return True
    return False


def detect_phone(model, frame):

    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE_THRESHOLD,
        iou=IOU_THRESHOLD,
        classes=[PHONE_CLASS_ID],
        max_det=MAX_DETECTIONS,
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

            if is_watch_like((x1, y1, x2, y2), confidence, frame):
                continue

            detections.append({
                "box": (x1, y1, x2, y2),
                "confidence": confidence,
                "track_id": None,
                "confirmed": False
            })

    # Remove duplicate boxes before tracking.
    return remove_duplicate_detections(detections)


# =========================================================
# CUSTOM PHONE TRACKER
# =========================================================

class PhoneTracker:

    def __init__(self):

        self.tracks = {}

        # Display IDs start from Phone #1 each run.
        self.next_display_id = 1

        self.total_events = 0
        self.previous_confirmed_ids = set()

    def update(self, detections, timestamp, frame_shape):

        # A phone seen edge-on beside the face often has low YOLO confidence.
        # Only admit weaker matches when the box is tall and substantial.
        def eligible(item):
            x1, y1, x2, y2 = item["box"]
            if close_phone_shape(item["box"], frame_shape):
                return item["confidence"] >= MIN_CLOSE_PHONE_CONFIDENCE
            upright = y2 - y1 >= max(1.9 * (x2 - x1), 0.15 * frame_shape[0])
            return item["confidence"] >= (
                MIN_UPRIGHT_CONFIDENCE if upright else MIN_TRACK_CONFIDENCE
            )

        detections[:] = [
            item for item in detections
            if eligible(item)
        ]

        frame_height, frame_width = frame_shape[:2]

        frame_diagonal = hypot(
            frame_width,
            frame_height
        )

        # Mark existing tracks as missing this frame.
        for track in self.tracks.values():
            track["history"].append(False)
            track["portrait_hits"].append(None)

        matched_track_ids = set()

        # Match detections to existing tracks.
        for detection in detections:

            detection_center = box_center(detection["box"])

            best_track = None
            best_score = -1

            for track_id, track in self.tracks.items():

                if track_id in matched_track_ids:
                    continue

                if timestamp - track["last_seen"] > TRACK_TIMEOUT:
                    continue

                iou = calculate_iou(
                    detection["box"],
                    track["box"]
                )

                track_center = box_center(track["box"])

                distance = hypot(
                    detection_center[0] - track_center[0],
                    detection_center[1] - track_center[1]
                )

                distance_ratio = (
                    distance / max(1, frame_diagonal)
                )

                if (
                    iou >= MATCH_IOU_THRESHOLD
                    or
                    distance_ratio <= MAX_CENTER_DISTANCE_RATIO
                ):

                    score = iou - distance_ratio * 0.2

                    if score > best_score:
                        best_score = score
                        best_track = track

            if best_track is not None:

                track_id = best_track["id"]

                best_track["box"] = detection["box"]
                best_track["confidence"] = detection["confidence"]
                best_track["last_seen"] = timestamp
                best_track["history"][-1] = True

            else:

                track_id = self.next_display_id
                self.next_display_id += 1

                self.tracks[track_id] = {
                    "id": track_id,
                    "box": detection["box"],
                    "confidence": detection["confidence"],
                    "last_seen": timestamp,
                    "portrait_hits": deque([None], maxlen=PORTRAIT_WINDOW),
                    "history": deque(
                        [True],
                        maxlen=TRACK_HISTORY
                    )
                }

            detection["track_id"] = track_id

            # A handset beside either ear may be obscured by fingers for a sample.
            x1, y1, x2, y2 = detection["box"]
            if (detection["confidence"] >= PORTRAIT_MIN_CONFIDENCE
                    and y2 - y1 >= max(1.9 * (x2 - x1), 0.25 * frame_height)):
                self.tracks[track_id]["portrait_hits"][-1] = timestamp

            matched_track_ids.add(track_id)

        # Remove expired tracks.
        expired_ids = [
            track_id
            for track_id, track in self.tracks.items()
            if timestamp - track["last_seen"] > TRACK_TIMEOUT
        ]

        for track_id in expired_ids:
            del self.tracks[track_id]

        # Confirm tracks seen consistently.
        confirmed_ids = set()

        for track_id, track in self.tracks.items():

            hits = sum(track["history"])

            recently_seen = (
                timestamp - track["last_seen"]
                <= CONFIRMED_TIMEOUT
            )

            required = TRACK_HISTORY if track["confidence"] < MIN_TRACK_CONFIDENCE else MIN_TRACK_HITS
            portrait = track["portrait_hits"]
            intermittent_match = portrait[-1] is not None and sum(
                hit is not None and timestamp - hit <= CONFIRMED_TIMEOUT
                for hit in portrait
            ) >= TRACK_HISTORY
            if (hits >= required or intermittent_match) and recently_seen and track_id in matched_track_ids:
                confirmed_ids.add(track_id)

        # Mark current detections.
        for detection in detections:

            detection["confirmed"] = (
                detection["track_id"] in confirmed_ids
            )

        # Count newly confirmed detection events.
        new_ids = confirmed_ids - self.previous_confirmed_ids

        self.total_events += len(new_ids)

        self.previous_confirmed_ids = confirmed_ids.copy()

        return {
            "confirmed": len(confirmed_ids) > 0,
            "confirmed_ids": confirmed_ids,
            "unique_phones": len(confirmed_ids),
            "candidate_count": len(detections),
            "total_events": self.total_events
        }


# =========================================================
# DRAW PHONE DETECTIONS
# =========================================================

def draw_detections(frame, detections):

    for detection in detections:

        x1, y1, x2, y2 = detection["box"]

        confidence = detection["confidence"]
        track_id = detection["track_id"]

        if detection["confirmed"]:

            color = (0, 210, 0)

            label = (
                f"PHONE #{track_id} "
                f"{confidence * 100:.1f}%"
            )

        else:

            color = (0, 165, 255)

            label = (
                f"CANDIDATE "
                f"{confidence * 100:.1f}%"
            )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        (text_width, text_height), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            2
        )

        label_y = max(text_height + 10, y1 - 8)

        label_x = max(
            0,
            min(x1, frame.shape[1] - text_width - 10)
        )

        cv2.rectangle(
            frame,
            (label_x, label_y - text_height - 8),
            (label_x + text_width + 8, label_y + 4),
            color,
            -1
        )

        cv2.putText(
            frame,
            label,
            (label_x + 4, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    return frame


# =========================================================
# CLEAN DASHBOARD PANEL
# =========================================================

def create_dashboard(frame, detections, status, fps):

    frame_height, frame_width = frame.shape[:2]

    # Limit displayed details to keep the panel readable.
    visible_detections = detections[:MAX_DASHBOARD_DETECTIONS]

    # Calculate the system and footer positions first.
    details_start_y = 400

    system_y = max(
        475,
        details_start_y + len(visible_detections) * 27 + 12
    )

    # Reserve enough room for system information and footer.
    required_panel_height = system_y + 165

    panel_height = max(
        PANEL_HEIGHT,
        required_panel_height
    )

    dashboard_height = max(
        frame_height,
        panel_height
    )

    dashboard_width = frame_width + PANEL_WIDTH

    display = cv2.copyMakeBorder(
        frame,
        0,
        dashboard_height - frame_height,
        0,
        PANEL_WIDTH,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 32)
    )

    panel_x = frame_width

    white = (235, 240, 245)
    muted = (155, 165, 180)
    blue = (255, 190, 80)
    green = (80, 220, 110)
    red = (60, 70, 255)
    orange = (0, 165, 255)

    def text(label, y, color=white, scale=0.48, thickness=1):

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

    def separator(y):

        cv2.line(
            display,
            (panel_x + 20, y),
            (dashboard_width - 20, y),
            (75, 80, 90),
            1
        )

    # HEADER
    text("INTELLIDRIVE", 42, blue, 0.82, 2)
    text("MOBILE PHONE DETECTION", 70, muted, 0.42)

    separator(90)

    # DETECTION STATUS
    text("DETECTION STATUS", 122, blue, 0.48, 1)

    if status["confirmed"]:

        text("PHONE DETECTED", 165, red, 0.65, 2)
        text("Consistent detection confirmed", 190, white, 0.39)

    elif status["candidate_count"] > 0:

        text("PHONE CANDIDATE", 165, orange, 0.62, 2)
        text("Waiting for confirmation", 190, muted, 0.39)

    else:

        text("NO PHONE DETECTED", 165, green, 0.58, 2)
        text("No candidate in current frame", 190, muted, 0.39)

    separator(215)

    # DETECTION SUMMARY
    text("DETECTION SUMMARY", 247, blue, 0.48, 1)

    text(
        f"Confirmed phones: {status['unique_phones']}",
        280,
        green,
        0.43
    )

    text(
        f"Current candidates: {status['candidate_count']}",
        310,
        orange if status["candidate_count"] else muted,
        0.43
    )

    separator(335)

    # CURRENT DETECTIONS
    text("CURRENT DETECTIONS", 367, blue, 0.48, 1)

    y = details_start_y

    if visible_detections:

        for detection in visible_detections:

            track_id = detection["track_id"]
            confidence = detection["confidence"] * 100

            if detection["confirmed"]:
                label = f"Phone #{track_id}: {confidence:.1f}%"
                color = green
            else:
                label = f"Candidate #{track_id}: {confidence:.1f}%"
                color = orange

            text(label, y, color, 0.41)

            y += 27

        if len(detections) > MAX_DASHBOARD_DETECTIONS:
            text(
                f"+ {len(detections) - MAX_DASHBOARD_DETECTIONS} more",
                y,
                muted,
                0.38
            )

    else:

        text("No current detections", y, muted, 0.41)

    # SYSTEM INFORMATION
    separator(system_y)

    text("SYSTEM INFORMATION", system_y + 32, blue, 0.48, 1)

    text(
        f"Processing speed: {fps:.1f} FPS",
        system_y + 63,
        white,
        0.40
    )

    text(
        f"Detection events: {status['total_events']}",
        system_y + 89,
        white,
        0.40
    )

    # DEDICATED FOOTER
    separator(system_y + 112)

    text(
        "Q - QUIT",
        system_y + 140,
        muted,
        0.43,
        1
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

        print("\n====================================")
        print(" INTELLIDRIVE PHONE DETECTION")
        print("====================================")
        print("Model: YOLOv8 Nano")
        print("Tracking: Custom IoU + center matching")
        print("Duplicate suppression: Enabled")
        print("Display IDs: Start from Phone #1")
        print("Confirmation: 2 of last 3 observations")
        print("Dashboard: Dynamic height, minimum 660px")
        print("Press Q to quit.")
        print("====================================\n")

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

            # Detect phones and suppress duplicate boxes.
            detections = detect_phone(
                model,
                frame
            )

            timestamp = time.perf_counter()

            # Track unique detections.
            status = tracker.update(
                detections,
                timestamp,
                frame.shape
            )

            # Draw detection boxes.
            frame = draw_detections(
                frame,
                detections
            )

            # Calculate processing FPS.
            elapsed = time.perf_counter() - start_time

            if elapsed > 0:

                current_fps = 1.0 / elapsed

                if fps == 0:
                    fps = current_fps
                else:
                    fps = 0.8 * fps + 0.2 * current_fps

            # Display dashboard.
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
