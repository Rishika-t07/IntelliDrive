
import cv2
import math

# MediaPipe Face Landmarker eye indices.
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]


def extract_eye_points(face_landmarks, image_width, image_height):
    """Extract and validate six landmarks for each eye."""

    if not face_landmarks or len(face_landmarks) <= max(
        LEFT_EYE_INDICES + RIGHT_EYE_INDICES
    ):
        return None

    eyes = {}

    eye_groups = {
        "left": LEFT_EYE_INDICES,
        "right": RIGHT_EYE_INDICES
    }

    for name, indices in eye_groups.items():

        points = []

        for index in indices:

            landmark = face_landmarks[index]

            x_normalized = landmark.x
            y_normalized = landmark.y

            if not (
                math.isfinite(x_normalized)
                and math.isfinite(y_normalized)
                and 0.0 <= x_normalized <= 1.0
                and 0.0 <= y_normalized <= 1.0
            ):
                return None

            x = int(x_normalized * image_width)
            y = int(y_normalized * image_height)

            x = max(0, min(x, image_width - 1))
            y = max(0, min(y, image_height - 1))

            points.append((x, y))

        eyes[name] = points

    return eyes


def draw_eye_landmarks(frame, eyes):
    """Draw eye contours and landmarks."""

    if eyes is None:
        return frame

    for points in eyes.values():

        for i in range(6):

            start = points[i]
            end = points[(i + 1) % 6]

            cv2.line(
                frame,
                start,
                end,
                (0, 255, 255),
                1
            )

        for point in points:

            cv2.circle(
                frame,
                point,
                2,
                (0, 0, 255),
                -1
            )

    return frame
