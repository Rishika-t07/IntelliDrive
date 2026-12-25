
import numpy as np


def calculate_ear(eye_points):
    """
    Calculate Eye Aspect Ratio using six eye landmarks.

    Returns None if the landmark geometry is invalid.
    """

    if eye_points is None or len(eye_points) != 6:
        return None

    try:
        points = np.asarray(
            eye_points,
            dtype=np.float64
        )

        if points.shape != (6, 2):
            return None

        if not np.all(np.isfinite(points)):
            return None

        p1, p2, p3, p4, p5, p6 = points

        vertical_1 = np.linalg.norm(p2 - p6)
        vertical_2 = np.linalg.norm(p3 - p5)

        horizontal = np.linalg.norm(p1 - p4)

        if horizontal < 1.0:
            return None

        ear = (
            vertical_1 + vertical_2
        ) / (2.0 * horizontal)

        if not np.isfinite(ear) or ear <= 0 or ear > 1.0:
            return None

        return float(ear)

    except (TypeError, ValueError):
        return None


def calculate_average_ear(left_ear, right_ear):
    """Calculate average EAR when both values are valid."""

    if left_ear is None or right_ear is None:
        return None

    return (left_ear + right_ear) / 2.0
