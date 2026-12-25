
"""
IntelliDrive - Driver Attention Score

Combines:
1. Drowsiness and eye-monitoring output
2. Head-pose monitoring output
3. Confirmed phone detection

Returns:
- Attention score: 0 to 100
- Risk level
- Reasons for score reduction
- Individual penalties

This is an initial prototype scoring model.
Weights must be validated using recorded test scenarios.
"""

from typing import Any, Dict, Optional


MAX_SCORE = 100

# Initial prototype penalty weights.
DROWSINESS_PENALTY = 40
HIGH_PERCLOS_PENALTY = 30
MEDIUM_PERCLOS_PENALTY = 20
EXTENDED_CLOSURE_PENALTY = 10

HEAD_DISSTRACTION_PENALTY = 20
COMBINED_HEAD_DISSTRACTION_PENALTY = 25
HEAD_TILT_PENALTY = 10

PHONE_USAGE_PENALTY = 25


def safe_float(value: Any) -> Optional[float]:
    """Safely convert a value into a float."""

    try:
        if value is None:
            return None

        return float(value)

    except (TypeError, ValueError):
        return None


def normalize_perclos(value: Any) -> Optional[float]:
    """Convert PerclosTracker percentages (0–100) to fractions (0–1)."""

    perclos = safe_float(value)

    if perclos is None:
        return None

    return max(0.0, min(1.0, perclos / 100.0))


def calculate_drowsiness_penalty(
    drowsiness_output: Optional[Dict[str, Any]]
) -> tuple:
    """
    Calculate one combined eye/drowsiness penalty.

    Prolonged eye closure takes priority over PERCLOS and
    instantaneous eye state to avoid double-counting.
    """

    if not isinstance(drowsiness_output, dict):
        return 0, []

    reasons = []

    prolonged = bool(
        drowsiness_output.get("prolonged_closure", False)
    )

    perclos = normalize_perclos(
        drowsiness_output.get("perclos")
    )

    closure_duration = safe_float(
        drowsiness_output.get("closure_duration")
    )

    eyes_closed = bool(
        drowsiness_output.get("eyes_closed", False)
    )

    if prolonged:

        return DROWSINESS_PENALTY, [
            "Prolonged eye closure detected"
        ]

    if perclos is not None:

        if perclos >= 0.40:

            return HIGH_PERCLOS_PENALTY, [
                "High PERCLOS detected"
            ]

        if perclos >= 0.25:

            return MEDIUM_PERCLOS_PENALTY, [
                "Elevated PERCLOS detected"
            ]

    # Ignore ordinary short blinks.
    if (
        eyes_closed
        and closure_duration is not None
        and closure_duration >= 1.5
    ):

        return EXTENDED_CLOSURE_PENALTY, [
            "Extended eye closure detected"
        ]

    return 0, reasons


def calculate_head_pose_penalty(
    head_pose_output: Optional[Dict[str, Any]]
) -> tuple:
    """Calculate a penalty for distraction from head movement."""

    if not isinstance(head_pose_output, dict):
        return 0, []

    # Do not use an uncalibrated or unavailable head-pose result.
    if not head_pose_output.get("face_detected", False):
        return 0, []

    if not head_pose_output.get("calibrated", False):
        return 0, []

    if head_pose_output.get("pose_available") is False:
        return 0, []

    horizontal = str(
        head_pose_output.get("horizontal", "FORWARD")
    ).upper()

    vertical = str(
        head_pose_output.get("vertical", "LEVEL")
    ).upper()

    tilt = str(
        head_pose_output.get("tilt", "STRAIGHT")
    ).upper()

    horizontal_distracted = horizontal in (
        "TURNED LEFT",
        "TURNED RIGHT"
    )

    vertical_distracted = vertical in (
        "LOOKING UP",
        "LOOKING DOWN"
    )

    tilt_distracted = tilt in (
        "TILTED LEFT",
        "TILTED RIGHT"
    )

    if horizontal_distracted and vertical_distracted:

        return COMBINED_HEAD_DISSTRACTION_PENALTY, [
            "Combined head-direction distraction detected"
        ]

    if horizontal_distracted or vertical_distracted:

        return HEAD_DISSTRACTION_PENALTY, [
            "Head turned away from the forward position"
        ]

    if tilt_distracted:

        return HEAD_TILT_PENALTY, [
            "Head tilt detected"
        ]

    return 0, []


def calculate_attention_score(
    drowsiness_output: Optional[Dict[str, Any]] = None,
    head_pose_output: Optional[Dict[str, Any]] = None,
    phone_detected: bool = False,
    phone_detection_available: bool = True
) -> Dict[str, Any]:
    """
    Calculate the driver's attention score.

    Args:
        drowsiness_output:
            Output dictionary from DrowsinessDetector.

        head_pose_output:
            Output dictionary from HeadPoseMonitor.

        phone_detected:
            True only when the phone detection tracker
            confirms phone usage.

    Returns:
        Dictionary containing score, risk level,
        penalties and detection reasons.
    """

    penalties = {}
    reasons = []

    # 1. Eye and drowsiness monitoring
    eye_penalty, eye_reasons = (
        calculate_drowsiness_penalty(drowsiness_output)
    )

    penalties["drowsiness"] = eye_penalty
    reasons.extend(eye_reasons)

    # 2. Head movement monitoring
    head_penalty, head_reasons = (
        calculate_head_pose_penalty(head_pose_output)
    )

    penalties["head_distraction"] = head_penalty
    reasons.extend(head_reasons)

    # 3. Confirmed phone detection
    phone_penalty = 0

    if not phone_detection_available:

        reasons.append("Phone detection unavailable; phone risk not scored")

    elif phone_detected:

        phone_penalty = PHONE_USAGE_PENALTY
        reasons.append("Confirmed phone detection")

    penalties["phone_usage"] = phone_penalty

    # 4. Calculate the final score
    total_penalty = sum(penalties.values())

    attention_score = max(
        0,
        min(MAX_SCORE, MAX_SCORE - total_penalty)
    )

    # 5. Classify risk
    if attention_score >= 90:
        risk_level = "LOW"

    elif attention_score >= 70:
        risk_level = "MODERATE"

    elif attention_score >= 40:
        risk_level = "HIGH"

    else:
        risk_level = "CRITICAL"

    if not reasons:
        reasons.append("No attention-risk indicators detected")

    return {
        "attention_score": attention_score,
        "risk_level": risk_level,
        "total_penalty": total_penalty,
        "penalties": penalties,
        "reasons": reasons
    }


if __name__ == "__main__":

    # Example test inputs.
    example_drowsiness = {
        "eyes_closed": False,
        "prolonged_closure": False,
        "closure_duration": 0.0,
        "perclos": 10.0
    }

    example_head_pose = {
        "face_detected": True,
        "pose_available": True,
        "calibrated": True,
        "horizontal": "TURNED LEFT",
        "vertical": "LOOKING DOWN",
        "tilt": "STRAIGHT"
    }

    result = calculate_attention_score(
        drowsiness_output=example_drowsiness,
        head_pose_output=example_head_pose,
        phone_detected=False
    )

    print("\n========== INTELLIDRIVE ATTENTION RESULT ==========")
    print("Attention Score:", result["attention_score"], "/ 100")
    print("Risk Level:", result["risk_level"])
    print("Penalties:", result["penalties"])
    print("Reasons:")

    for reason in result["reasons"]:
        print("-", reason)

    print("==================================================")
