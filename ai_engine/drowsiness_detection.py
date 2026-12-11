import time
from collections import deque
from statistics import median

from ai_engine.perclos import PerclosTracker


class DrowsinessDetector:
    """
    Independent left/right eye monitoring with:
    - Driver-specific EAR calibration
    - Reduced EAR smoothing for faster blink detection
    - Individual eye-state classification
    - Bilateral blink counting
    - Prolonged eye-closure detection
    - PERCLOS tracking
    """

    def __init__(
        self,
        close_threshold=0.19,
        open_threshold=0.23,
        smoothing_samples=3,
        min_blink_duration=0.05,
        max_blink_duration=0.50,
        prolonged_closure_seconds=1.0,
        uncertainty_grace_seconds=0.25,
        perclos_window=30.0
    ):

        self.close_threshold = close_threshold
        self.open_threshold = open_threshold

        self.min_blink_duration = min_blink_duration
        self.max_blink_duration = max_blink_duration

        self.prolonged_closure_seconds = (
            prolonged_closure_seconds
        )

        self.uncertainty_grace_seconds = (
            uncertainty_grace_seconds
        )

        # Independent smoothing histories
        self.left_history = deque(
            maxlen=smoothing_samples
        )

        self.right_history = deque(
            maxlen=smoothing_samples
        )

        # Independent eye states
        self.left_eye_state = None
        self.right_eye_state = None

        # Both-eyes closure tracking
        self.eyes_closed = False
        self.closure_start = None
        self.uncertain_since = None

        self.current_closure_duration = 0.0
        self.last_closure_duration = 0.0
        self.longest_closure_duration = 0.0

        # Blink statistics
        self.blink_count = 0
        self.blink_detected = False

        # Calibration information
        self.calibrated = False
        self.calibration_open_ear = None
        self.calibration_closed_ear = None

        self.tracking_status = "NOT CALIBRATED"

        self.perclos_tracker = PerclosTracker(
            window_seconds=perclos_window
        )

    # -----------------------------------------
    # DRIVER CALIBRATION
    # -----------------------------------------

    def calibrate(self, open_samples, closed_samples):

        if len(open_samples) < 10:
            raise ValueError(
                "Collect at least 10 valid open-eye samples."
            )

        if len(closed_samples) < 10:
            raise ValueError(
                "Collect at least 10 valid closed-eye samples."
            )

        open_ear = median(open_samples)
        closed_ear = median(closed_samples)

        difference = open_ear - closed_ear

        if difference < 0.08:
            raise ValueError(
                "Open and closed EAR values are too close. "
                "Check lighting and eye landmarks."
            )

        self.close_threshold = (
            closed_ear + difference * 0.40
        )

        self.open_threshold = (
            closed_ear + difference * 0.60
        )

        self.calibration_open_ear = open_ear
        self.calibration_closed_ear = closed_ear

        self.calibrated = True

        self.reset_eye_history()

        self.eyes_closed = False
        self.closure_start = None
        self.uncertain_since = None

        self.current_closure_duration = 0.0

        self.tracking_status = "CALIBRATED"

        return {
            "open_ear": round(open_ear, 3),
            "closed_ear": round(closed_ear, 3),
            "close_threshold": round(
                self.close_threshold, 3
            ),
            "open_threshold": round(
                self.open_threshold, 3
            )
        }

    # -----------------------------------------
    # RESET EYE HISTORY
    # -----------------------------------------

    def reset_eye_history(self):

        self.left_history.clear()
        self.right_history.clear()

        self.left_eye_state = None
        self.right_eye_state = None

    # -----------------------------------------
    # EAR SMOOTHING
    # -----------------------------------------

    def smooth_ear(self, left_ear, right_ear):

        self.left_history.append(left_ear)
        self.right_history.append(right_ear)

        smoothed_left = median(self.left_history)
        smoothed_right = median(self.right_history)

        return smoothed_left, smoothed_right

    # -----------------------------------------
    # INDIVIDUAL EYE CLASSIFICATION
    # -----------------------------------------

    def classify_eye(self, ear, previous_state):

        if ear <= self.close_threshold:
            return "CLOSED"

        if ear >= self.open_threshold:
            return "OPEN"

        # Hysteresis: retain the previous state
        # when EAR is between the two thresholds.
        if previous_state is not None:
            return previous_state

        return "UNCERTAIN"

    # -----------------------------------------
    # FINISH A COMPLETED BLINK / CLOSURE
    # -----------------------------------------

    def finalize_closure(self, timestamp):

        if not self.eyes_closed or self.closure_start is None:
            return

        duration = max(
            0.0,
            timestamp - self.closure_start
        )

        self.last_closure_duration = duration

        self.longest_closure_duration = max(
            self.longest_closure_duration,
            duration
        )

        # Count only completed, short bilateral closures
        # as normal blinks.
        if (
            self.min_blink_duration
            <= duration
            <= self.max_blink_duration
        ):

            self.blink_count += 1
            self.blink_detected = True

        self.eyes_closed = False
        self.closure_start = None
        self.uncertain_since = None

        self.current_closure_duration = 0.0

    # -----------------------------------------
    # MAIN DETECTION
    # -----------------------------------------

    def update(self, left_ear, right_ear, timestamp=None):

        if timestamp is None:
            timestamp = time.monotonic()

        self.blink_detected = False

        # Validate EAR values
        if (
            left_ear is None
            or right_ear is None
            or left_ear <= 0
            or right_ear <= 0
            or left_ear > 1.0
            or right_ear > 1.0
        ):

            return self.handle_uncertain_tracking(
                timestamp
            )

        # Smooth each eye independently
        left_ear, right_ear = self.smooth_ear(
            left_ear,
            right_ear
        )

        # Classify each eye independently
        self.left_eye_state = self.classify_eye(
            left_ear,
            self.left_eye_state
        )

        self.right_eye_state = self.classify_eye(
            right_ear,
            self.right_eye_state
        )

        # -------------------------------------
        # DETERMINE OVERALL EYE STATUS
        # -------------------------------------

        if (
            self.left_eye_state == "CLOSED"
            and self.right_eye_state == "CLOSED"
        ):

            eye_state = "CLOSED"

        elif (
            self.left_eye_state == "OPEN"
            and self.right_eye_state == "OPEN"
        ):

            eye_state = "OPEN"

        elif (
            self.left_eye_state == "CLOSED"
            and self.right_eye_state == "OPEN"
        ):

            eye_state = "ONE_EYE_CLOSED"

        elif (
            self.left_eye_state == "OPEN"
            and self.right_eye_state == "CLOSED"
        ):

            eye_state = "ONE_EYE_CLOSED"

        else:

            eye_state = "UNCERTAIN"

        # -------------------------------------
        # UNCERTAIN STATE
        # -------------------------------------

        if eye_state == "UNCERTAIN":

            if self.eyes_closed:

                if self.uncertain_since is None:
                    self.uncertain_since = timestamp

                gap = timestamp - self.uncertain_since

                if gap > self.uncertainty_grace_seconds:

                    self.eyes_closed = False
                    self.closure_start = None

                    self.current_closure_duration = 0.0
                    self.uncertain_since = None

                    self.tracking_status = (
                        "TRACKING LOST DURING CLOSURE"
                    )

            else:

                self.tracking_status = (
                    "POSSIBLE OCCLUSION / UNCERTAIN"
                )

            perclos_data = self.perclos_tracker.update(
                None,
                timestamp
            )

            return self.get_results(
                "UNCERTAIN",
                left_ear,
                right_ear,
                perclos_data=perclos_data
            )

        # -------------------------------------
        # BOTH EYES CLOSED
        # -------------------------------------

        if eye_state == "CLOSED":

            self.uncertain_since = None

            if not self.eyes_closed:

                self.eyes_closed = True
                self.closure_start = timestamp

            self.current_closure_duration = (
                timestamp - self.closure_start
            )

            self.tracking_status = "TRACKING OK"

        # -------------------------------------
        # BOTH EYES OPEN
        # -------------------------------------

        elif eye_state == "OPEN":

            if self.eyes_closed:

                self.finalize_closure(timestamp)

            self.eyes_closed = False
            self.closure_start = None

            self.current_closure_duration = 0.0
            self.uncertain_since = None

            self.tracking_status = "TRACKING OK"

        # -------------------------------------
        # ONLY ONE EYE CLOSED
        # -------------------------------------

        elif eye_state == "ONE_EYE_CLOSED":

            # Do not treat a one-eye closure as
            # a complete bilateral drowsiness closure.
            #
            # Also do not count it as a normal blink.

            if self.eyes_closed:

                # The bilateral closure has ended.
                # Finalize it only if both eyes were
                # previously confirmed closed.
                self.finalize_closure(timestamp)

            self.current_closure_duration = 0.0
            self.uncertain_since = None

            self.tracking_status = "ONE EYE CLOSED"

        # -------------------------------------
        # PERCLOS
        # -------------------------------------

        # Only both-eyes-closed state contributes
        # to the drowsiness closure measurement.
        perclos_state = eye_state == "CLOSED"

        perclos_data = self.perclos_tracker.update(
            perclos_state,
            timestamp
        )

        perclos_value = perclos_data["perclos"]

        if perclos_data["observed_seconds"] < 5.0:
            perclos_value = None

        return self.get_results(
            eye_state,
            left_ear,
            right_ear,
            perclos_value,
            perclos_data
        )

    # -----------------------------------------
    # UNCERTAIN TRACKING
    # -----------------------------------------

    def handle_uncertain_tracking(self, timestamp):

        self.left_eye_state = "UNCERTAIN"
        self.right_eye_state = "UNCERTAIN"

        if self.eyes_closed:

            if self.uncertain_since is None:
                self.uncertain_since = timestamp

            if (
                timestamp - self.uncertain_since
                > self.uncertainty_grace_seconds
            ):

                self.eyes_closed = False
                self.closure_start = None

                self.current_closure_duration = 0.0
                self.uncertain_since = None

        perclos_data = self.perclos_tracker.update(
            None,
            timestamp
        )

        self.tracking_status = "EYE TRACKING UNRELIABLE"

        return self.get_results(
            "UNCERTAIN",
            None,
            None,
            perclos_data=perclos_data
        )

    # -----------------------------------------
    # RESULTS
    # -----------------------------------------

    def get_results(
        self,
        eye_state,
        left_ear,
        right_ear,
        perclos=None,
        perclos_data=None
    ):

        if perclos_data is None:

            perclos_data = {
                "closed_seconds": 0.0,
                "observed_seconds": 0.0
            }

        prolonged_closure = (
            self.eyes_closed
            and self.current_closure_duration
            >= self.prolonged_closure_seconds
        )

        return {

            "eye_state": eye_state,

            "left_eye_state": self.left_eye_state,
            "right_eye_state": self.right_eye_state,

            "left_ear": (
                round(left_ear, 3)
                if left_ear is not None else None
            ),

            "right_ear": (
                round(right_ear, 3)
                if right_ear is not None else None
            ),

            "eyes_closed": eye_state == "CLOSED",

            "one_eye_closed": (
                eye_state == "ONE_EYE_CLOSED"
            ),

            "blink_detected": self.blink_detected,
            "blink_count": self.blink_count,

            "closure_duration": round(
                self.current_closure_duration, 2
            ),

            "last_closure_duration": round(
                self.last_closure_duration, 2
            ),

            "longest_closure_duration": round(
                self.longest_closure_duration, 2
            ),

            "prolonged_closure": prolonged_closure,

            "perclos": perclos,

            "perclos_closed_seconds": perclos_data[
                "closed_seconds"
            ],

            "perclos_observed_seconds": perclos_data[
                "observed_seconds"
            ],

            "tracking_status": self.tracking_status,

            "calibrated": self.calibrated,

            "close_threshold": round(
                self.close_threshold, 3
            ),

            "open_threshold": round(
                self.open_threshold, 3
            )
        }

    # -----------------------------------------
    # FACE TRACKING LOSS
    # -----------------------------------------

    def reset_after_tracking_loss(self, timestamp=None):

        if timestamp is None:
            timestamp = time.monotonic()

        self.perclos_tracker.update(
            None,
            timestamp
        )

        self.reset_eye_history()

        self.eyes_closed = False
        self.closure_start = None

        self.current_closure_duration = 0.0
        self.uncertain_since = None

        self.tracking_status = "FACE TRACKING LOST"