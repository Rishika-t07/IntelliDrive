
import time
from collections import deque
from statistics import median

from ai_engine.perclos import PerclosTracker


class DrowsinessDetector:
    """
    Independent left/right eye monitoring with:
    - Driver-specific EAR calibration
    - Separate thresholds for each eye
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

        self.left_close_threshold = close_threshold
        self.left_open_threshold = open_threshold
        self.right_close_threshold = close_threshold
        self.right_open_threshold = open_threshold

        self.min_blink_duration = min_blink_duration
        self.max_blink_duration = max_blink_duration

        self.prolonged_closure_seconds = (
            prolonged_closure_seconds
        )

        self.uncertainty_grace_seconds = (
            uncertainty_grace_seconds
        )

        self.left_history = deque(
            maxlen=smoothing_samples
        )

        self.right_history = deque(
            maxlen=smoothing_samples
        )

        self.left_eye_state = None
        self.right_eye_state = None

        self.eyes_closed = False
        self.closure_start = None
        self.uncertain_since = None

        self.current_closure_duration = 0.0
        self.last_closure_duration = 0.0
        self.longest_closure_duration = 0.0

        self.blink_count = 0
        self.blink_detected = False

        self.calibrated = False
        self.calibration_open_ear = None
        self.calibration_closed_ear = None

        self.tracking_status = "NOT CALIBRATED"

        self.perclos_tracker = PerclosTracker(
            window_seconds=perclos_window
        )

    # -----------------------------------------
    # CALIBRATION THRESHOLDS
    # -----------------------------------------

    @staticmethod
    def _calibration_thresholds(
        open_samples,
        closed_samples,
        eye_name
    ):
        """Calculate robust, driver-specific EAR thresholds."""

        def valid_values(samples, label):

            values = [float(value) for value in samples]

            if not values or any(
                not (0.0 < value <= 1.0)
                for value in values
            ):

                raise ValueError(
                    f"{eye_name}: invalid {label} EAR samples. "
                    "Check eye landmarks and camera framing."
                )

            return values

        open_values = valid_values(
            open_samples,
            "open-eye"
        )

        closed_values = valid_values(
            closed_samples,
            "closed-eye"
        )

        open_ear = median(open_values)
        closed_ear = median(closed_values)

        difference = open_ear - closed_ear

        open_mad = median(
            [
                abs(value - open_ear)
                for value in open_values
            ]
        )

        closed_mad = median(
            [
                abs(value - closed_ear)
                for value in closed_values
            ]
        )

        required_gap = max(
            0.04,
            2.0 * max(open_mad, closed_mad)
        )

        if difference <= 0:

            raise ValueError(
                f"{eye_name}: open-eye EAR ({open_ear:.3f}) "
                f"is not higher than closed-eye EAR "
                f"({closed_ear:.3f}). "
                "Repeat calibration with eyes naturally open, "
                "then gently closed."
            )

        if difference < required_gap:

            raise ValueError(
                f"{eye_name}: open EAR {open_ear:.3f}, "
                f"closed EAR {closed_ear:.3f}, "
                f"separation {difference:.3f}; "
                f"minimum reliable separation {required_gap:.3f}. "
                "Keep your face still, improve lighting, "
                "and close your eyelids fully without squeezing."
            )

        close_threshold = (
            closed_ear + difference * 0.40
        )

        open_threshold = (
            closed_ear + difference * 0.60
        )

        return {
            "open_ear": open_ear,
            "closed_ear": closed_ear,
            "separation": difference,
            "open_mad": open_mad,
            "closed_mad": closed_mad,
            "close_threshold": close_threshold,
            "open_threshold": open_threshold,
            "required_gap": required_gap,
        }

    # -----------------------------------------
    # DRIVER CALIBRATION
    # -----------------------------------------

    def calibrate(
        self,
        open_samples,
        closed_samples,
        left_open_samples=None,
        right_open_samples=None,
        left_closed_samples=None,
        right_closed_samples=None
    ):
        """Calibrate the left and right eyes independently."""

        if len(open_samples) < 10:

            raise ValueError(
                "Collect at least 10 valid open-eye samples."
            )

        if len(closed_samples) < 10:

            raise ValueError(
                "Collect at least 10 valid closed-eye samples."
            )

        per_eye_samples = (
            left_open_samples,
            right_open_samples,
            left_closed_samples,
            right_closed_samples
        )

        has_per_eye_samples = any(
            samples is not None
            for samples in per_eye_samples
        )

        if has_per_eye_samples:

            if any(
                samples is None
                for samples in per_eye_samples
            ):

                raise ValueError(
                    "Provide open and closed calibration samples "
                    "for both eyes."
                )

            if any(
                len(samples) < 10
                for samples in per_eye_samples
            ):

                raise ValueError(
                    "Collect at least 10 calibration samples "
                    "for each eye."
                )

            left_stats = self._calibration_thresholds(
                left_open_samples,
                left_closed_samples,
                "Left eye"
            )

            right_stats = self._calibration_thresholds(
                right_open_samples,
                right_closed_samples,
                "Right eye"
            )

            left_close_threshold = (
                left_stats["close_threshold"]
            )

            left_open_threshold = (
                left_stats["open_threshold"]
            )

            right_close_threshold = (
                right_stats["close_threshold"]
            )

            right_open_threshold = (
                right_stats["open_threshold"]
            )

            close_threshold = median(
                [
                    left_close_threshold,
                    right_close_threshold
                ]
            )

            open_threshold = median(
                [
                    left_open_threshold,
                    right_open_threshold
                ]
            )

            open_ear = median(open_samples)
            closed_ear = median(closed_samples)

        else:

            aggregate_stats = self._calibration_thresholds(
                open_samples,
                closed_samples,
                "Average eye"
            )

            open_ear = aggregate_stats["open_ear"]
            closed_ear = aggregate_stats["closed_ear"]

            close_threshold = (
                aggregate_stats["close_threshold"]
            )

            open_threshold = (
                aggregate_stats["open_threshold"]
            )

            left_close_threshold = close_threshold
            left_open_threshold = open_threshold

            right_close_threshold = close_threshold
            right_open_threshold = open_threshold

            left_stats = aggregate_stats
            right_stats = aggregate_stats

        # Commit only after all validations succeed.

        self.close_threshold = close_threshold
        self.open_threshold = open_threshold

        self.left_close_threshold = left_close_threshold
        self.left_open_threshold = left_open_threshold

        self.right_close_threshold = right_close_threshold
        self.right_open_threshold = right_open_threshold

        self.calibration_open_ear = open_ear
        self.calibration_closed_ear = closed_ear

        self.calibrated = True

        self.reset_eye_history()

        self.eyes_closed = False
        self.closure_start = None
        self.uncertain_since = None

        self.current_closure_duration = 0.0
        self.last_closure_duration = 0.0
        self.longest_closure_duration = 0.0

        self.blink_count = 0
        self.blink_detected = False

        self.tracking_status = "CALIBRATED"

        return {
            "open_ear": round(open_ear, 3),
            "closed_ear": round(closed_ear, 3),

            "left_open_ear": round(
                left_stats["open_ear"], 3
            ),

            "left_closed_ear": round(
                left_stats["closed_ear"], 3
            ),

            "left_separation": round(
                left_stats["separation"], 3
            ),

            "right_open_ear": round(
                right_stats["open_ear"], 3
            ),

            "right_closed_ear": round(
                right_stats["closed_ear"], 3
            ),

            "right_separation": round(
                right_stats["separation"], 3
            ),

            "close_threshold": round(
                self.close_threshold, 3
            ),

            "open_threshold": round(
                self.open_threshold, 3
            ),

            "left_close_threshold": round(
                self.left_close_threshold, 3
            ),

            "left_open_threshold": round(
                self.left_open_threshold, 3
            ),

            "right_close_threshold": round(
                self.right_close_threshold, 3
            ),

            "right_open_threshold": round(
                self.right_open_threshold, 3
            ),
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

    def classify_eye(
        self,
        ear,
        previous_state,
        close_threshold=None,
        open_threshold=None
    ):

        if close_threshold is None:
            close_threshold = self.close_threshold

        if open_threshold is None:
            open_threshold = self.open_threshold

        if ear <= close_threshold:
            return "CLOSED"

        if ear >= open_threshold:
            return "OPEN"

        if previous_state is not None:
            return previous_state

        return "UNCERTAIN"

    # -----------------------------------------
    # FINISH A COMPLETED BLINK / CLOSURE
    # -----------------------------------------

    def finalize_closure(self, timestamp):

        if (
            not self.eyes_closed
            or self.closure_start is None
        ):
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

        left_ear, right_ear = self.smooth_ear(
            left_ear,
            right_ear
        )

        self.left_eye_state = self.classify_eye(
            left_ear,
            self.left_eye_state,
            self.left_close_threshold,
            self.left_open_threshold
        )

        self.right_eye_state = self.classify_eye(
            right_ear,
            self.right_eye_state,
            self.right_close_threshold,
            self.right_open_threshold
        )

        # Determine overall eye status.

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

        # UNCERTAIN STATE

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

        # BOTH EYES CLOSED

        if eye_state == "CLOSED":

            self.uncertain_since = None

            if not self.eyes_closed:

                self.eyes_closed = True
                self.closure_start = timestamp

            self.current_closure_duration = (
                timestamp - self.closure_start
            )

            self.tracking_status = "TRACKING OK"

        # BOTH EYES OPEN

        elif eye_state == "OPEN":

            if self.eyes_closed:

                self.finalize_closure(timestamp)

            self.eyes_closed = False
            self.closure_start = None

            self.current_closure_duration = 0.0
            self.uncertain_since = None

            self.tracking_status = "TRACKING OK"

        # ONLY ONE EYE CLOSED

        elif eye_state == "ONE_EYE_CLOSED":

            if self.eyes_closed:
                self.finalize_closure(timestamp)

            self.current_closure_duration = 0.0
            self.uncertain_since = None

            self.tracking_status = "ONE EYE CLOSED"

        # PERCLOS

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

            "left_close_threshold": round(
                self.left_close_threshold, 3
            ),

            "left_open_threshold": round(
                self.left_open_threshold, 3
            ),

            "right_close_threshold": round(
                self.right_close_threshold, 3
            ),

            "right_open_threshold": round(
                self.right_open_threshold, 3
            ),

            "min_blink_duration": self.min_blink_duration,
            "max_blink_duration": self.max_blink_duration,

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
