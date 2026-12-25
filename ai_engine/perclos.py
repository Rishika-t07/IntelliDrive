
from collections import deque


class PerclosTracker:
    """Calculates eye-closure percentage over valid observation time."""

    def __init__(self, window_seconds=30.0, max_frame_gap=0.5):

        self.window_seconds = window_seconds
        self.max_frame_gap = max_frame_gap

        self.intervals = deque()

        self.previous_timestamp = None
        self.previous_state = None

    def update(self, eye_state, timestamp):

        if self.previous_timestamp is not None:

            duration = timestamp - self.previous_timestamp

            if (
                0 < duration <= self.max_frame_gap
                and self.previous_state is not None
            ):

                self.intervals.append((
                    self.previous_timestamp,
                    timestamp,
                    self.previous_state
                ))

        self.previous_timestamp = timestamp
        self.previous_state = eye_state

        cutoff = timestamp - self.window_seconds

        while (
            self.intervals
            and self.intervals[0][1] <= cutoff
        ):
            self.intervals.popleft()

        closed_duration = 0.0
        observed_duration = 0.0

        for start, end, closed in self.intervals:

            interval_start = max(start, cutoff)
            interval_end = min(end, timestamp)

            duration = max(
                0.0,
                interval_end - interval_start
            )

            observed_duration += duration

            if closed:
                closed_duration += duration

        percentage = None

        if observed_duration > 0:

            percentage = (
                closed_duration / observed_duration
            ) * 100.0

        return {
            "perclos": (
                round(percentage, 2)
                if percentage is not None
                else None
            ),
            "closed_seconds": round(
                closed_duration, 2
            ),
            "observed_seconds": round(
                observed_duration, 2
            )
        }
