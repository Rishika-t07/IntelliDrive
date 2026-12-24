"""Local simulation only. No transport, contacts or emergency service access."""

from math import ceil


class EmergencySimulation:
    EVENT = "Emergency countdown (simulation)"
    TRIGGER_SECONDS = 5
    TOTAL_SECONDS = 10  # Includes the initial five seconds of critical readings.
    RECOVERY_SECONDS = 1
    MAX_GAP = 0.75

    def __init__(self):
        self.latched = None
        self.started = None
        self.deadline = None
        self.simulated_count = 0
        self.last_result = "No countdown yet"
        self.interrupt()

    @property
    def summary(self):
        if self.started is not None and self.previous is not None:
            elapsed = (self.recovering if self.recovering is not None else self.previous) - self.started
            if elapsed >= 1:
                return f"SOS progress: {elapsed:.1f}/{self.TOTAL_SECONDS}s | Simulation only"
        return f"{self.last_result} | No messages sent"

    def interrupt(self, result="Interrupted"):
        # Missing observations cannot prove recovery or rearm a completed episode.
        if self.deadline is not None:
            self.last_result = result
        elif (self.started is not None and self.previous is not None
              and self.previous - self.started >= 1):
            self.last_result = f"{result} at {self.previous - self.started:.1f}s"
        self.previous = None
        self.paused_at = None
        self.started = None
        self.deadline = None
        self.recovering = None

    def acknowledge(self):
        if self.deadline is None:
            return False
        self.latched = "acknowledged"
        self.interrupt("Cancelled with SPACE")
        return True

    def update(self, now, eyes, score):
        """Return a banner and an optional one-time countdown outcome."""
        state = (eyes or {}).get("eye_state")
        risk = (score or {}).get("risk_level")
        if self.previous is not None and not 0 <= now - self.previous <= self.MAX_GAP:
            self.interrupt("Interrupted - tracking gap")
            return None, None
        # Eye tracking is independent of the score, which requires head pose.
        if state not in ("OPEN", "CLOSED", "ONE_EYE_CLOSED"):
            if self.started is None:
                self.interrupt("Interrupted - tracking lost")
                return None, None
            # Keep previous at the last valid reading. Repeated uncertain
            # frames cannot extend MAX_GAP or advance the countdown.
            self.paused_at = self.previous
            return "Tracking uncertain - SOS timer paused", None

        if self.paused_at is not None:
            gap = now - self.paused_at
            self.started += gap
            if self.recovering is not None:
                self.recovering += gap
            if self.deadline is not None:
                self.deadline += gap
            self.paused_at = None
        self.previous = now
        critical = state == "CLOSED" or risk == "CRITICAL"

        if not critical:
            if self.deadline is None and not self.latched:
                # Do not accumulate normal blinks. Once a prolonged closure
                # has been seen, debounce recovery even before the countdown.
                if self.started is None or now - self.started < 1:
                    self.started = None
                    return None, None
            if self.recovering is None:
                self.recovering = now
            if now - self.recovering >= self.RECOVERY_SECONDS:
                outcome = "recovered" if self.deadline is not None else None
                self.latched = None
                if self.started is not None:
                    self.previous = self.recovering
                self.interrupt("Cancelled after recovery")
                return None, outcome
            return "Checking recovery - simulation paused", None

        if self.latched:
            self.recovering = None
            if self.latched == "simulated":
                return "SOS SIMULATED - no message sent", None
            return "SOS acknowledged - risk still active", None

        if self.recovering is not None:
            # Resume the remaining time without counting a possible recovery.
            paused = now - self.recovering
            self.started += paused
            if self.deadline is not None:
                self.deadline += paused
            self.recovering = None
        if self.started is None:
            self.started = now
        if self.deadline is None:
            if now - self.started < self.TRIGGER_SECONDS:
                return None, None
            self.deadline = self.started + self.TOTAL_SECONDS
        remaining = ceil(self.deadline - now)
        if remaining <= 0:
            self.latched = "simulated"
            self.simulated_count += 1
            self.interrupt("SOS simulation completed")
            return "SOS SIMULATED - no message sent", "simulated"
        return f"Simulated SOS in {remaining}s - SPACE to cancel", None
