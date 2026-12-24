"""Time-based dashboard warnings and asynchronous Windows notification sounds."""

try:
    import winsound
except ImportError:
    winsound = None


def play_warning(urgent):
    if winsound is not None:
        try:
            winsound.PlaySound(
                "SystemHand" if urgent else "SystemExclamation",
                winsound.SND_ALIAS | winsound.SND_ASYNC,
            )
        except RuntimeError as error:
            print("[WARNING] Alert sound unavailable:", error)


class DriverAlerts:
    """Prioritize current observations. All timestamps are monotonic seconds."""

    def __init__(self, notify=play_warning):
        self.notify = notify
        self.last_sound = {}
        self.reset()

    def reset(self):
        self.started = {}
        self.previous = None
        self.last_sound.clear()

    def update(self, now, eyes, head, phone, score, calibrating=False):
        if calibrating:
            self.reset()
            return None
        if self.previous is not None and now - self.previous > 0.75:
            self.started.clear()
        self.previous = now

        face = head.get("face_detected", False)
        state = (eyes or {}).get("eye_state")
        reliable = face and state in ("OPEN", "CLOSED", "ONE_EYE_CLOSED")
        pose = face and head.get("pose_available") and head.get("calibrated")
        risk = (score or {}).get("risk_level") if reliable and pose else None
        # Ordered by priority. Track lower-priority conditions even while hidden.
        rules = [
            ("CRITICAL - Eyes closed", reliable and state == "CLOSED", 1.0),
            ("CRITICAL - Multiple attention risks", risk == "CRITICAL", 1.0),
            ("Face not visible", not face, 2.0),
            ("Eye tracking unavailable", face and not reliable, 2.0),
            ("Look forward", pose and head.get("distracted"), 2.0),
            ("Phone detected", phone.get("available") and phone.get("confirmed"), 1.0),
            ("Low attention score", risk == "HIGH", 3.0),
        ]
        warning = None
        for label, active, delay in rules:
            if not active:
                self.started.pop(label, None)
                continue
            start = self.started.setdefault(label, now)
            if warning is None and now - start >= delay:
                warning = label

        if warning:
            urgent = warning.startswith("CRITICAL")
            cooldown = 2.0 if urgent else 6.0
            if now - self.last_sound.get(warning, -float("inf")) >= cooldown:
                self.notify(urgent)
                self.last_sound[warning] = now
        return warning
