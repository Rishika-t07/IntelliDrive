"""Time-based dashboard warnings and asynchronous Windows notification sounds."""

from pathlib import Path
from time import monotonic
import wave

try:
    import winsound
except ImportError:
    winsound = None


VOICE_DIR = Path(__file__).with_name("voices") / "david"
VOICE_PROMPTS = {
    "CRITICAL - Eyes closed": "eyes",
    "Face not visible": "face",
    "Look forward": "forward",
    "Phone detected": "phone",
}
PROMPT_NAMES = (*VOICE_PROMPTS.values(), "countdown", "simulated", "cancelled")


def preview_prompts():
    """Play each installed prompt once without starting monitoring or logging."""
    if winsound is None:
        raise SystemExit("Voice preview requires Windows.")
    for name in PROMPT_NAMES:
        path = VOICE_DIR / f"{name}.wav"
        if not path.is_file():
            raise SystemExit(f"Missing voice prompt: {path}")
        print(f"Playing {name}", flush=True)
        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_NODEFAULT)


class VoiceAlerts:
    def __init__(self):
        self.busy_until = 0

    def play(self, name):
        if not name or winsound is None:
            return False
        path = VOICE_DIR / (name + ".wav")
        try:
            with wave.open(str(path), "rb") as clip:
                duration = clip.getnframes() / clip.getframerate()
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            self.busy_until = monotonic() + duration
            return True
        except (OSError, RuntimeError, EOFError, wave.Error):
            return False

    def emergency(self, event):
        if not self.play(event) and event == "simulated":
            play_sos_confirmation()

    def warning(self, label, urgent):
        if monotonic() < self.busy_until:
            return False
        if not self.play(VOICE_PROMPTS.get(label)):
            play_warning(urgent)
        return True


def play_sos_confirmation():
    """Play the existing Windows notification once on simulated expiry."""
    if winsound is not None:
        try:
            winsound.PlaySound("SystemAsterisk", winsound.SND_ALIAS | winsound.SND_ASYNC)
        except RuntimeError as error:
            print("[WARNING] SOS confirmation sound unavailable:", error)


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

    def __init__(self, notify=None):
        self.voice = VoiceAlerts()
        self.notify = notify
        self.last_sound = {}
        self.reset()

    def reset(self):
        self.started = {}
        self.active = set()
        self.observable = set()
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
            ("CRITICAL - Eyes closed", reliable, state == "CLOSED", 1.0),
            ("CRITICAL - Multiple attention risks", risk is not None, risk == "CRITICAL", 1.0),
            ("Face not visible", True, not face, 2.0),
            ("Eye tracking unavailable", face, not reliable, 2.0),
            ("Look forward", pose, head.get("distracted"), 2.0),
            ("Phone detected", phone.get("available"), phone.get("confirmed"), 1.0),
            ("Low attention score", risk is not None, risk == "HIGH", 3.0),
        ]
        # Keep concurrent events for history, even when another warning wins.
        self.active.clear()
        self.observable = {label for label, available, _, _ in rules if available}
        warning = None
        for label, available, active, delay in rules:
            if not available or not active:
                self.started.pop(label, None)
                continue
            start = self.started.setdefault(label, now)
            if now - start >= delay:
                self.active.add(label)
                if warning is None:
                    warning = label

        if warning:
            urgent = warning.startswith("CRITICAL")
            cooldown = 2.0 if urgent else 6.0
            if now - self.last_sound.get(warning, -float("inf")) >= cooldown:
                if self.notify is None:
                    if not self.voice.warning(warning, urgent):
                        return warning
                else:
                    self.notify(urgent)
                self.last_sound[warning] = now
        return warning


if __name__ == "__main__":
    preview_prompts()
