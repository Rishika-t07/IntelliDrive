"""Virtual outputs only. No physical device, audio or network access."""
from dataclasses import asdict, dataclass
import json

import cv2
import numpy as np


@dataclass(frozen=True)
class Outputs:
    mode: str
    green: bool = False
    yellow: bool = False
    red: bool = False
    buzzer: bool = False

    def serial_frame(self):
        """Newline-delimited JSON for a future serial adapter."""
        return (json.dumps(asdict(self)) + "\n").encode("ascii")


def simulate(now, emergency, warning, score, phone, calibrating=False):
    if calibrating:
        return Outputs("CALIBRATING")
    if emergency.latched == "simulated":
        flash = int(now * 2) % 2 == 0
        return Outputs("SOS SIMULATED", yellow=flash, red=flash, buzzer=True)
    if emergency.deadline is not None:
        return Outputs("COUNTDOWN", red=True, buzzer=True)
    if warning and warning.startswith("CRITICAL"):
        mode = "DROWSINESS" if warning == "CRITICAL - Eyes closed" else "CRITICAL"
        return Outputs(mode, red=True, buzzer=True)
    if warning in ("Face not visible", "Eye tracking unavailable"):
        return Outputs("TRACKING LOST", yellow=True)
    if warning or phone.get("confirmed"):
        return Outputs("WARNING", yellow=True)
    risk = (score or {}).get("risk_level")
    if risk in ("MODERATE", "HIGH", "CRITICAL"):
        return Outputs("CAUTION", yellow=True)
    if risk != "LOW" or not phone.get("available"):
        return Outputs("WAITING")
    return Outputs("NORMAL", green=True)


def draw_indicators(strip, outputs):
    """Render in the dashboard padding, scaling for narrow camera formats."""
    height, width = strip.shape[:2]
    canvas = strip if width >= 700 else np.empty((height, 700, 3), np.uint8)
    canvas[:] = (49, 35, 23)
    muted = (211, 187, 161)
    white = (251, 246, 236)
    red = (118, 112, 255)

    def label(value, x, y, color, scale=0.42):
        cv2.putText(canvas, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 1, cv2.LINE_AA)

    label("VIRTUAL ESP32", 20, 30, (249, 207, 93))
    label(outputs.mode, 20, 58, white, 0.55)
    lamps = [
        ("GREEN", outputs.green, (177, 226, 79)),
        ("YELLOW", outputs.yellow, (85, 192, 255)),
        ("RED", outputs.red, red),
    ]
    spacing = (canvas.shape[1] - 350) // 3
    for i, (name, enabled, color) in enumerate(lamps):
        x = 205 + i * spacing
        cv2.circle(canvas, (x, 40), 10, color if enabled else muted,
                   -1 if enabled else 1, cv2.LINE_AA)
        label(name, x + 20, 45, color if enabled else muted)
    x = canvas.shape[1] - 133
    label("BUZZER", x, 30, muted)
    label("ON" if outputs.buzzer else "OFF", x, 58,
          red if outputs.buzzer else white, 0.55)
    if canvas is not strip:
        strip[:] = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA)
