# IntelliDrive

![Python 3.13](https://img.shields.io/badge/Python-3.13-225e95)
![Platform Windows](https://img.shields.io/badge/Platform-Windows-156f83)
![SOS simulation](https://img.shields.io/badge/SOS-Simulation_only-97500e)

IntelliDrive is a webcam-based driver monitoring and emergency assistance
prototype. It combines eye closure, head pose and phone detections into an
attention score, displays warnings and plays local voice prompts.

**Use for stationary demonstrations only.** The standard launch simulates SOS
and ESP32 indicators locally. It does not contact anyone or operate hardware.
No Gmail account, Telegram bot or physical board is required.

[Run the monitor](#start-monitoring) · [Set up Python](#set-up-a-new-windows-environment) · [Project report](#project-report) · [Repository guide](#repository-guide)

## Project Contributors

- [Rishika Jain](https://github.com/Rishika-t07)
- [Jeevankumar](https://github.com/jeevankumargummala2006-blip)

## What the prototype does

| Feature | How it works |
| --- | --- |
| Eye and head monitoring | MediaPipe landmarks support individual eye states, blink tracking, PERCLOS and calibrated head pose. |
| Phone detection | YOLOv8n and a tracker check repeated observations before confirming a phone. |
| Driver feedback | The live dashboard shows attention scores, spoken warning prompts and virtual ESP32 indicators. |
| Emergency simulation | A five-second countdown starts after five seconds of qualifying risk. Space cancels a pending simulation. |
| Session review | SQLite records alert outcomes for a filterable offline report. |

## Project report

[Download the offline HTML report (ZIP)](https://raw.githubusercontent.com/Rishika-t07/IntelliDrive/main/docs/IntelliDrive-Project-Report.zip)

Extract the ZIP and open `IntelliDrive-Project-Report.html` in your browser.
All five diagrams are embedded. Select any diagram to enlarge it.

[PDF report](docs/IntelliDrive-Project-Report.pdf) ·
[Editable Word report](docs/IntelliDrive-Project-Report.docx) ·
[HTML source](docs/IntelliDrive-Project-Report.html)

## System architecture

![IntelliDrive system architecture](docs/system-architecture.svg)

The webcam supplies frames to two parallel analysis paths. MediaPipe landmarks
support eye and head tracking, while YOLO detects phones independently.
Prolonged eye closure can start the SOS timer even before a score is available.

[Download the slide-sized architecture diagram](docs/system-architecture.png)

## AI monitoring workflow

![IntelliDrive monitoring loop and simulated SOS path](docs/monitoring-workflow.svg)

The loop reuses the latest phone result between sampled frames. If the camera
stops returning frames, the pipeline interrupts active events and retries capture.
If only the face is missing, phone monitoring continues without an attention score.

[Download the slide-sized workflow PNG](docs/monitoring-workflow.png)

## Emergency SOS decision flow

![IntelliDrive SOS timing, recovery and cancellation](docs/emergency-sos.svg)

The five-second countdown is part of the ten-second total. Press Space during
the countdown to acknowledge the episode. After acknowledgement or completion,
the simulation waits for recovery before another SOS can start.

[Download the slide-sized SOS diagram](docs/emergency-sos.png)

## ESP32 integration

![Virtual indicators and proposed USB serial connection to an ESP32](docs/esp32-integration.svg)

Solid arrows show the running simulation. The buzzer indicator is visual.
The dashed path is a proposed extension. The existing `Outputs.serial_frame()`
helper encodes the state as newline-delimited JSON. The live loop does not
open a serial port. Board firmware, pin assignments and circuit validation
remain future work.

[Download the slide-sized ESP32 diagram](docs/esp32-integration.png)

## Technology stack

![IntelliDrive technologies and their roles in the Windows prototype](docs/technology-stack.svg)

The live dashboard uses OpenCV. The offline report uses HTML, CSS and
JavaScript to explore events saved in SQLite. See [requirements.txt](requirements.txt)
for the direct Python dependencies.

[Download the slide-sized technology overview](docs/technology-stack.png)

## Repository guide

| Path | Purpose |
| --- | --- |
| `ai_engine/combined_pipeline.py` | Webcam loop and live dashboard |
| `ai_engine/driver_alert.py`, `ai_engine/voices/` | Warning rules and offline audio |
| `ai_engine/emergency.py`, `ai_engine/virtual_esp32.py` | Local SOS countdown and virtual indicators |
| `ai_engine/event_log.py`, `ai_engine/analytics.py` | SQLite event history and report generator |
| `models/` | Runtime face and phone models |
| `tests/` | Automated regression tests |
| `diagnostics/` | Interactive webcam and head pose checks |
| `index.html`, `css/`, `js/` | Standalone web dashboard prototype, separate from the Python monitor |
| `docs/` | Diagrams and project reports |
| `archive/ai_engine.zip` | Historical source snapshot |
| `data/` | Local session records and generated reports |

The live detector loads `models/yolov8n.pt`. The root `yolov8n.pt` is a
different file retained for compatibility with the older detector.

Gmail and Telegram are experimental, separately launched
integrations. Their tests use simulated services and do not verify delivery.

## Start monitoring

Open PowerShell in the repository root. With the existing virtual environment,
run the following command.

```powershell
.\.venv\Scripts\python.exe -m ai_engine.combined_pipeline
```

Allow webcam access and face forward while the neutral head pose calibrates.
Eye monitoring starts automatically. Keep the monitoring window focused for
keyboard shortcuts.

| Key | Action |
| --- | --- |
| Q | Quit and release the camera |
| Space | Acknowledge a pending SOS countdown |
| N | Recalibrate the forward head position |
| O then C | Optionally personalize eye thresholds with open and closed eyes |
| R | Reset calibration and tracking |

## Set up a new Windows environment

The development environment uses Python 3.13 and Windows audio playback.
Use these commands only for a new checkout with Python 3.13 installed.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Check that `models/face_landmarker.task`, `models/yolov8n.pt` and the WAV
prompts in `ai_engine/voices/david/` are present. The requirements file pins
direct dependencies. Transitive dependencies, including PyTorch, may vary.

## Manual webcam checks

Close the live monitor first. Run one command at a time from the repository
root and press Q in the camera window to exit.

```powershell
.\.venv\Scripts\python.exe -m diagnostics.camera_test
.\.venv\Scripts\python.exe -m diagnostics.test_head_pose_monitor
```

## Demonstrate the system

| Stationary test | What to check |
| --- | --- |
| Look forward with eyes open | Once tracking is ready and risk is low, the virtual green light turns on. |
| Turn away or look down | Check the head direction and listen for the look-forward prompt after sustained distraction. |
| Move out of view | After two seconds, listen for “Face not visible”. |
| Hold a phone beside either ear | Orange marks a candidate. Green marks a confirmed phone. Check that an empty hand or watch doesn't trigger confirmation. |
| Keep both eyes closed | Listen for the warning and countdown. With uninterrupted qualifying readings, a simulated SOS completes at ten seconds. |
| Reopen your eyes | After recovery, check the session SOS count. A cancelled countdown does not increment it. |

The virtual buzzer is a visual indicator. The speakers play separate voice alerts.
Tracking gaps can pause or interrupt the SOS timer. PERCLOS describes recent
eye closure over a rolling window and does not measure the current countdown.
Glare, occlusion and camera angle can cause missed detections or false alerts.

## Review alerts

Run these commands separately to preview audio, print recent events or generate
the browser dashboard.

```powershell
.\.venv\Scripts\python.exe -m ai_engine.driver_alert
.\.venv\Scripts\python.exe -m ai_engine.event_log
.\.venv\Scripts\python.exe -m ai_engine.analytics
```

The report at `data/driver_dashboard.html` is a snapshot. Regenerate it after
each session. Overlapping alerts count separately, and the mean score uses
available readings at alert onset. Keep the report and local event history
(`data/driver_events.sqlite3`) private when sharing the project.
