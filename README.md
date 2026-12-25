# IntelliDrive

IntelliDrive is a webcam-based driver monitoring and emergency assistance
prototype. It combines eye closure, head pose and phone detections into an
attention score, displays warnings and plays local voice prompts.

**Use for stationary demonstrations only.** The standard launch simulates SOS
and ESP32 indicators locally. It does not contact anyone or operate hardware.
No Gmail account, Telegram bot or physical board is required.

## Repository guide

| Path | Purpose |
| --- | --- |
| `ai_engine/combined_pipeline.py` | Webcam loop and live dashboard |
| `ai_engine/driver_alert.py`, `ai_engine/voices/` | Warning rules and offline audio |
| `ai_engine/emergency.py`, `ai_engine/virtual_esp32.py` | Local SOS countdown and virtual indicators |
| `ai_engine/event_log.py`, `ai_engine/analytics.py` | SQLite event history and report generator |
| `models/` | Runtime face and phone models |
| `tests/` | Automated regression tests |
| `data/` | Local session records and generated reports |

Use the source files in `ai_engine/` for development. The root ZIP is an
older snapshot. Gmail and Telegram are experimental, separately launched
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
