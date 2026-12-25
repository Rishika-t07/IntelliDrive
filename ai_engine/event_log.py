"""Local alert history. Run python -m ai_engine.event_log to see recent events."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from queue import SimpleQueue
from threading import Thread
from time import monotonic
from uuid import uuid4

from ai_engine.emergency import EmergencySimulation


DATABASE = Path(__file__).resolve().parents[1] / "data" / "driver_events.sqlite3"


class EventLog:
    """Queue transitions only. The worker owns the database connection."""

    def __init__(self, path=DATABASE):
        self.path = Path(path)
        self.pending = SimpleQueue()
        self.open_events = {}
        self.previous = None
        self.failed = False
        self.saved_sos = None
        self.worker = Thread(target=self._write, daemon=True)
        self.worker.start()

    def _write(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=1)
            try:
                db.execute("""CREATE TABLE IF NOT EXISTS events (
                    id TEXT PRIMARY KEY, event_type TEXT NOT NULL,
                    started_utc TEXT NOT NULL, ended_utc TEXT,
                    duration_seconds REAL, attention_score INTEGER, risk_level TEXT,
                    outcome TEXT NOT NULL DEFAULT 'open'
                )""")
                def count_completed():
                    return db.execute(
                        "SELECT COUNT(*) FROM events WHERE event_type=? AND outcome='simulated'",
                        (EmergencySimulation.EVENT,),
                    ).fetchone()[0]

                self.saved_sos = count_completed()
                print("[INFO] Driver history ready:", self.path)
                while True:
                    job = self.pending.get()
                    if job is None:
                        break
                    sql, params, refresh_sos = job
                    with db:
                        db.execute(sql, params)
                    if refresh_sos:
                        self.saved_sos = count_completed()
            finally:
                db.close()
        except (OSError, sqlite3.Error) as error:
            self.failed = True
            self.saved_sos = None
            print(f"[WARNING] Driver history unavailable at {self.path}: {error}")

    def update(self, now, active, observable, score):
        if self.failed:
            return
        if self.previous is not None and now - self.previous > 0.75:
            self.interrupt(self.previous)
        self.previous = now
        for label in self.open_events.keys() - active:
            self._end(label, now, "recovered" if label in observable else "interrupted")
        for label in active - self.open_events.keys():
            key = uuid4().hex
            self.open_events[label] = (key, now)
            self.pending.put((
                """INSERT INTO events (id, event_type, started_utc, attention_score, risk_level)
                   VALUES (?, ?, ?, ?, ?)""",
                (key, label, datetime.now(timezone.utc).isoformat(),
                 (score or {}).get("attention_score"), (score or {}).get("risk_level")),
                False,
            ))

    def finish(self, label, now, outcome):
        """Close an active countdown with its explicit user or simulation outcome."""
        if label in self.open_events:
            self._end(label, now, outcome)

    def _end(self, label, now, outcome):
        key, start = self.open_events.pop(label)
        self.pending.put((
            """UPDATE events SET ended_utc=?, duration_seconds=?, outcome=? WHERE id=?""",
            (datetime.now(timezone.utc).isoformat(), round(max(0, now - start), 3), outcome, key),
            outcome == "simulated",
        ))

    def interrupt(self, now):
        for label in list(self.open_events):
            self._end(label, now, "interrupted")
        self.previous = None

    def close(self):
        self.interrupt(monotonic())
        self.pending.put(None)
        self.worker.join()


def recent_events(path=DATABASE):
    if not path.exists():
        print(f"No database at {path}. Restart ai_engine.combined_pipeline and check for 'Driver history ready'.")
        return
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        rows = db.execute("""SELECT started_utc, event_type, attention_score, risk_level,
                             duration_seconds, outcome FROM events
                             ORDER BY started_utc DESC LIMIT 20""").fetchall()
        if not rows:
            print("No driver events recorded yet.")
        for stamp, label, score, risk, duration, outcome in rows:
            local = datetime.fromisoformat(stamp).astimezone()
            elapsed = f"{duration:.1f}s" if duration is not None else "-"
            print(f"{local:%Y-%m-%d %H:%M:%S} | {label} | "
                  f"{score if score is not None else 'N/A'} {risk or ''} | {elapsed} | {outcome}")
    finally:
        db.close()


if __name__ == "__main__":
    recent_events()
