import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ai_engine.driver_alert import DriverAlerts
from ai_engine.event_log import EventLog, recent_events


class EventLogTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "events.sqlite3"

    def rows(self):
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        return db.execute("""SELECT event_type, attention_score, risk_level,
                             duration_seconds, outcome FROM events ORDER BY event_type""").fetchall()

    def test_overlapping_alerts_and_recovery(self):
        history = EventLog(self.path)
        alerts = DriverAlerts(lambda urgent: None)
        for i in range(10):
            now = i / 2
            score = {"attention_score": 35, "risk_level": "CRITICAL"}
            alerts.update(now, {"eye_state": "CLOSED" if i < 8 else "OPEN"},
                          {"face_detected": True}, {"available": i < 9, "confirmed": True}, score)
            history.update(now, alerts.active, alerts.observable, score)
        history.close()
        self.assertEqual(self.rows(), [
            ("CRITICAL - Eyes closed", 35, "CRITICAL", 3.0, "recovered"),
            ("Phone detected", 35, "CRITICAL", 3.5, "interrupted"),
        ])
        with patch("builtins.print") as output:
            recent_events(self.path)
            self.assertEqual(output.call_count, 2)

    def test_gap_shutdown_and_restart(self):
        history = EventLog(self.path)
        for t in (0, 0.5, 5):
            history.update(t, {"Face not visible"}, set(), None)
        with patch("ai_engine.event_log.monotonic", return_value=6):
            history.close()
        EventLog(self.path).close()
        self.assertCountEqual(self.rows(), [
            ("Face not visible", None, None, 0.5, "interrupted"),
            ("Face not visible", None, None, 1.0, "interrupted"),
        ])

    def test_unwritable_database_disables_only_logging(self):
        with patch("builtins.print"):
            history = EventLog(self.path.parent)
            history.close()
        self.assertTrue(history.failed)
