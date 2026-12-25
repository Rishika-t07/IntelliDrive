import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_engine.emergency import EmergencySimulation
from ai_engine.event_log import EventLog
from ai_engine.notifications import contact_label, latest_completion, preview


class NotificationTests(unittest.TestCase):
    def test_only_completed_simulations_qualify(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "events.sqlite3"
            self.assertIsNone(latest_completion(path))
            self.assertFalse(path.exists())
            for outcome in ("recovered", "acknowledged", "interrupted", "simulated"):
                log = EventLog(path)
                log.update(0, {EmergencySimulation.EVENT}, set(), None)
                log.finish(EmergencySimulation.EVENT, 1, outcome)
                log.close()
                self.assertEqual(latest_completion(path) is not None, outcome == "simulated")

    def test_display_label_and_preview(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "label.txt"
            self.assertEqual(contact_label(path), "Demo contact")
            path.write_text("Family", encoding="utf-8")
            stamp = datetime.now(timezone.utc)
            message = preview(contact_label(path), stamp)
            self.assertIn("NOT SENT", message)
            self.assertIn("To: Family", message)
            self.assertIn(stamp.astimezone().strftime("%H:%M:%S"), message)
            path.write_text("invalid\nlabel", encoding="utf-8")
            self.assertEqual(contact_label(path), "Demo contact")
