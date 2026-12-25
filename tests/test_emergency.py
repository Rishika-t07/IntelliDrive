import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_engine.analytics import read_events
from ai_engine.emergency import EmergencySimulation
from ai_engine.event_log import EventLog


class SimulationTest(unittest.TestCase):
    def setUp(self):
        self.sim = EmergencySimulation()

    def frame(self, now, state="CLOSED", risk="HIGH"):
        return self.sim.update(now, {"eye_state": state}, {"risk_level": risk})

    def countdown(self):
        for i in range(10):
            self.assertEqual(self.frame(i / 2), (None, None))
        self.assertIn("5s", self.frame(5)[0])

    def test_timeout_logged_once_and_rearmed_after_recovery(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.sqlite3"
            log = EventLog(path)
            outcomes = []
            for i in range(41):
                now = i / 2
                banner, outcome = self.frame(now)
                if outcome:
                    outcomes.append((now, outcome))
                    log.finish(self.sim.EVENT, now, outcome)
                active = {self.sim.EVENT} if self.sim.deadline is not None else set()
                log.update(now, active, set(), None)
            log.close()
            self.assertEqual(log.saved_sos, 1)
            restarted = EventLog(path)
            restarted.update(0, {self.sim.EVENT}, set(), None)
            restarted.finish(self.sim.EVENT, 1, "recovered")
            restarted.close()
            self.assertEqual(restarted.saved_sos, 1)
            self.assertEqual(outcomes, [(10, "simulated")])
            self.assertIn("no message sent", banner)
            self.assertCountEqual([r[4:] for r in read_events(path)],
                                  [[5.0, "simulated"], [1.0, "recovered"]])
        for t in (20.5, 21, 21.5):
            self.frame(t, "OPEN", "LOW")
        self.assertIsNone(self.sim.latched)
        self.assertEqual(self.sim.simulated_count, 1)
        self.assertIn("SOS simulation completed", self.sim.summary)

    def test_space_only_during_countdown(self):
        self.assertFalse(self.sim.acknowledge())
        self.countdown()
        self.assertTrue(self.sim.acknowledge())
        self.assertFalse(self.sim.acknowledge())
        for i in range(11, 51):
            self.assertIsNone(self.frame(i / 2)[1])
        self.assertEqual(self.sim.latched, "acknowledged")
        self.assertIn("Cancelled with SPACE", self.sim.summary)

    def test_recovery_at_deadline(self):
        self.countdown()
        for i in range(11, 20):
            self.frame(i / 2)
        for t in (10, 10.5):
            self.assertIn("paused", self.frame(t, "OPEN")[0])
        self.assertEqual(self.frame(11, "OPEN"), (None, "recovered"))
        self.assertIn("Cancelled after recovery", self.sim.summary)
        self.assertEqual(self.sim.simulated_count, 0)

    def test_brief_reopening_pauses_without_restarting(self):
        self.countdown()
        for i in range(11, 21):
            state = "OPEN" if i == 16 else "CLOSED"
            self.assertIsNone(self.frame(i / 2, state)[1])
        self.assertEqual(self.frame(10.5)[1], "simulated")

    def test_irregular_frames_do_not_extend_initial_delay(self):
        for i in range(20):
            self.assertIsNone(self.frame(i * 0.51)[1])
        self.assertEqual(self.frame(10.0)[1], "simulated")

    def test_bad_tracking_and_time_gap_abort(self):
        self.countdown()
        self.assertIn("paused", self.frame(5.5, "UNCERTAIN")[0])
        self.assertEqual(self.frame(5.8, "UNCERTAIN"), (None, None))
        self.assertIn("Interrupted", self.sim.summary)
        self.assertIsNone(self.sim.deadline)
        for i in range(12, 24):
            self.frame(i / 2, "OPEN", "CRITICAL")
        self.assertIsNotNone(self.sim.deadline)
        self.assertEqual(self.frame(30), (None, None))
        self.assertIsNone(self.sim.deadline)
        self.assertEqual(self.sim.update(31, None, None), (None, None))

    def test_short_dropout_keeps_progress_but_excludes_missing_time(self):
        for i in range(26):
            self.frame(i / 4)
        for t in (6.3, 6.4, 6.5):
            self.assertIn("paused", self.sim.update(t, None, None)[0])
        for i in range(27, 42):
            self.assertIsNone(self.frame(i / 4)[1])
        self.assertEqual(self.frame(10.5)[1], "simulated")

    def test_uncertainty_at_deadline_cannot_fire_sos(self):
        for i in range(40):
            self.frame(i / 4)
        self.assertIn("paused", self.frame(10, "UNCERTAIN")[0])
        for t in (10.25, 10.75):
            self.assertIsNone(self.frame(t, "OPEN")[1])
        self.assertEqual(self.frame(11.25, "OPEN")[1], "recovered")
        self.assertEqual(self.sim.simulated_count, 0)

    def test_high_risk_alone_and_normal_blinks_do_not_escalate(self):
        for i in range(60):
            self.assertEqual(self.frame(i / 2, "OPEN" if i % 4 else "CLOSED"), (None, None))

    def test_eye_closure_does_not_require_a_head_score(self):
        for i in range(250):
            self.assertIsNone(self.frame(i / 25, risk=None)[1])
        self.assertEqual(self.frame(10, risk=None)[1], "simulated")

    def test_fragmented_closure_before_countdown(self):
        # At 25 FPS mix short landmark losses, asymmetric readings and
        # a single false opening. Missing intervals must not earn credit.
        results = []
        for i in range(351):
            state = {32: "UNCERTAIN", 70: "ONE_EYE_CLOSED", 71: "UNCERTAIN",
                     93: "OPEN", 140: "UNCERTAIN", 190: "UNCERTAIN",
                     230: "UNCERTAIN"}.get(i, "CLOSED")
            _, result = self.frame(i / 25, state)
            if result:
                results.append((i / 25, result))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][1], "simulated")
        self.assertGreater(results[0][0], 10)
        self.assertLess(results[0][0], 11)

    def test_sustained_reopening_clears_early_progress(self):
        for i in range(8):
            self.frame(i / 2)
        self.assertIn("3.5/10s", self.sim.summary)
        for t in (4, 4.5, 5):
            self.frame(t, "OPEN")
        self.assertIsNone(self.sim.started)
        self.assertIn("recovery at 4.0s", self.sim.summary)
        for i in range(12, 20):
            self.frame(i / 2)
        self.assertIsNone(self.sim.deadline)

    def test_tracking_loss_before_countdown_reports_progress(self):
        for i in range(7):
            self.frame(i / 2)
        self.sim.update(3.5, None, None)
        self.sim.update(4, None, None)
        self.assertIn("tracking gap at 3.0s", self.sim.summary)
        self.assertIsNone(self.sim.started)
