from datetime import datetime, timezone
import unittest
from unittest.mock import patch

from ai_engine import gmail_alerts as gmail


class GmailTests(unittest.TestCase):
    def setUp(self):
        self.smtp = self.enterContext(patch.object(gmail.smtplib, "SMTP_SSL"))
        self.server = self.smtp.return_value.__enter__.return_value
        self.server.send_message.return_value = {}
        self.sender = "driver@example.com"
        self.session = gmail.GmailSession(self.sender, "test@example.com", "a" * 16)

    def test_cancel_before_credentials(self):
        with (patch("sys.argv", ["test"]), patch("builtins.input", side_effect=[self.sender, "", ""]),
              patch.object(gmail, "getpass") as password):
            gmail.main()
        password.assert_not_called()
        self.smtp.assert_not_called()

    def test_confirmed_test_and_opt_in(self):
        with (patch("sys.argv", ["test", "--monitor"]),
              patch("builtins.input", side_effect=[self.sender, "", "TEST", "ENABLE"]),
              patch.object(gmail, "getpass", return_value="abcd efgh ijkl mnop"),
              patch("ai_engine.combined_pipeline.main") as monitor):
            gmail.main()
        self.server.login.assert_called_once_with(self.sender, "abcdefghijklmnop")
        self.assertEqual(self.server.send_message.call_args.kwargs["to_addrs"], [self.sender])
        self.assertEqual(monitor.call_args.kwargs["notifier"].voice_prompt, "gmail")

    def test_simulation_email(self):
        self.session.notify(datetime.now(timezone.utc))
        self.session.close()
        self.assertEqual(self.smtp.call_args.args, ("smtp.gmail.com", 465))
        self.assertTrue(self.smtp.call_args.kwargs["context"].check_hostname)
        self.server.send_message.assert_called_once()
        message = self.server.send_message.call_args.args[0]
        self.assertIn("[TEST]", message["Subject"])
        self.assertIn("No action is needed", message.get_content())
        self.assertEqual(self.session.status, "Gmail accepted")

    def test_failure_does_not_retry_or_disclose_credentials(self):
        self.server.login.side_effect = gmail.smtplib.SMTPAuthenticationError(535, b"private")
        self.assertEqual(self.session.send(), "Gmail sign-in failed")
        self.server.send_message.assert_not_called()
        self.server.login.side_effect = TimeoutError("private")
        self.assertEqual(self.session.send(), "Gmail unconfirmed")
        self.assertEqual(self.smtp.call_count, 2)

    def test_multiple_addresses_rejected(self):
        for value in ["a@example.com,b@example.com", "a@example.com\nBcc: x", ""]:
            with self.assertRaises(ValueError):
                gmail.address(value)

    def test_fallback_requires_tls_before_login(self):
        self.smtp.side_effect = TimeoutError()
        with patch.object(gmail.smtplib, "SMTP") as alternate:
            alternate.return_value.starttls.side_effect = gmail.ssl.SSLError("private")
            self.assertEqual(self.session.send(), "Gmail unconfirmed")
            self.assertEqual(alternate.call_args.args[1], 587)
            alternate.return_value.login.assert_not_called()
            alternate.return_value.__enter__.return_value.login.assert_not_called()
            self.assertIn("connection", self.session.detail)

    def test_explicit_starttls(self):
        session = gmail.GmailSession(self.sender, self.sender, "a" * 16, port=587)
        with patch.object(gmail.smtplib, "SMTP") as alternate:
            server = alternate.return_value.__enter__.return_value
            server.send_message.return_value = {}
            self.assertEqual(session.send(), "Gmail accepted")
            self.smtp.assert_not_called()
            alternate.assert_called_once_with("smtp.gmail.com", 587, timeout=15)
            self.assertTrue(alternate.return_value.starttls.call_args.kwargs["context"].check_hostname)
            server.send_message.assert_called_once()

    def test_disconnect_before_submission(self):
        for operation in ("ehlo_or_helo_if_needed", "login"):
            with self.subTest(operation=operation):
                method = getattr(self.server, operation)
                method.side_effect = gmail.smtplib.SMTPServerDisconnected("private")
                self.assertEqual(self.session.send(), "Gmail unconfirmed")
                self.assertIn("No email was submitted", self.session.detail)
                self.assertNotIn("private", self.session.detail)
                self.server.send_message.assert_not_called()
                method.side_effect = None

    def test_submission_failure_is_redacted_and_not_retried(self):
        self.server.send_message.side_effect = gmail.smtplib.SMTPDataError(554, b"private")
        self.assertEqual(self.session.send(), "Gmail unconfirmed")
        self.assertIn("message submission", self.session.detail)
        self.assertIn("SMTP 554", self.session.detail)
        self.assertNotIn("private", self.session.detail)
        self.server.send_message.assert_called_once()

    def test_disconnect_failure_after_acceptance(self):
        self.smtp.return_value.__exit__.side_effect = TimeoutError()
        self.assertEqual(self.session.send(), "Gmail accepted")
        self.server.send_message.assert_called_once()
