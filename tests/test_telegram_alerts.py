from datetime import datetime, timezone
import unittest
from unittest.mock import patch

from ai_engine import telegram_alerts as tg


def update(identifier=42, code="abc", kind="private"):
    return {"message": {"text": "/start " + code, "from": {"id": identifier},
                        "chat": {"id": identifier, "type": kind}}}


class TelegramTests(unittest.TestCase):
    def test_private_pairing_only(self):
        self.assertEqual(tg.paired_chat([update(), update(code="old")], "abc")["id"], 42)
        for rows in ([], [update(kind="group")], [update(), update(43)]):
            with self.assertRaises(tg.TelegramError):
                tg.paired_chat(rows, "abc")

    def test_no_message_without_confirmation(self):
        with (
            patch.object(tg, "getpass", return_value="123:dummy"),
            patch.object(tg.secrets, "token_hex", return_value="abc"),
            patch.object(tg, "bot_call", side_effect=[{"username": "dummy"}, [update()]]) as api,
            patch("builtins.input", side_effect=["", ""]),
            patch("sys.argv", ["test"]),
        ):
            tg.main()
        self.assertEqual([call.args[1] for call in api.call_args_list], ["getMe", "getUpdates"])

    def test_background_test_message(self):
        session = tg.TelegramSession("dummy", 42)
        with patch.object(tg, "bot_call", return_value={"message_id": 1, "chat": {"id": 42}}) as api:
            session.notify(datetime.now(timezone.utc))
            session.close()
        api.assert_called_once()
        self.assertIn("TEST ONLY", api.call_args.kwargs["text"])
        self.assertEqual(api.call_args.kwargs["chat_id"], 42)
        self.assertEqual(session.status, "Telegram accepted")

    def test_transport_error_is_redacted_and_not_retried(self):
        session = tg.TelegramSession("dummy", 42)
        with patch.object(tg, "HTTPSConnection") as connection, patch("builtins.print") as output:
            connection.return_value.request.side_effect = TimeoutError("dummy")
            session.notify(datetime.now(timezone.utc))
            session.close()
        connection.return_value.request.assert_called_once()
        self.assertNotIn("dummy", str(output.call_args_list))
        self.assertEqual(session.status, "Telegram unconfirmed")
