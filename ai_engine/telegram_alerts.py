"""Pair a dedicated Telegram bot for one test session only."""
import argparse
from getpass import getpass
from http.client import HTTPSConnection, HTTPException
import json
import re
import secrets
from threading import Thread


class TelegramError(Exception):
    """Failures must not print bot URLs, tokens or private message contents."""


def bot_call(token, method, **fields):
    connection = HTTPSConnection("api.telegram.org", timeout=6)
    try:
        connection.request("POST", f"/bot{token}/{method}", json.dumps(fields),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = json.loads(response.read())
        if response.status == 200 and isinstance(data, dict) and data.get("ok") is True:
            return data["result"]
    except (OSError, ValueError, KeyError, TypeError, HTTPException):
        pass
    finally:
        connection.close()
    raise TelegramError("Telegram request failed. Check the bot token and connection.")


def paired_chat(updates, code):
    matches = {}
    for update in updates:
        message = update.get("message") or {}
        chat = message.get("chat") or {}
        if (chat.get("type") == "private" and message.get("text") == f"/start {code}"
                and chat.get("id") == message.get("from", {}).get("id")
                and isinstance(chat.get("id"), int)):
            matches[chat["id"]] = chat
    if len(matches) != 1:
        raise TelegramError("No unique paired private chat. Restart setup with a dedicated bot.")
    return next(iter(matches.values()))


class TelegramSession:
    voice_prompt = "telegram"

    def __init__(self, token, chat_id):
        self.token = token
        self.chat_id = chat_id
        self.status = "Telegram enabled"
        self.worker = None

    def send(self, text):
        result = bot_call(self.token, "sendMessage", chat_id=self.chat_id, text=text)
        if not (isinstance(result, dict) and result.get("message_id")
                and (result.get("chat") or {}).get("id") == self.chat_id):
            raise TelegramError("Telegram acceptance could not be confirmed.")

    def _deliver(self, text):
        try:
            self.send(text)
            self.status = "Telegram accepted"
        except TelegramError:
            self.status = "Telegram unconfirmed"
        print("[SIMULATION]", self.status)

    def notify(self, completed):
        if self.worker and self.worker.is_alive():
            print("[SIMULATION] Telegram busy. New test skipped.")
            return
        stamp = completed.astimezone().strftime("%d %b %Y %H:%M:%S %z")
        text = (f"IntelliDrive TEST ONLY. Simulated SOS at {stamp}. "
                "The monitoring countdown expired without acknowledgement. "
                "This is a test. No action is needed.")
        self.status = "Telegram pending"
        self.worker = Thread(target=self._deliver, args=(text,), daemon=True)
        self.worker.start()

    def close(self):
        if self.worker:
            self.worker.join(timeout=7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor", action="store_true",
                        help="Offer monitoring after a successful Telegram test")
    args = parser.parse_args()
    token = getpass("Dedicated bot token (hidden, session only): ").strip()
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
        parser.error("Invalid bot token format.")
    try:
        bot = bot_call(token, "getMe")
        code = secrets.token_hex(12)
        print(f"Open https://t.me/{bot['username']}?start={code} and press Start.")
        input("Press Enter here after starting the private chat. ")
        chat = paired_chat(bot_call(token, "getUpdates", timeout=0), code)
        print(f"Recipient: {ascii(chat.get('first_name', ''))} (private chat {chat['id']})")
        if input("Type TEST to send one real Telegram test message: ").strip() != "TEST":
            return
        session = TelegramSession(token, chat["id"])
        session.send("IntelliDrive connection test only. No emergency. No action needed.")
        print("Telegram accepted the test. Check your private chat.")
        if args.monitor and input(
            "Type ENABLE to send a test message for each new simulated SOS until you quit: "
        ).strip() == "ENABLE":
            from ai_engine.combined_pipeline import main as monitor
            try:
                monitor(notifier=session)
            finally:
                session.close()
    except TelegramError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
