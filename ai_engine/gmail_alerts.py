"""Send explicitly enabled IntelliDrive test emails through Gmail SMTP."""
import argparse
from contextlib import contextmanager
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import localtime
from getpass import getpass
from queue import SimpleQueue
import smtplib
import ssl
from threading import Thread


@contextmanager
def connect_gmail(port=465):
    context = ssl.create_default_context()
    client = None
    if port == 465:
        try:
            client = smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15, context=context)
        except (TimeoutError, ConnectionError, smtplib.SMTPServerDisconnected):
            print("Connection interrupted on 465. Trying STARTTLS on 587.")
    if client is None:
        client = smtplib.SMTP("smtp.gmail.com", 587, timeout=15)
        try:
            client.starttls(context=context)
        except Exception:
            client.close()
            raise
    with client as server:
        yield server


def address(value):
    value = value.strip()
    if not value.isascii() or not value.isprintable() or value.count("@") != 1:
        raise ValueError
    parsed = Address(addr_spec=value)
    if not parsed.username or "." not in parsed.domain or parsed.addr_spec != value:
        raise ValueError
    return value


class GmailSession:
    voice_prompt = "gmail"

    def __init__(self, sender, recipient, password, port=465):
        self.port = port
        self.sender = address(sender)
        self.recipient = address(recipient)
        self._password = password
        self.status = "Gmail enabled"
        self.detail = ""
        self.pending = SimpleQueue()
        self.worker = None

    def send(self, completed=None):
        message = EmailMessage()
        message["From"] = self.sender
        message["To"] = self.recipient
        message["Date"] = localtime()
        if completed is None:
            message["Subject"] = "IntelliDrive connection test"
            body = "This email confirms the IntelliDrive test connection."
        else:
            message["Subject"] = "[TEST] IntelliDrive simulated SOS"
            stamp = completed.astimezone().strftime("%d %b %Y %H:%M:%S %z")
            body = f"The driver monitoring countdown expired without acknowledgement at {stamp}."
        message.set_content(f"TEST ONLY. No action is needed.\n\n{body}\nThis is a simulation.")
        stage = "connection"
        self.detail = ""
        try:
            with connect_gmail(self.port) as server:
                stage = "encrypted SMTP greeting"
                server.ehlo_or_helo_if_needed()
                stage = "sign-in"
                server.login(self.sender, self._password)
                stage = "message submission"
                refused = server.send_message(message, from_addr=self.sender,
                                              to_addrs=[self.recipient])
                stage = "disconnect"
            if refused:
                self.detail = "Gmail refused the recipient address."
                return "Gmail unconfirmed"
            return "Gmail accepted"
        except (OSError, ValueError) as error:
            # Never print SMTP response bodies or credentials.
            code = getattr(error, "smtp_code", None)
            self.detail = f"Failed during {stage} ({type(error).__name__}"
            if isinstance(code, int):
                self.detail += f", SMTP {code}"
            self.detail += ")."
            if stage == "disconnect" and not refused:
                return "Gmail accepted"
            if isinstance(error, smtplib.SMTPAuthenticationError):
                self.detail += " Check your Gmail address and Google app password."
                return "Gmail sign-in failed"
            if stage in ("encrypted SMTP greeting", "sign-in"):
                self.detail += " No email was submitted."
            if stage == "message submission":
                self.detail += " Check Sent mail before retrying."
            return "Gmail unconfirmed"

    def _deliver(self):
        while True:
            completed = self.pending.get()
            if completed is None:
                break
            self.status = self.send(completed)
            print("[SIMULATION]", self.status, self.detail)

    def notify(self, completed):
        if self.worker is None:
            self.worker = Thread(target=self._deliver, daemon=True)
            self.worker.start()
        self.status = "Gmail pending"
        self.pending.put(completed)

    def close(self):
        if self.worker:
            self.pending.put(None)
            self.worker.join(timeout=10)
            if self.worker.is_alive():
                print("Gmail delivery still pending at shutdown. Check Sent mail.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, choices=(465, 587), default=465,
                        help="465 for implicit TLS or 587 for STARTTLS")
    parser.add_argument("--monitor", action="store_true",
                        help="Offer monitoring after a successful connection test")
    args = parser.parse_args()
    try:
        sender = address(input("Your Gmail address: "))
        recipient = address(input("Test recipient (Enter for yourself): ") or sender)
    except ValueError:
        parser.error("Enter one plain email address per prompt.")
    print(f"From {sender} to {recipient}")
    if input("Type TEST to send one connection test email: ").strip() != "TEST":
        return
    password = getpass("Google app password (hidden, session only): ").replace(" ", "")
    if len(password) != 16 or not password.isascii() or not password.isalnum():
        parser.error("Use a 16-character Google app password. Never enter your normal password.")
    session = GmailSession(sender, recipient, password, port=args.port)
    result = session.send()
    if result != "Gmail accepted":
        parser.exit(1, f"{result}. {session.detail} Monitoring not started.\n")
    print("Gmail accepted the test. Check the recipient inbox and spam folder.")
    if args.monitor and input(
        f"Type ENABLE to email {recipient} for each new simulated SOS until quit: "
    ).strip() == "ENABLE":
        from ai_engine.combined_pipeline import main as monitor
        try:
            monitor(notifier=session)
        finally:
            session.close()


if __name__ == "__main__":
    main()
