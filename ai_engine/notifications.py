"""Offline emergency contact previews. This module has no delivery transport."""

import argparse
import sqlite3
from contextlib import closing
from datetime import datetime

from ai_engine.emergency import EmergencySimulation
from ai_engine.event_log import DATABASE


CONTACT = DATABASE.with_name("contact_label.txt")


def contact_label(path=CONTACT):
    try:
        label = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return "Demo contact"
    return label if label.isprintable() and len(label) <= 60 else "Demo contact"


def preview(recipient, completed):
    stamp = completed.astimezone().strftime("%d %b %Y, %H:%M:%S %Z")
    return (
        f"[PREVIEW ONLY - NOT SENT] To: {recipient}\n"
        f"IntelliDrive test: The driver monitoring countdown expired at {stamp} "
        "without acknowledgement. This is a simulation. No action is needed."
    )


def latest_completion(path=DATABASE):
    if not path.exists():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute(
            """SELECT ended_utc FROM events
               WHERE event_type=? AND outcome='simulated' AND ended_utc IS NOT NULL
               ORDER BY ended_utc DESC LIMIT 1""", (EmergencySimulation.EVENT,)
        ).fetchone()
    return datetime.fromisoformat(row[0]) if row else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contact", help="Save a local display label, such as Family")
    parser.add_argument("--demo", action="store_true", help="Preview without recording an SOS")
    args = parser.parse_args()
    if args.contact is not None:
        label = args.contact.strip()
        if not label.isprintable() or not 1 <= len(label) <= 60:
            parser.error("Use a display label of 1 to 60 printable characters.")
        CONTACT.parent.mkdir(exist_ok=True, parents=True)
        CONTACT.write_text(label, encoding="utf-8")
    completed = datetime.now().astimezone() if args.demo else latest_completion()
    if completed is None:
        print("No completed SOS simulation found. Use --demo for a sample.")
        return
    print("Demo" if args.demo else "Reconstructed from the latest completed simulation")
    print(preview(contact_label(), completed))


if __name__ == "__main__":
    main()
