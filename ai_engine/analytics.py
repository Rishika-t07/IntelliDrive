"""Generate a local, offline snapshot of the SQLite driver log."""
import argparse
import json
import sqlite3
import webbrowser
from contextlib import closing
from datetime import datetime
from pathlib import Path

from ai_engine.event_log import DATABASE


def read_events(path=DATABASE):
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT started_utc, event_type, attention_score, risk_level,
            duration_seconds, outcome FROM events ORDER BY started_utc DESC, rowid DESC""")
        return [[datetime.fromisoformat(start).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                 *fields] for start, *fields in rows]


def render(rows):
    template = Path(__file__).with_name("analytics.html").read_text(encoding="utf-8")
    payload = json.dumps(rows, allow_nan=False).replace("<", r"\u003c")
    return template.replace("__STAMP__", datetime.now().strftime("%d %b %Y · %H:%M")).replace(
        "__ROWS__", payload
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    rows = read_events()
    report = DATABASE.with_name("driver_dashboard.html")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(rows), encoding="utf-8")
    print(f"{len(rows)} events | {report}")
    if not args.no_open:
        webbrowser.open(report.as_uri())


if __name__ == "__main__":
    main()
