"""Show what's in the app's SQLite database (data/app.db): tables, row counts and a peek at each.

  python scripts/explore_db.py            # overview
  python scripts/explore_db.py turns      # first rows of one table

You can also open data/app.db in "DB Browser for SQLite" or run SQL with Python:
  import sqlite3, pandas as pd
  pd.read_sql("SELECT client_code, COUNT(*) FROM sessions GROUP BY client_code", sqlite3.connect("data/app.db"))
"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import store  # noqa: E402

DESCRIPTIONS = {
    "users": "therapist accounts (passwords stored only as salted hashes)",
    "sessions": "one row per recorded/uploaded/live session (client code, title, video file path)",
    "turns": "live sessions: one row per client answer, with its suggestion card and therapist rating",
    "analysis_runs": "when a session was analysed, with which settings",
    "utterances": "every sentence the client said, with timing and tone of words",
    "face_frames": "facial movements per video frame (LibreFace)",
    "voice_frames": "voice measurements ~100 times per second (openSMILE)",
}

if len(sys.argv) > 1:
    table = sys.argv[1]
    con = sqlite3.connect(store.DB_PATH)
    cols = "id, username, display_name, created_at" if table == "users" else "*"   # never print password hashes
    print(pd.read_sql_query(f'SELECT {cols} FROM "{table}" LIMIT 10', con).to_string())
else:
    print(f"Database: {store.DB_PATH}\n")
    for name, n in store.table_counts().items():
        print(f"{name:<15} {n:>8} rows   {DESCRIPTIONS.get(name, '')}")
