"""Users and saved sessions (SQLite + files on disk).

- Passwords are stored as salted PBKDF2-SHA256 hashes, never in plain text.
- Every session belongs to one user; all reads/deletes check ownership.
- Videos:   data/videos/<user_id>/<session_id>.<ext>
- Analysis: data/sessions/<session_id>/
Everything under data/ is git-ignored.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config

DATA = Path(os.environ.get("AFFECT_DATA_DIR", "data"))
DB_PATH = DATA / "app.db"
_ITER = 200_000

# Columns kept from the analysis (fixed, so OpenFace- or LibreFace-style input lands in the same table)
FACE_COLUMNS = (["frame_idx", "timestamp"] + [f"AU{a:02d}_r" for a in config.AU_INTENSITY]
                + [f"AU{a:02d}_c" for a in config.AU_PRESENCE]
                + ["gaze_yaw", "gaze_pitch", "head_pitch", "head_yaw", "head_roll", "facial_expression"])
VOICE_COLUMNS = ["timestamp"] + list(config.VOICE_LLD.values())   # names that still match canonicalize_voice

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    pw_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    client_code TEXT NOT NULL,
    title TEXT NOT NULL,
    notes TEXT DEFAULT '',
    source TEXT NOT NULL,            -- 'recorder' or 'upload'
    video_path TEXT NOT NULL,
    consent INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    analyzed_at TEXT,
    analysis_settings TEXT
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    idx INTEGER NOT NULL,
    question TEXT DEFAULT '',
    video_path TEXT NOT NULL,
    seconds REAL,
    features TEXT,                   -- JSON: numbers for this answer + transcript
    card TEXT,                       -- JSON: suggestion shown to the therapist
    feedback TEXT,                   -- 'useful' / 'not useful'
    analysis_seconds REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS analysis_runs (       -- one row per analysed session
    session_id INTEGER PRIMARY KEY REFERENCES sessions(id),
    settings TEXT,                   -- JSON: fps, whisper model, sentiment backend
    errors TEXT,                     -- JSON: steps that failed
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS utterances (          -- one row per spoken sentence
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    idx INTEGER, start REAL, "end" REAL, text TEXT, sentiment REAL
);
CREATE INDEX IF NOT EXISTS ix_utt_session ON utterances(session_id);
""" + f"""
CREATE TABLE IF NOT EXISTS face_frames (         -- one row per analysed video frame (LibreFace)
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    {", ".join(f'"{c}" {"TEXT" if c == "facial_expression" else "REAL"}' for c in FACE_COLUMNS)}
);
CREATE INDEX IF NOT EXISTS ix_face_session ON face_frames(session_id);
CREATE TABLE IF NOT EXISTS voice_frames (        -- ~100 rows per second of audio (openSMILE eGeMAPS)
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    {", ".join(f'"{c}" REAL' for c in VOICE_COLUMNS)}
);
CREATE INDEX IF NOT EXISTS ix_voice_session ON voice_frames(session_id);
"""


def _connect() -> sqlite3.Connection:
    DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- users
def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _ITER).hex()


def create_user(username: str, display_name: str, password: str) -> int:
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,32}", username):
        raise ValueError("Username: 3-32 characters, letters/numbers/._- only")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    salt = os.urandom(16)
    with _connect() as con:
        cur = con.execute(
            "INSERT INTO users (username, display_name, pw_hash, salt, created_at) VALUES (?,?,?,?,?)",
            (username, display_name.strip() or username, _hash(password, salt), salt.hex(), _now()))
        return cur.lastrowid


def set_password(username: str, password: str):
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    salt = os.urandom(16)
    with _connect() as con:
        n = con.execute("UPDATE users SET pw_hash=?, salt=? WHERE username=?",
                        (_hash(password, salt), salt.hex(), username.strip().lower())).rowcount
    if not n:
        raise ValueError(f"No user '{username}'")


def authenticate(username: str, password: str) -> dict | None:
    with _connect() as con:
        row = con.execute("SELECT * FROM users WHERE username=?", (username.strip().lower(),)).fetchone()
    if row is None:
        _hash(password, b"0" * 16)  # same work either way, so timing doesn't reveal valid usernames
        return None
    if hmac.compare_digest(row["pw_hash"], _hash(password, bytes.fromhex(row["salt"]))):
        return {"id": row["id"], "username": row["username"], "display_name": row["display_name"]}
    return None


def secret_hash(password: str) -> str:
    """One-line hash for Streamlit Cloud secrets: pbkdf2_sha256$iterations$salt$hash (no plain passwords)."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    salt = os.urandom(16)
    return f"pbkdf2_sha256${_ITER}${salt.hex()}${_hash(password, salt)}"


def sync_users_from_secrets(users: dict) -> int:
    """Create/update accounts listed in Streamlit secrets ([users.<username>] name=..., password_hash=...).
    Lets the app work on Streamlit Community Cloud, where there's no terminal and the disk resets."""
    n = 0
    for username, info in (users or {}).items():
        try:
            algo, iters, salt, digest = str(info["password_hash"]).split("$")
            if algo != "pbkdf2_sha256" or int(iters) != _ITER:
                continue
        except (KeyError, ValueError):
            continue
        uname = str(username).strip().lower()
        name = str(info.get("name", uname))
        with _connect() as con:
            row = con.execute("SELECT id FROM users WHERE username=?", (uname,)).fetchone()
            if row:
                con.execute("UPDATE users SET display_name=?, pw_hash=?, salt=? WHERE id=?", (name, digest, salt, row["id"]))
            else:
                con.execute("INSERT INTO users (username, display_name, pw_hash, salt, created_at) VALUES (?,?,?,?,?)",
                            (uname, name, digest, salt, _now()))
        n += 1
    return n


def list_users() -> list[dict]:
    with _connect() as con:
        return [dict(r) for r in con.execute("SELECT id, username, display_name, created_at FROM users")]


# ---------------------------------------------------------------- sessions
def add_session(user_id: int, client_code: str, title: str, source: str, video_bytes: bytes,
                ext: str, consent: bool, notes: str = "") -> int:
    if not consent:
        raise ValueError("Consent is required before saving a session")
    client_code = client_code.strip()
    if not client_code:
        raise ValueError("Client code is required")
    ext = "." + re.sub(r"[^a-z0-9]", "", ext.lower().lstrip(".") or "webm")
    with _connect() as con:
        cur = con.execute(
            "INSERT INTO sessions (user_id, client_code, title, notes, source, video_path, consent, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (user_id, client_code, title.strip() or "Session", notes, source, "", 1, _now()))
        sid = cur.lastrowid
        path = DATA / "videos" / str(user_id) / f"{sid}{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(video_bytes)
        con.execute("UPDATE sessions SET video_path=? WHERE id=?", (str(path), sid))
    return sid


def list_sessions(user_id: int) -> list[dict]:
    with _connect() as con:
        rows = con.execute("SELECT * FROM sessions WHERE user_id=? ORDER BY created_at DESC, id DESC",
                           (user_id,)).fetchall()
    return [dict(r) for r in rows]


def get_session(user_id: int, session_id: int) -> dict | None:
    """Returns the session only if it belongs to this user."""
    with _connect() as con:
        row = con.execute("SELECT * FROM sessions WHERE id=? AND user_id=?", (session_id, user_id)).fetchone()
    return dict(row) if row else None


def session_dir(session_id: int) -> Path:
    return DATA / "sessions" / str(int(session_id))


def mark_analyzed(user_id: int, session_id: int, settings: dict):
    with _connect() as con:
        con.execute("UPDATE sessions SET analyzed_at=?, analysis_settings=? WHERE id=? AND user_id=?",
                    (_now(), json.dumps(settings), session_id, user_id))


def update_session(user_id: int, session_id: int, client_code: str, title: str, notes: str):
    with _connect() as con:
        con.execute("UPDATE sessions SET client_code=?, title=?, notes=? WHERE id=? AND user_id=?",
                    (client_code.strip(), title.strip(), notes, session_id, user_id))


def delete_session(user_id: int, session_id: int) -> bool:
    s = get_session(user_id, session_id)
    if not s:
        return False
    if s["video_path"]:
        Path(s["video_path"]).unlink(missing_ok=True)
    shutil.rmtree(session_dir(session_id), ignore_errors=True)
    shutil.rmtree(_turn_dir(user_id, session_id), ignore_errors=True)
    with _connect() as con:
        con.execute("DELETE FROM turns WHERE session_id=?", (session_id,))
        for table in ("analysis_runs", "utterances", "face_frames", "voice_frames"):
            con.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))
        con.execute("DELETE FROM sessions WHERE id=? AND user_id=?", (session_id, user_id))
    return True


# ---------------------------------------------------------------- live sessions (one clip per answer)
def _turn_dir(user_id: int, session_id: int) -> Path:
    return DATA / "videos" / str(int(user_id)) / f"{int(session_id)}_turns"


def create_live_session(user_id: int, client_code: str, title: str, consent: bool, notes: str = "") -> int:
    if not consent:
        raise ValueError("Consent is required before starting a session")
    if not client_code.strip():
        raise ValueError("Client code is required")
    with _connect() as con:
        cur = con.execute(
            "INSERT INTO sessions (user_id, client_code, title, notes, source, video_path, consent, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (user_id, client_code.strip(), title.strip() or "Live session", notes, "live", "", 1, _now()))
        return cur.lastrowid


def add_turn(user_id: int, session_id: int, question: str, video_bytes: bytes, ext: str, seconds: float) -> dict:
    if not get_session(user_id, session_id):
        raise PermissionError("Not your session")
    with _connect() as con:
        idx = con.execute("SELECT COALESCE(MAX(idx), 0) + 1 FROM turns WHERE session_id=?", (session_id,)).fetchone()[0]
        path = _turn_dir(user_id, session_id) / f"turn_{idx:03d}.{ext.lstrip('.') or 'webm'}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(video_bytes)
        cur = con.execute("INSERT INTO turns (session_id, idx, question, video_path, seconds, created_at)"
                          " VALUES (?,?,?,?,?,?)", (session_id, idx, question, str(path), seconds, _now()))
        return {"id": cur.lastrowid, "idx": idx, "video_path": str(path)}


def save_turn_result(user_id: int, turn_id: int, features: dict, card: dict, analysis_seconds: float):
    with _connect() as con:
        con.execute("UPDATE turns SET features=?, card=?, analysis_seconds=? WHERE id=? AND session_id IN "
                    "(SELECT id FROM sessions WHERE user_id=?)",
                    (json.dumps(features, default=float), json.dumps(card), analysis_seconds, turn_id, user_id))


def set_turn_feedback(user_id: int, turn_id: int, feedback: str):
    with _connect() as con:
        con.execute("UPDATE turns SET feedback=? WHERE id=? AND session_id IN "
                    "(SELECT id FROM sessions WHERE user_id=?)", (feedback, turn_id, user_id))


def list_turns(user_id: int, session_id: int) -> list[dict]:
    with _connect() as con:
        rows = con.execute("SELECT t.* FROM turns t JOIN sessions s ON s.id = t.session_id "
                           "WHERE t.session_id=? AND s.user_id=? ORDER BY t.idx", (session_id, user_id)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["features"] = json.loads(d["features"]) if d["features"] else {}
        d["card"] = json.loads(d["card"]) if d["card"] else {}
        out.append(d)
    return out


def set_session_video(user_id: int, session_id: int, video_path: str):
    with _connect() as con:
        con.execute("UPDATE sessions SET video_path=? WHERE id=? AND user_id=?", (video_path, session_id, user_id))


# ---------------------------------------------------------------- analysis results (face / voice / words)
def save_analysis(session_id: int, frames, lld, utts, sentiment, errors: dict, settings: dict):
    """Replace this session's stored analysis with new results (all in app.db)."""
    from .features import canonicalize_face, canonicalize_voice
    with _connect() as con:
        for table in ("analysis_runs", "utterances", "face_frames", "voice_frames"):
            con.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))
        con.execute("INSERT INTO analysis_runs (session_id, settings, errors, created_at) VALUES (?,?,?,?)",
                    (session_id, json.dumps(settings), json.dumps(errors), _now()))
        if frames is not None and len(frames):
            f = canonicalize_face(frames).rename(columns={"pitch": "head_pitch", "yaw": "head_yaw", "roll": "head_roll"})
            f = f.reindex(columns=FACE_COLUMNS)
            f.insert(0, "session_id", session_id)
            f.to_sql("face_frames", con, if_exists="append", index=False)
        if lld is not None and len(lld):
            v = canonicalize_voice(lld).rename(columns={k: val for k, val in config.VOICE_LLD.items()})
            v = v.reindex(columns=VOICE_COLUMNS)
            v.insert(0, "session_id", session_id)
            v.to_sql("voice_frames", con, if_exists="append", index=False, chunksize=5000)
        if utts is not None and len(utts):
            u = utts[["start", "end", "text"]].reset_index(drop=True).copy()
            u.insert(0, "idx", range(1, len(u) + 1))
            u["sentiment"] = list(sentiment) if sentiment is not None and len(sentiment) == len(u) else None
            u.insert(0, "session_id", session_id)
            u.to_sql("utterances", con, if_exists="append", index=False)


def load_analysis(session_id: int):
    """Returns (frames, lld, utts, sentiment, errors, settings) or None if this session was never analysed."""
    with _connect() as con:
        run = con.execute("SELECT * FROM analysis_runs WHERE session_id=?", (session_id,)).fetchone()
        if run is None:
            return None
        q = lambda sql: pd.read_sql_query(sql, con, params=(session_id,)).drop(columns="session_id")  # noqa: E731
        frames = q("SELECT * FROM face_frames WHERE session_id=? ORDER BY timestamp")
        lld = q("SELECT * FROM voice_frames WHERE session_id=? ORDER BY timestamp")
        utts = q('SELECT * FROM utterances WHERE session_id=? ORDER BY idx')
    sent = None
    if len(utts):
        utts["text"] = utts["text"].fillna("").astype(str)
        sent = utts["sentiment"].tolist() if utts["sentiment"].notna().all() else None
    utts = utts.drop(columns=["idx", "sentiment"], errors="ignore")
    return (frames if len(frames) else None, lld if len(lld) else None, utts, sent,
            json.loads(run["errors"] or "{}"), json.loads(run["settings"] or "{}"))


def table_counts() -> dict:
    """Row counts per table (for the README / presentation)."""
    with _connect() as con:
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        return {n: con.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in names}
