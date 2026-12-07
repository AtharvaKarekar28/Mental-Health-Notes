"""Load E-DAIC / DAIC-WOZ (or the synthetic stand-in, which copies the E-DAIC layout).

Expected layout (E-DAIC):
  <root>/<id>_P/features/<id>_OpenFace2.1.0_Pose_gaze_AUs.csv
  <root>/<id>_P/features/<id>_OpenSMILE2.3.0_egemaps.csv
  <root>/<id>_P/<id>_Transcript.csv
  <root>/labels/{train,dev,test}_split.csv   (Participant_ID, PHQ_Score, ...)

File names are matched loosely (case-insensitive patterns), so small naming differences are OK.
Check one participant folder against these patterns the first time you unpack the real data.
"""
from __future__ import annotations

import re
from fnmatch import fnmatch
from pathlib import Path

import pandas as pd

FACE_PATTERNS = ["*AUs*.csv", "*openface*.csv", "*CLNF_AUs*.txt"]
VOICE_PATTERNS = ["*egemaps*.csv"]
TRANSCRIPT_PATTERNS = ["*transcript*.csv"]


def read_any_csv(path: Path) -> pd.DataFrame:
    """Reads comma, semicolon or tab separated files (openSMILE uses ';', DAIC-WOZ transcripts use tabs)."""
    with open(path, "r", errors="ignore") as f:
        head = f.readline()
    sep = max([",", ";", "\t"], key=head.count)
    df = pd.read_csv(path, sep=sep, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _find(folder: Path, patterns) -> Path | None:
    files = [p for p in folder.rglob("*") if p.is_file()]
    for pat in patterns:
        for p in files:
            if fnmatch(p.name.lower(), pat.lower()):
                return p
    return None


def participants(root: Path) -> dict[int, Path]:
    out = {}
    for d in Path(root).iterdir():
        m = re.match(r"^(\d+)_P$", d.name)
        if d.is_dir() and m:
            out[int(m.group(1))] = d
    return dict(sorted(out.items()))


def load_transcript(path: Path) -> pd.DataFrame:
    """Returns participant utterances with columns start, end, text."""
    df = read_any_csv(path)
    low = {c.lower(): c for c in df.columns}
    start = next(low[c] for c in low if "start" in c)
    end = next(low[c] for c in low if "end" in c or "stop" in c)
    text = next(low[c] for c in low if c in ("text", "value", "transcript"))
    out = pd.DataFrame({"start": pd.to_numeric(df[start], errors="coerce"),
                        "end": pd.to_numeric(df[end], errors="coerce"),
                        "text": df[text].astype(str)})
    if "speaker" in low:  # DAIC-WOZ includes Ellie's lines too
        out = out[df[low["speaker"]].astype(str).str.lower().str.startswith("participant")]
    return out.dropna(subset=["start", "end"]).reset_index(drop=True)


def load_session(folder: Path):
    face = _find(folder, FACE_PATTERNS)
    voice = _find(folder, VOICE_PATTERNS)
    trans = _find(folder, TRANSCRIPT_PATTERNS)
    return (read_any_csv(face) if face else None,
            read_any_csv(voice) if voice else None,
            load_transcript(trans) if trans else None)


def load_labels(root: Path) -> pd.DataFrame:
    """Combine all label/split files into: id, phq8, split."""
    frames = []
    for p in Path(root).rglob("*.csv"):
        name = p.name.lower()
        if not ("split" in name or "label" in name):
            continue
        df = read_any_csv(p)
        low = {c.lower(): c for c in df.columns}
        id_col = next((low[c] for c in low if "participant" in c), None)
        phq_col = next((low[c] for c in low if "phq" in c and "binary" not in c and "bin" not in c
                        and ("score" in c or "8" in c or c == "phq")), None)
        if id_col is None or phq_col is None:
            continue
        split = next((s for s in ("train", "dev", "test") if s in name), "unknown")
        frames.append(pd.DataFrame({"id": df[id_col].astype(int),
                                    "phq8": pd.to_numeric(df[phq_col], errors="coerce"),
                                    "split": split}))
    if not frames:
        raise FileNotFoundError(f"No label files with a participant + PHQ column found under {root}")
    return pd.concat(frames).dropna().drop_duplicates("id").reset_index(drop=True)
