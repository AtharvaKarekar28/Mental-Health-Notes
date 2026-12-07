"""Turn frame-level face/voice data and transcripts into:
   1) one row of session features (for the model), and
   2) a per-utterance timeline (for the app).

The same functions run on E-DAIC files and on the app's own extraction, so the
model always sees features built the same way.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config

_AU_RE = re.compile(r"^au_?0*(\d+)(_r|_c|_intensity|_presence)?$")


# ---------------------------------------------------------------- face
def canonicalize_face(df: pd.DataFrame) -> pd.DataFrame:
    """Rename OpenFace / LibreFace / Py-Feat style AU columns to AU01_r (intensity) and AU01_c (presence).

    OpenFace:  ' AU12_r', ' AU12_c', ' confidence', ' success', ' timestamp'
    LibreFace: 'au_12_intensity' (intensity), 'au_12' (detection)
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        m = _AU_RE.match(c.lower())
        if not m:
            continue
        num, suffix = int(m.group(1)), m.group(2)
        if suffix in ("_r", "_intensity"):
            rename[c] = f"AU{num:02d}_r"
        else:  # '_c', '_presence' or bare 'au_12' (LibreFace detection)
            rename[c] = f"AU{num:02d}_c"
    df = df.rename(columns=rename)
    lower = {c.lower(): c for c in df.columns}
    for want in ("timestamp", "confidence", "success"):
        if want in lower and lower[want] != want:
            df = df.rename(columns={lower[want]: want})
    return df


def _valid_face_frames(df: pd.DataFrame) -> pd.DataFrame:
    keep = pd.Series(True, index=df.index)
    if "success" in df:
        keep &= df["success"] == 1
    if "confidence" in df:
        keep &= df["confidence"] >= config.MIN_FACE_CONFIDENCE
    return df[keep]


def face_summary(frames: pd.DataFrame | None) -> dict:
    if frames is None or len(frames) == 0:
        return {}
    df = canonicalize_face(frames)
    valid = _valid_face_frames(df)
    out = {"face_valid_ratio": len(valid) / max(len(df), 1)}
    for au in config.AU_INTENSITY:
        col = f"AU{au:02d}_r"
        if col in valid:
            out[f"face_AU{au:02d}_mean"] = valid[col].mean()
            out[f"face_AU{au:02d}_std"] = valid[col].std()
    for au in config.AU_PRESENCE:
        col = f"AU{au:02d}_c"
        if col in valid:
            out[f"face_AU{au:02d}_rate"] = (valid[col] > 0.5).mean()
    return out


# ---------------------------------------------------------------- voice
def canonicalize_voice(lld: pd.DataFrame) -> pd.DataFrame:
    """Pick the eGeMAPS columns we use, renamed to short names. Keeps 'timestamp' (seconds) if present."""
    cols = {str(c).strip().lower(): c for c in lld.columns}
    out = pd.DataFrame(index=lld.index)
    for short, key in config.VOICE_LLD.items():
        match = next((orig for low, orig in cols.items() if key in low), None)
        if match is not None:
            out[short] = pd.to_numeric(lld[match], errors="coerce")
    for tcol in ("timestamp", "frametime", "start"):
        if tcol in cols:
            out["timestamp"] = pd.to_numeric(lld[cols[tcol]], errors="coerce")
            break
    return out


def voice_summary(lld: pd.DataFrame | None) -> dict:
    if lld is None or len(lld) == 0:
        return {}
    v = canonicalize_voice(lld)
    out = {}
    voiced = v["f0"] > 0 if "f0" in v else pd.Series(True, index=v.index)
    out["voice_voiced_ratio"] = voiced.mean()
    for short in config.VOICE_LLD:
        if short not in v:
            continue
        s = v.loc[voiced, short] if short in config.VOICED_ONLY else v[short]
        out[f"voice_{short}_mean"] = s.mean()
        out[f"voice_{short}_std"] = s.std()
    return out


# ---------------------------------------------------------------- text
def _words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", str(text).lower())


def text_summary(utts: pd.DataFrame | None, sentiment: list[float] | None = None) -> dict:
    """utts needs columns: start, end, text (participant speech only)."""
    if utts is None or len(utts) == 0:
        return {}
    words = [w for t in utts["text"] for w in _words(t)]
    n = max(len(words), 1)
    speaking_min = max((utts["end"] - utts["start"]).clip(lower=0).sum() / 60, 1e-6)
    out = {
        "text_n_words": len(words),
        "text_words_per_min": len(words) / speaking_min,
        "text_first_person_rate": sum(w in config.FIRST_PERSON for w in words) / n,
        "text_absolutist_rate": sum(w in config.ABSOLUTIST for w in words) / n,
        "text_mean_utt_len": n / len(utts),
    }
    if sentiment is not None and len(sentiment):
        s = np.asarray(sentiment, dtype=float)
        out["text_sentiment_mean"] = s.mean()
        out["text_sentiment_std"] = s.std()
        out["text_negative_frac"] = (s < -0.25).mean()
    return out


def session_features(frames=None, lld=None, utts=None, sentiment=None) -> dict:
    feats = {}
    feats.update(face_summary(frames))
    feats.update(voice_summary(lld))
    feats.update(text_summary(utts, sentiment))
    return feats


# ---------------------------------------------------------------- timeline (app)
def utterance_timeline(frames, lld, utts, sentiment=None) -> pd.DataFrame:
    """One row per spoken utterance: mean AUs, voice and sentiment inside that time window.
    Voice and face values are also z-scored within the session (relative to this person's own baseline),
    which reduces the effect of mic quality and lighting."""
    if utts is None or len(utts) == 0:
        return pd.DataFrame()
    face = _valid_face_frames(canonicalize_face(frames)) if frames is not None and len(frames) else None
    voice = canonicalize_voice(lld) if lld is not None and len(lld) else None
    rows = []
    for i, u in utts.reset_index(drop=True).iterrows():
        row = {"start": u["start"], "end": u["end"], "text": u["text"]}
        if sentiment is not None:
            row["sentiment"] = sentiment[i]
        if face is not None and "timestamp" in face:
            w = face[(face["timestamp"] >= u["start"]) & (face["timestamp"] < u["end"])]
            for au in config.AU_INTENSITY:
                col = f"AU{au:02d}_r"
                if col in w:
                    row[col] = w[col].mean() if len(w) else np.nan
        if voice is not None and "timestamp" in voice:
            w = voice[(voice["timestamp"] >= u["start"]) & (voice["timestamp"] < u["end"])]
            if "loudness" in w:
                row["loudness"] = w["loudness"].mean()
            if "f0" in w:
                voiced = w.loc[w["f0"] > 0, "f0"]
                row["pitch"] = voiced.mean() if len(voiced) else np.nan
        rows.append(row)
    tl = pd.DataFrame(rows)
    for c in [c for c in tl.columns if c.startswith("AU") or c in ("loudness", "pitch")]:
        sd = tl[c].std()
        tl[c + "_z"] = (tl[c] - tl[c].mean()) / sd if sd and sd > 0 else 0.0
    return tl


MODALITY_PREFIX = {"face": "face_", "voice": "voice_", "text": "text_"}


def columns_for(modality: str, columns) -> list[str]:
    if modality == "all":
        return [c for c in columns if c.startswith(tuple(MODALITY_PREFIX.values()))]
    return [c for c in columns if c.startswith(MODALITY_PREFIX[modality])]
