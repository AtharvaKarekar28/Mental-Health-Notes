"""Run the face/voice/words analysis on a saved session and keep the results on disk,
so reopening a session is instant and doesn't re-run the models."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import extract, sentiment


def analyze_video(video: Path, out_dir: Path, fps: int, whisper_size: str, backend: str, log=print,
                  session_id: int | None = None):
    """out_dir holds temporary media (small video, wav). Results go to the SQLite database when
    session_id is given, otherwise to CSV files in out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    errors, frames, lld, utts, sent = {}, None, None, None, None
    log("Preparing video and audio (ffmpeg)…")
    small, wav = extract.prepare_media(video, out_dir / "media", fps=fps)
    log("Face: LibreFace action units…")
    try:
        frames = extract.run_libreface(small, out_dir / "media", fps)
    except Exception as e:  # keep going with the other signals
        errors["face"] = str(e)
    log("Voice: openSMILE eGeMAPS…")
    try:
        lld = extract.run_opensmile(wav)
    except Exception as e:
        errors["voice"] = str(e)
    log("Words: Whisper transcript + sentiment…")
    try:
        utts = extract.run_whisper(wav, whisper_size)
        sent = sentiment.score(utts["text"].tolist(), backend=backend) if len(utts) else []
    except Exception as e:
        errors["text"] = str(e)
    settings = {"fps": fps, "whisper": whisper_size, "sentiment_backend": backend}
    if session_id is not None:
        from . import store
        store.save_analysis(session_id, frames, lld, utts, sent, errors, settings)
    else:
        save_results(out_dir, frames, lld, utts, sent, errors, settings)
    return frames, lld, utts, sent, errors


def save_results(out_dir: Path, frames, lld, utts, sent, errors, settings):
    if frames is not None:
        frames.to_csv(out_dir / "face_frames.csv", index=False)
    if lld is not None:
        lld.to_csv(out_dir / "voice_lld.csv", index=False)
    if utts is not None:
        u = utts.copy()
        if sent is not None and len(sent) == len(u):
            u["sentiment"] = sent
        u.to_csv(out_dir / "utterances.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps({"errors": errors, "settings": settings}, indent=2))


def load_results(out_dir: Path):
    """Returns (frames, lld, utts, sent, errors, settings) or None if never analysed."""
    meta_p = out_dir / "meta.json"
    if not meta_p.exists():
        return None
    meta = json.loads(meta_p.read_text())
    read = lambda name: pd.read_csv(out_dir / name) if (out_dir / name).exists() else None  # noqa: E731
    frames, lld, utts = read("face_frames.csv"), read("voice_lld.csv"), read("utterances.csv")
    if frames is not None and "frame_idx" in frames:  # rebuild timing (fixes sessions analysed before the fix)
        frames["timestamp"] = frames["frame_idx"] / meta.get("settings", {}).get("fps", 5)
    sent = None
    if utts is not None:
        utts["text"] = utts["text"].fillna("").astype(str)
        if "sentiment" in utts:
            sent = utts["sentiment"].tolist()
            utts = utts.drop(columns="sentiment")
    return frames, lld, utts, sent, meta.get("errors", {}), meta.get("settings", {})


def load_session_results(session_id: int, legacy_dir: Path):
    """Database first; sessions analysed before the database update still load from their CSV files."""
    from . import store
    res = store.load_analysis(session_id)
    if res is not None:
        fps = res[5].get("fps", 5)
        if res[0] is not None and res[0]["frame_idx"].notna().any():
            res[0]["timestamp"] = res[0]["frame_idx"] / fps
        return res
    return load_results(legacy_dir)
