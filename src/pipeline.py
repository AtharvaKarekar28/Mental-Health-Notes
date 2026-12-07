"""Run the face/voice/words analysis on a saved session and keep the results on disk,
so reopening a session is instant and doesn't re-run the models."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import extract, sentiment


def analyze_video(video: Path, out_dir: Path, fps: int, whisper_size: str, backend: str, log=print):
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
    save_results(out_dir, frames, lld, utts, sent, errors,
                 {"fps": fps, "whisper": whisper_size, "sentiment_backend": backend})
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
