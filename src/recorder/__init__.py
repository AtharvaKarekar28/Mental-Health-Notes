"""In-browser video recorder for Streamlit (camera + mic via the browser's MediaRecorder).

mode="single": record -> play back -> "Use this recording" (Add session page).
mode="turn":   camera stays on; "Client answering" / "Answer done"; each answer is sent automatically
               (Live session page). Each answer has a new "id" and an increasing "turn" number.

Returns None until a recording is sent, then a dict:
  {"id": str, "bytes": b"...", "mime": "video/webm", "ext": ".webm", "seconds": int, "turn": int}
Needs the app to be opened over https (Codespaces forwarded ports are) or on localhost.
"""
from __future__ import annotations

import base64
from pathlib import Path

import streamlit.components.v1 as components

_component = components.declare_component("session_recorder", path=str(Path(__file__).parent / "frontend"))


def session_recorder(max_seconds: int = 600, video_bits_per_second: int = 800_000, mode: str = "single",
                     key: str | None = None):
    val = _component(max_seconds=max_seconds, video_bits_per_second=video_bits_per_second, mode=mode,
                     key=key, default=None)
    if not val or not val.get("data"):
        return None
    mime = val.get("mime") or "video/webm"
    return {
        "id": val["id"],
        "bytes": base64.b64decode(val["data"]),
        "mime": mime,
        "ext": ".mp4" if "mp4" in mime else ".webm",
        "seconds": val.get("seconds", 0),
        "turn": val.get("turn", 0),
    }
