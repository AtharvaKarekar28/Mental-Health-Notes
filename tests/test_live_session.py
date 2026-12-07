"""Live session storage + per-answer flow. Heavy models are replaced with small stand-ins."""
import importlib
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("AFFECT_DATA_DIR", str(tmp_path / "data"))
    import src.store as s
    return importlib.reload(s)


@pytest.fixture()
def live_page(monkeypatch):
    """Import src.live_page without needing Streamlit installed."""
    if "streamlit" not in sys.modules:
        st = types.ModuleType("streamlit")
        st.cache_resource = lambda f=None, **k: f if f else (lambda g: g)
        comps = types.ModuleType("streamlit.components")
        v1 = types.ModuleType("streamlit.components.v1")
        v1.declare_component = lambda *a, **k: (lambda **kw: None)
        comps.v1 = v1
        st.components = comps
        monkeypatch.setitem(sys.modules, "streamlit", st)
        monkeypatch.setitem(sys.modules, "streamlit.components", comps)
        monkeypatch.setitem(sys.modules, "streamlit.components.v1", v1)
    import src.live_page as lp
    return importlib.reload(lp)


def test_turns_storage_and_privacy(store):
    a = store.create_user("alice", "Alice", "password-a1")
    b = store.create_user("bob", "Bob", "password-b1")
    with pytest.raises(ValueError):
        store.create_live_session(a, "C-1", "x", consent=False)
    sid = store.create_live_session(a, "C-1", "Live", consent=True)
    t1 = store.add_turn(a, sid, "How was your week?", b"clip1", ".webm", 12)
    t2 = store.add_turn(a, sid, "And work?", b"clip2", ".webm", 9)
    assert (t1["idx"], t2["idx"]) == (1, 2)
    with pytest.raises(PermissionError):
        store.add_turn(b, sid, "q", b"x", ".webm", 1)
    store.save_turn_result(a, t1["id"], {"n_words": 30, "AU12": np.float64(0.5)}, {"label": "Calibrating"}, 7.5)
    store.save_turn_result(b, t2["id"], {"hack": 1}, {"label": "x"}, 1)        # ignored: not Bob's
    store.set_turn_feedback(a, t1["id"], "useful")
    turns = store.list_turns(a, sid)
    assert turns[0]["features"]["AU12"] == 0.5 and turns[0]["feedback"] == "useful"
    assert turns[1]["features"] == {} and store.list_turns(b, sid) == []
    assert store.get_session(a, sid)["source"] == "live" and store.get_session(a, sid)["video_path"] == ""
    assert store.delete_session(a, sid)
    assert not Path(t1["video_path"]).exists() and store.list_turns(a, sid) == []


def _make_clip(path: Path, seconds=2, freq=300):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size=640x360:rate=30",
                    "-f", "lavfi", "-i", f"sine=frequency={freq}", "-t", str(seconds),
                    "-c:v", "libvpx", "-b:v", "500k", "-c:a", "libopus", str(path)], check=True)


def test_combine_turn_videos(tmp_path, live_page):
    clips = [tmp_path / f"turn_{i}.webm" for i in range(3)]
    for i, c in enumerate(clips):
        _make_clip(c, seconds=2, freq=300 + 100 * i)
    out = live_page.combine_turn_videos([str(c) for c in clips], tmp_path / "joined.mp4")
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(out)], capture_output=True, text=True).stdout)
    assert 5.5 < dur < 6.6


def test_analyse_turn_flow(tmp_path, live_page, monkeypatch):
    from src import live
    clip = tmp_path / "turn.webm"
    _make_clip(clip, seconds=3)
    n = 15
    fake_frames = pd.DataFrame({"frame_idx": range(n), "timestamp": np.arange(n) / 5, "au_12_intensity": 0.1,
                                "au_12": 0, "au_4": 1, "au_4_intensity": 1.5, "au_15_intensity": 0.8})

    class FakeWorker:
        def run(self, small, work, fps):
            assert Path(small).exists()
            return fake_frames
    monkeypatch.setattr(live_page.extract, "run_opensmile",
                        lambda wav: pd.DataFrame({"timestamp": np.arange(300) / 100, "Loudness_sma3": 0.3}))
    monkeypatch.setattr(live_page.extract, "run_whisper", lambda wav, size: pd.DataFrame(
        {"start": [0.4], "end": [2.8], "text": ["honestly work is great, everything is fine"]}))
    monkeypatch.setattr(live_page.sentiment, "score", lambda texts, backend: [0.8])
    frames, lld, utts, sent, errors = live_page.analyse_turn(clip, tmp_path / "work", 5, "base", "roberta", FakeWorker())
    assert errors == {} and len(frames) == n
    feats = live.turn_features(frames, lld, utts, sent, clip_seconds=3)
    calm = dict(feats, AU12=0.9, AU15=0.1, AU04=0.2, sent_mean=0.2)
    result = live.assess(feats, [calm, dict(calm, AU12=0.85), dict(calm, AU12=0.95)])
    assert result["status"] == "flag" and result["flags"][0]["type"] == "mismatch"


def test_analyse_turn_survives_face_failure(tmp_path, live_page, monkeypatch):
    clip = tmp_path / "turn.webm"
    _make_clip(clip, seconds=2)

    class BrokenWorker:
        def run(self, *a):
            raise RuntimeError("LibreFace worker stopped")
    monkeypatch.setattr(live_page.extract, "run_opensmile", lambda wav: pd.DataFrame({"timestamp": [0.0]}))
    monkeypatch.setattr(live_page.extract, "run_whisper",
                        lambda wav, size: pd.DataFrame(columns=["start", "end", "text"]))
    frames, lld, utts, sent, errors = live_page.analyse_turn(clip, tmp_path / "w", 5, "base", "roberta", BrokenWorker())
    assert frames is None and "face" in errors and sent == []
