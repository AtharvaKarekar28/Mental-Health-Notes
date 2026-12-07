"""Accounts, ownership and saved analysis results. Run with `pytest -q`."""
import importlib
import sys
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


def test_login(store):
    store.create_user("DrSmith", "Dr. Smith", "correct-horse")
    assert store.authenticate("drsmith", "correct-horse")["display_name"] == "Dr. Smith"
    assert store.authenticate("drsmith", "wrong-password") is None
    assert store.authenticate("nobody", "correct-horse") is None
    with pytest.raises(ValueError):
        store.create_user("x", "short", "12345678")      # username too short
    with pytest.raises(ValueError):
        store.create_user("validname", "v", "short")     # password too short
    store.set_password("drsmith", "new-password-1")
    assert store.authenticate("drsmith", "new-password-1")


def test_sessions_are_private_per_user(store):
    a = store.create_user("alice", "Alice", "password-a1")
    b = store.create_user("bob", "Bob", "password-b1")
    sid = store.add_session(a, "C-001", "First", "recorder", b"fakevideo", ".webm", consent=True)
    assert Path(store.get_session(a, sid)["video_path"]).read_bytes() == b"fakevideo"
    assert store.get_session(b, sid) is None          # Bob can't open Alice's session
    assert store.list_sessions(b) == []
    assert store.delete_session(b, sid) is False      # ...or delete it
    with pytest.raises(ValueError):
        store.add_session(a, "C-002", "No consent", "upload", b"x", ".mp4", consent=False)
    with pytest.raises(ValueError):
        store.add_session(a, "  ", "No client", "upload", b"x", ".mp4", consent=True)
    store.update_session(a, sid, "C-009", "Renamed", "note")
    assert store.get_session(a, sid)["client_code"] == "C-009"
    assert store.delete_session(a, sid) is True
    assert store.list_sessions(a) == []


def test_results_round_trip(tmp_path):
    from src import pipeline
    frames = pd.DataFrame({"timestamp": np.arange(0, 2, 0.2), "au_12_intensity": np.linspace(0, 1, 10)})
    lld = pd.DataFrame({"timestamp": [0.0, 0.01], "Loudness_sma3": [0.5, 0.6]})
    utts = pd.DataFrame({"start": [0.0], "end": [1.5], "text": ["hello there"]})
    pipeline.save_results(tmp_path, frames, lld, utts, [0.4], {}, {"fps": 5})
    f, l, u, s, errors, settings = pipeline.load_results(tmp_path)
    assert len(f) == 10 and len(l) == 2 and u["text"][0] == "hello there"
    assert s == [0.4] and settings["fps"] == 5 and errors == {}
    assert pipeline.load_results(tmp_path / "never") is None


def test_accounts_from_streamlit_secrets(store):
    import tomllib
    h = store.secret_hash("cloud-pass-123")
    toml_text = f'GEMINI_API_KEY = "x"\n\n[users.atharva]\nname = "Atharva"\npassword_hash = "{h}"\n'
    secrets = tomllib.loads(toml_text)
    assert store.sync_users_from_secrets(secrets["users"]) == 1
    assert store.authenticate("Atharva", "cloud-pass-123")["display_name"] == "Atharva"
    assert store.authenticate("atharva", "wrong-pass-123") is None
    store.sync_users_from_secrets({"atharva": {"name": "A.", "password_hash": store.secret_hash("new-pass-456")}})
    assert store.authenticate("atharva", "new-pass-456") and not store.authenticate("atharva", "cloud-pass-123")
    assert store.sync_users_from_secrets({"bad": {"password_hash": "plaintext"}}) == 0
