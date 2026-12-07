"""Smoke tests: run with `pytest -q`. They use synthetic data and need no heavy models."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import canonicalize_face, session_features, utterance_timeline  # noqa: E402


def test_libreface_and_openface_columns_map_to_same_names():
    lf = pd.DataFrame({"frame_idx": [0, 1], "au_12_intensity": [1.0, 2.0], "au_12": [0, 1], "au_4": [1, 1]})
    of = pd.DataFrame({" timestamp": [0, 0.03], " AU12_r": [1.0, 2.0], " AU12_c": [0, 1], " AU04_c": [1, 1]})
    a, b = canonicalize_face(lf), canonicalize_face(of)
    for col in ("AU12_r", "AU12_c", "AU04_c"):
        assert col in a and col in b
    assert "timestamp" in b


def test_timeline_and_session_features():
    t = np.arange(0, 10, 0.2)
    frames = pd.DataFrame({"timestamp": t, "au_12_intensity": np.sin(t) + 1, "au_12": (np.sin(t) > 0).astype(int)})
    lld = pd.DataFrame({"timestamp": np.arange(0, 10, 0.01), "Loudness_sma3": 1.0,
                        "F0semitoneFrom27.5Hz_sma3nz": 30.0})
    utts = pd.DataFrame({"start": [0.5, 4.0], "end": [3.0, 8.0], "text": ["I feel fine", "never sleep well"]})
    tl = utterance_timeline(frames, lld, utts, [0.5, -0.5])
    assert len(tl) == 2 and "AU12_r" in tl and "loudness" in tl
    f = session_features(frames, lld, utts, [0.5, -0.5])
    assert "face_AU12_mean" in f and "voice_loudness_mean" in f and "text_sentiment_mean" in f


def test_end_to_end_synthetic(tmp_path):
    py = sys.executable
    run = lambda *a: subprocess.run([py, *a], cwd=ROOT, check=True, capture_output=True)  # noqa: E731
    run("scripts/make_synthetic.py", "--out", str(tmp_path / "syn"), "--n", "40")
    run("scripts/build_features.py", "--root", str(tmp_path / "syn"), "--out", str(tmp_path / "f.csv"),
        "--sentiment", "lexicon")
    run("scripts/train.py", "--features", str(tmp_path / "f.csv"), "--results", str(tmp_path / "res"),
        "--model-out", str(tmp_path / "m.joblib"))
    m = pd.read_csv(tmp_path / "res" / "metrics.csv")
    assert set(m["modality"]) == {"face", "voice", "text", "all"}
    assert (tmp_path / "m.joblib").exists()
