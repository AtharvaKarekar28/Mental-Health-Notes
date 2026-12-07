"""Plain-language wording for therapists."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import plain  # noqa: E402


def test_change_sentences_have_no_codes():
    s = plain.change_sentence("AU12", -1.8)
    assert s == "Smiled less than in earlier answers (a clear change)"
    assert plain.change_sentence("latency", 2.7).startswith("Paused longer") and "big change" in plain.change_sentence("latency", 2.7)
    for k in plain.CHANGE_WORDS:
        for z in (-2, 2):
            txt = plain.change_sentence(k, z)
            assert "AU" not in txt and "σ" not in txt and "SD" not in txt


def test_words_for_numbers():
    assert plain.tone_words(0.7) == "positive" and plain.tone_words(-0.3) == "somewhat negative"
    assert plain.vs_usual(-2) == "much less than usual" and plain.vs_usual(0.1) == "about usual"
    assert plain.clock(75) == "1:15"


def test_session_summary_and_table():
    tl = pd.DataFrame({"start": [0, 10, 20, 30], "end": [8, 18, 28, 38],
                       "text": ["work is great honestly", "I like my friends", "I can't sleep", "it's been hard"],
                       "sentiment": [0.7, 0.8, -0.6, -0.5], "AU12_r": [0.2, 1.5, 0.3, 0.2],
                       "AU12_r_z": [-1.2, 1.4, -1.0, -1.1], "AU04_r_z": [0, -0.5, 1.2, 0.8],
                       "AU15_r_z": [1.1, -0.5, 0.2, 0.3], "loudness_z": [1, 0.8, -0.9, -1.0]})
    s = plain.session_summary(tl)
    text = " ".join(s["overview"])
    assert "4 sentences" in text and "smiled most while saying “I like my friends”" in text
    assert "quieter in the second half" in text
    whats = [m["what"] for m in s["moments"]]
    assert any("face looked less positive" in w for w in whats) and any("mood may have dipped" in w for w in whats)
    table = plain.utterance_table(tl)
    assert list(table.columns)[:3] == ["Time", "What was said", "Tone of words"]
    assert table["Smiling"].iloc[1] == "more than usual"


def test_live_summary():
    turns = [{"idx": 1, "card": {"label": "Getting to know this client"}, "feedback": None},
             {"idx": 2, "card": {"label": "Possible mismatch"}, "feedback": "useful"},
             {"idx": 3, "card": {"label": "Possible mismatch"}, "feedback": "not useful"}]
    lines = plain.live_summary(turns)
    assert "Possible mismatch: answers 2, 3." in lines and "1 of 2 rated" in lines[-1]
