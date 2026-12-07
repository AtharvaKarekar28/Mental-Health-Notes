"""Plain-language wording for therapists: turns codes and numbers (AU12, z = -1.6, sentiment 0.7)
into sentences like "Smiled less than in earlier answers (a big change)".

Everything technical stays available behind the "Show technical details" switch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Facial action units in everyday words
FACE_WORDS = {
    1: "Worried brows (inner brows raised)", 2: "Raised brows (surprise)", 4: "Frowning (brows drawn together)",
    5: "Wide eyes", 6: "Cheeks lifted (genuine smile)", 7: "Tightened eyelids", 9: "Nose wrinkled",
    10: "Upper lip raised", 12: "Smiling", 14: "Dimpling", 15: "Mouth corners turned down", 17: "Chin pushed up",
    20: "Lips stretched", 23: "Lips pressed tight", 24: "Lips pressed together", 25: "Lips parted", 26: "Jaw dropped",
}

# How each measured change reads in words: (when it goes up, when it goes down)
CHANGE_WORDS = {
    "AU12": ("Smiled more", "Smiled less"),
    "AU06": ("Showed more genuine smiling (cheeks lifted)", "Showed less genuine smiling"),
    "AU04": ("Frowned more", "Frowned less"),
    "AU15": ("Turned the corners of the mouth down more", "Turned the mouth corners down less"),
    "AU01": ("Showed more worried-looking brows", "Showed fewer worried-looking brows"),
    "AU04_rate": ("Frowned more often", "Frowned less often"),
    "AU23_rate": ("Pressed the lips together more often", "Pressed the lips together less often"),
    "gaze_away": ("Looked away more", "Kept more eye contact"),
    "loudness": ("Spoke louder", "Spoke more quietly"),
    "pitch_sd": ("Spoke with a more lively, varied voice", "Spoke with a flatter voice"),
    "words_per_sec": ("Spoke faster", "Spoke more slowly"),
    "n_words": ("Gave a longer answer", "Gave a shorter answer"),
    "latency": ("Paused longer before answering", "Answered more quickly"),
    "sent_mean": ("Used more positive words", "Used more negative words"),
}

TECH_NAMES = {
    "AU12": "AU12 intensity", "AU06": "AU6 intensity", "AU04": "AU4 intensity", "AU15": "AU15 intensity",
    "AU01": "AU1 intensity", "AU04_rate": "AU4 presence rate", "AU23_rate": "AU23 presence rate",
    "gaze_away": "gaze angle", "loudness": "loudness (eGeMAPS)", "pitch_sd": "F0 SD", "words_per_sec": "words/sec",
    "n_words": "word count", "latency": "response latency (s)", "sent_mean": "mean sentiment",
}


def size_of_change(z: float) -> str:
    a = abs(z)
    return "a small change" if a < 1.5 else ("a clear change" if a < 2.5 else "a big change")


def change_sentence(key: str, z: float, compared_to: str = "in earlier answers") -> str:
    up, down = CHANGE_WORDS.get(key, (f"{key} went up", f"{key} went down"))
    return f"{up if z > 0 else down} than {compared_to} ({size_of_change(z)})"


def technical_line(key: str, z: float) -> str:
    return f"{TECH_NAMES.get(key, key)}: {z:+.1f} SD vs this client's earlier answers"


def tone_words(s: float | None) -> str:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "—"
    if s >= 0.5:
        return "positive"
    if s >= 0.2:
        return "somewhat positive"
    if s > -0.2:
        return "neutral"
    if s > -0.5:
        return "somewhat negative"
    return "negative"


def tone_sentence(s: float) -> str:
    return f"Words were {tone_words(s)}"


def vs_usual(z) -> str:
    """For tables: a z-score in words."""
    if z is None or (isinstance(z, float) and np.isnan(z)):
        return "—"
    if z <= -1.5:
        return "much less than usual"
    if z <= -0.75:
        return "less than usual"
    if z < 0.75:
        return "about usual"
    if z < 1.5:
        return "more than usual"
    return "much more than usual"


def clock(seconds: float) -> str:
    s = int(max(seconds, 0))
    return f"{s // 60}:{s % 60:02d}"


def _snippet(text: str, n: int = 90) -> str:
    text = " ".join(str(text).split())
    return f"“{text[:n]}{'…' if len(text) > n else ''}”"


# ---------------------------------------------------------------- review page
def utterance_table(timeline: pd.DataFrame) -> pd.DataFrame:
    """The per-sentence table in therapist language."""
    if timeline is None or not len(timeline):
        return pd.DataFrame()
    out = pd.DataFrame({"Time": timeline["start"].map(clock), "What was said": timeline["text"]})
    if "sentiment" in timeline:
        out["Tone of words"] = timeline["sentiment"].map(tone_words)
    for col, name in (("AU12_r_z", "Smiling"), ("AU04_r_z", "Frowning"), ("AU15_r_z", "Mouth corners down"),
                      ("loudness_z", "Voice loudness"), ("pitch_z", "Voice pitch")):
        if col in timeline:
            out[name] = timeline[col].map(vs_usual)
    return out


def session_summary(timeline: pd.DataFrame, max_moments: int = 4) -> dict:
    """A few plain sentences about the session plus moments worth revisiting."""
    if timeline is None or not len(timeline):
        return {"overview": ["No speech was detected, so there is nothing to summarise."], "moments": []}
    t = timeline.reset_index(drop=True)
    overview = []
    minutes = max((t["end"].max() - t["start"].min()) / 60, 0.1)
    overview.append(f"The client spoke {len(t)} sentence{'s' if len(t) != 1 else ''} over about "
                    f"{minutes:.0f} minute{'s' if round(minutes) != 1 else ''}.")
    if "sentiment" in t and t["sentiment"].notna().any():
        neg = (t["sentiment"] <= -0.25).mean()
        overview.append(f"Overall, their words were {tone_words(t['sentiment'].mean())}"
                        + (f", with {neg:.0%} of sentences sounding negative." if neg >= 0.2 else "."))
    if "AU12_r" in t and t["AU12_r"].notna().sum() >= 2:
        hi, lo = t["AU12_r"].idxmax(), t["AU12_r"].idxmin()
        if t.loc[hi, "AU12_r"] - t.loc[lo, "AU12_r"] >= 0.3:
            overview.append(f"They smiled most while saying {_snippet(t.loc[hi, 'text'], 60)} "
                            f"and least while saying {_snippet(t.loc[lo, 'text'], 60)}.")
    if "AU04_r_z" in t and t["AU04_r_z"].max() >= 1:
        i = t["AU04_r_z"].idxmax()
        overview.append(f"They frowned most while saying {_snippet(t.loc[i, 'text'], 60)}.")
    if "loudness_z" in t and len(t) >= 4:
        half = len(t) // 2
        diff = t["loudness_z"].iloc[half:].mean() - t["loudness_z"].iloc[:half].mean()
        if diff <= -0.5:
            overview.append("Their voice became quieter in the second half of the session.")
        elif diff >= 0.5:
            overview.append("Their voice became louder and more energetic in the second half of the session.")

    moments = []
    for i, r in t.iterrows():
        s = r.get("sentiment")
        if s is None or np.isnan(s):
            continue
        less_smile = r.get("AU12_r_z", 0) <= -1
        neg_face = r.get("AU15_r_z", 0) >= 1 or r.get("AU04_r_z", 0) >= 1
        if s >= 0.3 and (less_smile or neg_face):
            moments.append((abs(s) + 1, r, "Positive words, but the face looked less positive than usual"))
        elif s <= -0.3 and less_smile:
            moments.append((abs(s) + 1, r, "Negative words and less smiling than usual; mood may have dipped"))
        elif s >= 0.3 and r.get("AU12_r_z", 0) >= 1:
            moments.append((s, r, "Brightened: more smiling and positive words"))
    moments.sort(key=lambda m: m[0], reverse=True)
    return {"overview": overview,
            "moments": [{"time": clock(r["start"]), "what": what, "said": _snippet(r["text"])}
                        for _, r, what in moments[:max_moments]]}


def live_summary(turns: list[dict]) -> list[str]:
    """Plain summary of a live session's suggestion cards."""
    if not turns:
        return ["No answers were recorded."]
    lines = [f"{len(turns)} answer{'s' if len(turns) != 1 else ''} recorded."]
    by_label: dict[str, list[int]] = {}
    for t in turns:
        label = t["card"].get("label", "")
        if label and label not in ("Calibrating", "No notable change", "Getting to know this client", "Nothing stood out"):
            by_label.setdefault(label, []).append(t["idx"])
    if by_label:
        for label, idxs in by_label.items():
            lines.append(f"{label.replace('⚠️ ', '')}: answer{'s' if len(idxs) > 1 else ''} "
                         f"{', '.join(map(str, idxs))}.")
    else:
        lines.append("Nothing stood out compared with the client's own baseline.")
    rated = [t["feedback"] for t in turns if t.get("feedback")]
    if rated:
        lines.append(f"Therapist found {sum(f == 'useful' for f in rated)} of {len(rated)} rated suggestions useful.")
    return lines
