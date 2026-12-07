"""Live-session engine: after each client answer, compare it with the client's earlier answers
in the same session and produce one suggestion card for the therapist.

Pipeline per answer:
  turn_features()  -> numbers for this answer (face, voice, words)
  assess()         -> safety check, z-scores vs earlier answers, rule matches
  suggest()        -> wording for the therapist (Claude if configured, otherwise templates)

Design rules: signals are compared with THIS client's own baseline, wording is tentative
("may", "possible"), nothing is a diagnosis, and crisis language overrides everything.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from . import plain
from .features import _valid_face_frames, canonicalize_face, canonicalize_voice

CALIBRATION_TURNS = 2   # first answers only build the baseline
Z = 1.0                 # how unusual (in standard deviations) a change must be to count

# Minimum spread per feature, so 2-3 similar answers don't make tiny changes look huge
FLOORS = {
    "AU12": 0.15, "AU06": 0.15, "AU04": 0.15, "AU15": 0.10, "AU01": 0.10,
    "AU04_rate": 0.10, "AU23_rate": 0.10, "gaze_away": 3.0,
    "loudness": 0.05, "pitch_sd": 0.5, "words_per_sec": 0.3, "n_words": 8,
    "latency": 0.8, "sent_mean": 0.25,
}

LABELS = {
    "AU12": "smiling (AU12)", "AU06": "cheek raise (AU6)", "AU04": "brow lowering (AU4)",
    "AU15": "lip corners down (AU15)", "AU01": "inner brow raise (AU1)", "AU04_rate": "brow lowering frequency",
    "AU23_rate": "lip tightening (AU23)", "gaze_away": "looking away", "loudness": "voice loudness",
    "pitch_sd": "pitch variation", "words_per_sec": "speaking rate", "n_words": "answer length",
    "latency": "pause before answering", "sent_mean": "word sentiment",
}

CRISIS_PATTERNS = [
    r"\bkill(ing)? myself\b", r"\bend(ing)? (my|it) (life|all)\b", r"\bsuicid", r"\bwant(ed)? to die\b",
    r"\bbetter off dead\b", r"\bself[- ]?harm", r"\bhurt(ing)? myself\b", r"\bcut(ting)? myself\b",
    r"\bno reason to (live|go on)\b", r"\bdon'?t want to (be here|live|wake up)\b", r"\boverdose\b",
]


# ---------------------------------------------------------------- features for one answer
def turn_features(frames, lld, utts, sentiment, clip_seconds: float) -> dict:
    f: dict = {"clip_seconds": clip_seconds}
    if frames is not None and len(frames):
        face = _valid_face_frames(canonicalize_face(frames))
        f["face_frames"] = len(face)
        if len(face):
            for au in ("12", "06", "04", "15", "01"):
                col = f"AU{au}_r"
                if col in face:
                    f[f"AU{au}"] = float(face[col].mean())
            for au in ("04", "23"):
                col = f"AU{au}_c"
                if col in face:
                    f[f"AU{au}_rate"] = float((face[col] > 0.5).mean())
            if "gaze_yaw" in face and "gaze_pitch" in face:
                f["gaze_away"] = float(np.sqrt(face["gaze_yaw"] ** 2 + face["gaze_pitch"] ** 2).mean())
            if "facial_expression" in face:
                f["top_expression"] = str(face["facial_expression"].mode().iat[0])
    if lld is not None and len(lld):
        v = canonicalize_voice(lld)
        if "loudness" in v:
            f["loudness"] = float(v["loudness"].mean())
        if "f0" in v:
            voiced = v.loc[v["f0"] > 0, "f0"]
            if len(voiced) > 10:
                f["pitch_sd"] = float(voiced.std())
    text = " ".join(utts["text"].astype(str)) if utts is not None and len(utts) else ""
    words = re.findall(r"[a-zA-Z']+", text)
    f["transcript"] = text
    f["n_words"] = len(words)
    f["words_per_sec"] = len(words) / max(clip_seconds, 1.0)
    if utts is not None and len(utts):
        f["latency"] = float(utts["start"].min())
    if sentiment:
        f["sent_mean"] = float(np.mean(sentiment))
        f["sent_min"] = float(np.min(sentiment))
    return f


# ---------------------------------------------------------------- assessment
def crisis_hits(text: str) -> list[str]:
    t = text.lower()
    return [m.group(0) for p in CRISIS_PATTERNS for m in [re.search(p, t)] if m]


def zscores(current: dict, history: list[dict]) -> dict:
    """How unusual this answer is compared with this client's earlier answers in the session."""
    out = {}
    for k, floor in FLOORS.items():
        past = [h[k] for h in history if isinstance(h.get(k), (int, float))]
        if k not in current or len(past) < 1:
            continue
        sd = max(float(np.std(past, ddof=1)) if len(past) > 1 else 0.0, floor)
        out[k] = (current[k] - float(np.mean(past))) / sd
    return out


def _ev(z: dict, k: str) -> str:
    """Plain-language evidence line, e.g. 'Smiled less than in earlier answers (a big change)'."""
    return plain.change_sentence(k, z[k])


def _details(z: dict, keys: list[str], sent: float | None = None) -> list[str]:
    """The same evidence in technical form (shown only with 'Show technical details')."""
    out = [plain.technical_line(k, z[k]) for k in keys if k in z]
    if sent is not None:
        out.append(f"mean sentence sentiment: {sent:+.2f} (−1 … +1)")
    return out


def _rules(f: dict, z: dict) -> list[dict]:
    g = lambda k: z.get(k, 0.0)  # noqa: E731
    sent = f.get("sent_mean")
    found = []

    face_neg = [k for k in ("AU12", "AU15", "AU04", "AU01") if (g(k) <= -Z if k == "AU12" else g(k) >= Z)]
    if sent is not None and sent >= 0.3 and face_neg:
        found.append({"type": "mismatch", "label": "Possible mismatch",
                      "score": sent + sum(abs(g(k)) for k in face_neg),
                      "observation": "The client's words were positive, but their face looked less positive than in earlier answers.",
                      "evidence": [plain.tone_sentence(sent)] + [_ev(z, k) for k in face_neg],
                      "details": _details(z, face_neg, sent)})

    if g("AU12") <= -Z and ((sent is not None and sent <= -0.2) or g("sent_mean") <= -Z):
        found.append({"type": "affect_drop", "label": "Possible shift in mood",
                      "score": abs(g("AU12")) + abs(min(g("sent_mean"), 0)) + (abs(sent) if sent else 0),
                      "observation": "The client smiled less than earlier and used more negative words on this topic.",
                      "evidence": [_ev(z, "AU12")] + ([plain.tone_sentence(sent)] if sent is not None else []),
                      "details": _details(z, ["AU12", "sent_mean"], sent)})

    tension_extra = [k for k in ("AU23_rate", "loudness") if g(k) >= Z]
    if g("AU04") >= Z and (tension_extra or (f.get("sent_min", 0) <= -0.5)):
        found.append({"type": "tension", "label": "Possible tension",
                      "score": g("AU04") + sum(g(k) for k in tension_extra),
                      "observation": "The client frowned more than usual, with other signs of strain.",
                      "evidence": [_ev(z, "AU04")] + [_ev(z, k) for k in tension_extra],
                      "details": _details(z, ["AU04"] + tension_extra, f.get("sent_min"))})

    wd = [k for k, cond in (("words_per_sec", g("words_per_sec") <= -Z), ("n_words", g("n_words") <= -Z),
                            ("latency", g("latency") >= Z), ("gaze_away", g("gaze_away") >= Z),
                            ("loudness", g("loudness") <= -Z)) if cond]
    if len(wd) >= 2:
        found.append({"type": "withdrawal", "label": "Possible withdrawal",
                      "score": sum(abs(g(k)) for k in wd),
                      "observation": "The answer was shorter, slower or quieter than earlier ones; the client may be pulling back.",
                      "evidence": [_ev(z, k) for k in wd], "details": _details(z, wd)})

    if g("AU12") >= Z and g("AU06") >= 0.5 and (sent or 0) >= 0.2:
        found.append({"type": "brightening", "label": "Brightening",
                      "score": g("AU12") + g("AU06") + (sent or 0),
                      "observation": "The client smiled more genuinely and used more positive words than earlier.",
                      "evidence": [_ev(z, "AU12"), _ev(z, "AU06"), plain.tone_sentence(sent)],
                      "details": _details(z, ["AU12", "AU06"], sent)})
    return sorted(found, key=lambda r: r["score"], reverse=True)


def assess(current: dict, history: list[dict]) -> dict:
    hits = crisis_hits(current.get("transcript", ""))
    if hits:
        return {"status": "safety", "hits": hits, "z": {}, "flags": []}
    if len(history) < CALIBRATION_TURNS:
        return {"status": "calibrating", "z": {}, "flags": [],
                "note": f"Learning how this client usually looks and sounds (answer {len(history) + 1} of "
                        f"{CALIBRATION_TURNS}). Suggestions based on changes start after that."}
    z = zscores(current, history)
    flags = _rules(current, z)
    return {"status": "flag" if flags else "none", "z": z, "flags": flags}


# ---------------------------------------------------------------- wording
TEMPLATES = {
    "mismatch": ["You said that's going okay. How does it feel to say that out loud?",
                 "I'm curious what's underneath that. Is there a part of it that's harder than it sounds?"],
    "affect_drop": ["Can we stay with that for a moment? What comes up for you as you talk about it?",
                    "That seems to carry some weight. What's the hardest part of it?"],
    "tension": ["It sounds like that might be frustrating. What's been the most difficult piece?",
                "What do you notice in yourself when you think about that?"],
    "withdrawal": ["Take your time. What's coming up for you right now?",
                   "We can slow down here, or come back to it later. What would feel better?"],
    "brightening": ["What was it about that that felt good?",
                    "It sounds like that mattered to you. What made the difference?"],
    "none": ["Can you tell me a bit more about that?",
             "What was that like for you?"],
}
SAFETY_CARD = {
    "label": "⚠️ Possible risk language",
    "observation": "The client's answer may contain language about self-harm or suicide. Pause suggestions and "
                   "follow your risk-assessment and safety protocol.",
    "follow_ups": [], "source": "safety",
}

SYSTEM_PROMPT = """You are a quiet assistant supporting a licensed therapist during a live session.
You receive the therapist's last question, the client's answer (automatic transcript, may contain errors),
and facial/voice/word signals compared with THIS client's own earlier answers in the session.
Write for the therapist, never to the client.

Rules:
- Never diagnose and never state an emotion as fact. Use tentative language ("may", "possibly", "seemed").
- Only describe what the provided signals and words support. Do not invent details.
- Suggest open, non-leading, non-judgmental follow-up questions in a warm, natural voice,
  tied to what the client actually said.
- No advice, no reassurance scripts, no clinical jargon, no mention of "AU" codes or numbers.
- observation: under 30 words. follow_ups: exactly 2, each under 25 words.
- If nothing notable was detected, say so in a few words and suggest natural content-based follow-ups.
Return ONLY JSON: {"observation": "...", "follow_ups": ["...", "..."]}"""


PROVIDERS = {"claude": "Claude (Anthropic)", "openai": "GPT (OpenAI)", "gemini": "Gemini (Google)"}


def llm_provider() -> str | None:
    """Which AI writes the suggestions. LLM_PROVIDER=claude|openai|gemini forces one; otherwise the first
    one with an API key and installed package is used (Claude, then OpenAI, then Gemini)."""
    def ok(name):
        if name == "claude":
            key, mod = os.environ.get("ANTHROPIC_API_KEY"), "anthropic"
        elif name == "openai":
            key, mod = os.environ.get("OPENAI_API_KEY"), "openai"
        else:
            key, mod = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"), "google.genai"
        if not key:
            return False
        try:
            __import__(mod)
            return True
        except ImportError:
            return False
    forced = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if forced in PROVIDERS:
        return forced if ok(forced) else None
    return next((p for p in ("claude", "openai", "gemini") if ok(p)), None)


def llm_available() -> bool:
    return llm_provider() is not None


def _call_claude(prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(timeout=20.0, max_retries=1)
    msg = client.messages.create(model=os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5"), max_tokens=300,
                                 system=SYSTEM_PROMPT, messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def _call_openai(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(timeout=20.0, max_retries=1)          # reads OPENAI_API_KEY
    kwargs = dict(model=os.environ.get("OPENAI_MODEL", "gpt-5.4-mini"),
                  messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])
    try:
        resp = client.chat.completions.create(response_format={"type": "json_object"}, **kwargs)
    except Exception as e:  # a model without JSON mode: retry plainly (our parser finds the JSON)
        if "response_format" not in str(e):
            raise
        resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


def _call_gemini(prompt: str) -> str:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
                          http_options=types.HttpOptions(timeout=20_000))  # milliseconds
    resp = client.models.generate_content(
        model=os.environ.get("GEMINI_MODEL", "gemini-flash-latest"),
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.4,
                                           response_mime_type="application/json"))
    return resp.text or ""


def _llm_prompt(question: str, current: dict, result: dict, recent: list[dict]) -> str:
    if result["status"] == "flag":
        top = result["flags"][0]
        signals = f"Detected: {top['label']}. Evidence: " + "; ".join(top["evidence"])
    elif result["status"] == "calibrating":
        signals = "Still learning this client's usual expressions; no comparison available yet."
    else:
        signals = "Nothing notably different from this client's earlier answers."
    earlier = "\n".join(f"- Q: {r.get('question') or '(not entered)'} | A: {r.get('transcript', '')[:200]}"
                        for r in recent[-3:]) or "(none)"
    return (f"Earlier in this session:\n{earlier}\n\n"
            f"Therapist's question: {question or '(not entered)'}\n"
            f"Client's answer: {current.get('transcript') or '(no speech detected)'}\n"
            f"Signals: {signals}")


def _parse(text: str) -> dict | None:
    try:
        obj = json.loads(text[text.index("{"): text.rindex("}") + 1])
        ups = [str(u) for u in obj.get("follow_ups", [])][:2]
        return {"observation": str(obj.get("observation", "")).strip(), "follow_ups": ups} if ups else None
    except (ValueError, json.JSONDecodeError):
        return None


def suggest(question: str, current: dict, result: dict, recent: list[dict], use_llm: bool = True) -> dict:
    """Returns {label, observation, follow_ups, evidence, source}."""
    if result["status"] == "safety":
        return dict(SAFETY_CARD, evidence=[f'Phrase heard: “{h}”' for h in result["hits"]])
    top = result["flags"][0] if result["flags"] else None
    card = {"label": top["label"] if top else
            ("Getting to know this client" if result["status"] == "calibrating" else "Nothing stood out"),
            "observation": top["observation"] if top else result.get("note", "This answer looked and sounded like the client's earlier answers."),
            "follow_ups": TEMPLATES[top["type"] if top else "none"],
            "evidence": top["evidence"] if top else [], "details": top.get("details", []) if top else [],
            "source": "template", "type": top["type"] if top else result["status"]}
    provider = llm_provider() if use_llm else None
    if provider:
        try:
            call = {"claude": _call_claude, "openai": _call_openai, "gemini": _call_gemini}[provider]
            parsed = _parse(call(_llm_prompt(question, current, result, recent)))
            if parsed:
                card.update(parsed, source="llm", provider=provider)
            else:
                card["llm_error"] = "AI reply was not in the expected format"
        except Exception as e:  # network, key, quota, model name...: keep the template card
            card["llm_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return card
