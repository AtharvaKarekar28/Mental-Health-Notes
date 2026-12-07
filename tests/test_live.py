"""Live engine: baseline, rules, safety and suggestion wording. Run with `pytest -q`."""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import live  # noqa: E402

BASE = {"AU12": 0.8, "AU06": 0.6, "AU04": 0.3, "AU15": 0.2, "AU01": 0.3, "AU23_rate": 0.1, "loudness": 0.4,
        "words_per_sec": 2.2, "n_words": 40, "latency": 1.0, "gaze_away": 10.0, "sent_mean": 0.1,
        "transcript": "it was an ordinary week"}


def history(n=3):
    rng = np.random.default_rng(0)
    return [{k: (v + rng.normal(0, 0.02) if isinstance(v, float) else v) for k, v in BASE.items()} for _ in range(n)]


def test_calibrating_then_flags():
    assert live.assess(dict(BASE), history(1))["status"] == "calibrating"
    assert live.assess(dict(BASE), history(3))["status"] == "none"


def test_mismatch():
    cur = dict(BASE, sent_mean=0.7, AU12=0.2, AU15=0.6, transcript="work is great honestly")
    r = live.assess(cur, history())
    assert r["status"] == "flag" and r["flags"][0]["type"] == "mismatch"


def test_affect_drop_and_brightening():
    drop = live.assess(dict(BASE, AU12=0.2, sent_mean=-0.6), history())
    assert drop["flags"][0]["type"] == "affect_drop"
    bright = live.assess(dict(BASE, AU12=1.6, AU06=1.2, sent_mean=0.6), history())
    assert bright["flags"][0]["type"] == "brightening"


def test_withdrawal_needs_two_signals():
    one = live.assess(dict(BASE, latency=4.0), history())
    assert all(f["type"] != "withdrawal" for f in one["flags"])
    two = live.assess(dict(BASE, latency=4.0, n_words=8, words_per_sec=0.8), history())
    assert two["flags"][0]["type"] == "withdrawal"


def test_safety_overrides_everything():
    r = live.assess(dict(BASE, transcript="sometimes I feel I'd be better off dead"), history(0))
    assert r["status"] == "safety"
    card = live.suggest("How are you?", {}, r, [], use_llm=True)
    assert card["source"] == "safety" and card["follow_ups"] == []


def test_template_without_key(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    r = live.assess(dict(BASE, AU12=0.2, sent_mean=-0.6), history())
    card = live.suggest("How is work?", dict(BASE), r, [])
    assert card["source"] == "template" and len(card["follow_ups"]) == 2


def _fake_anthropic(reply_text=None, raise_exc=None):
    mod = types.ModuleType("anthropic")

    class Messages:
        def create(self, **kw):
            assert "never state an emotion as fact" in kw["system"]
            assert "Client's answer" in kw["messages"][0]["content"]
            if raise_exc:
                raise raise_exc
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=reply_text)])

    class Anthropic:
        def __init__(self, **kw):
            self.messages = Messages()
    mod.Anthropic = Anthropic
    return mod


def test_llm_path_and_fallback(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    r = live.assess(dict(BASE, AU12=0.2, sent_mean=-0.6), history())
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic(
        'Sure: {"observation": "Seemed to dip when talking about work.", "follow_ups": ["What part of work weighs most?", "What was today like?"]}'))
    card = live.suggest("How is work?", dict(BASE), r, [])
    assert card["source"] == "llm" and card["follow_ups"][0].startswith("What part")
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic(raise_exc=RuntimeError("network down")))
    card = live.suggest("How is work?", dict(BASE), r, [])
    assert card["source"] == "template" and "network down" in card["llm_error"]


def test_turn_features_from_libreface_style_frames():
    n = 20
    frames = pd.DataFrame({"frame_idx": range(n), "timestamp": np.arange(n) / 5, "au_12_intensity": 1.0, "au_12": 1,
                           "au_4": 0, "au_23": 1, "gaze_yaw": 3.0, "gaze_pitch": 4.0, "facial_expression": "Happiness"})
    utts = pd.DataFrame({"start": [1.5], "end": [4.0], "text": ["I had a good day at work"]})
    f = live.turn_features(frames, None, utts, [0.8], clip_seconds=5)
    assert f["AU12"] == 1.0 and f["AU23_rate"] == 1.0 and f["gaze_away"] == 5.0
    assert f["latency"] == 1.5 and f["n_words"] == 7 and f["top_expression"] == "Happiness"


def _fake_genai(monkeypatch, reply_text=None, raise_exc=None):
    google = types.ModuleType("google")
    genai = types.ModuleType("google.genai")
    gtypes = types.ModuleType("google.genai.types")
    gtypes.HttpOptions = lambda **kw: kw
    gtypes.GenerateContentConfig = lambda **kw: kw

    class Models:
        def generate_content(self, model, contents, config):
            assert "never state an emotion as fact" in config["system_instruction"]
            assert config["response_mime_type"] == "application/json" and "Client's answer" in contents
            if raise_exc:
                raise raise_exc
            return types.SimpleNamespace(text=reply_text)

    class Client:
        def __init__(self, api_key=None, http_options=None):
            assert api_key == "g-test"
            self.models = Models()
    genai.Client, genai.types = Client, gtypes
    google.genai = genai
    for name, mod in (("google", google), ("google.genai", genai), ("google.genai.types", gtypes)):
        monkeypatch.setitem(sys.modules, name, mod)


def test_gemini_provider(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    _fake_genai(monkeypatch, '{"observation": "Seemed flatter on this topic.", "follow_ups": ["What is that like?", "Say more?"]}')
    assert live.llm_provider() == "gemini"
    r = live.assess(dict(BASE, AU12=0.2, sent_mean=-0.6), history())
    card = live.suggest("How is work?", dict(BASE), r, [])
    assert card["source"] == "llm" and card["provider"] == "gemini" and len(card["follow_ups"]) == 2
    _fake_genai(monkeypatch, raise_exc=RuntimeError("429 quota exceeded"))
    card = live.suggest("How is work?", dict(BASE), r, [])
    assert card["source"] == "template" and "429" in card["llm_error"]


def test_provider_choice(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-test")
    monkeypatch.setitem(sys.modules, "anthropic", _fake_anthropic("{}"))
    _fake_genai(monkeypatch, "{}")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert live.llm_provider() == "claude"          # both keys: Claude first
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert live.llm_provider() == "gemini"          # forced
    monkeypatch.delenv("GEMINI_API_KEY")
    assert live.llm_provider() is None              # forced but no key -> templates


def _fake_openai(monkeypatch, reply_text=None, reject_json_mode=False, raise_exc=None):
    mod = types.ModuleType("openai")
    calls = []

    class Completions:
        def create(self, **kw):
            calls.append(kw)
            assert kw["messages"][0]["role"] == "system" and "never state an emotion as fact" in kw["messages"][0]["content"]
            if raise_exc:
                raise raise_exc
            if reject_json_mode and "response_format" in kw:
                raise ValueError("Unsupported parameter: 'response_format'")
            msg = types.SimpleNamespace(content=reply_text)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    class OpenAI:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=Completions())
    mod.OpenAI = OpenAI
    monkeypatch.setitem(sys.modules, "openai", mod)
    return calls


def test_openai_provider(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    _fake_genai(monkeypatch, "{}")
    reply = '{"observation": "Seemed quieter here.", "follow_ups": ["What is on your mind?", "Want to go on?"]}'
    calls = _fake_openai(monkeypatch, reply)
    assert live.llm_provider() == "openai"           # OpenAI comes before Gemini
    r = live.assess(dict(BASE, AU12=0.2, sent_mean=-0.6), history())
    card = live.suggest("How is work?", dict(BASE), r, [])
    assert card["source"] == "llm" and card["provider"] == "openai" and calls[0]["response_format"]["type"] == "json_object"
    calls = _fake_openai(monkeypatch, reply, reject_json_mode=True)    # model without JSON mode -> retried plainly
    assert live.suggest("q", dict(BASE), r, [])["source"] == "llm" and len(calls) == 2
    _fake_openai(monkeypatch, raise_exc=RuntimeError("429 insufficient_quota"))
    card = live.suggest("q", dict(BASE), r, [])
    assert card["source"] == "template" and "insufficient_quota" in card["llm_error"]
