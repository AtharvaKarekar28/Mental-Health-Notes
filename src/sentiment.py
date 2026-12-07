"""Sentence sentiment as one number in [-1, 1] (positive prob - negative prob).

backend="roberta": cardiffnlp/twitter-roberta-base-sentiment-latest (needs transformers + torch).
backend="lexicon": tiny word-list fallback, only for quick tests. Train and app MUST use the same backend.
"""
from __future__ import annotations

import re
from functools import lru_cache

from . import config

_POS = set("good great happy love enjoy fine better best glad nice fun excited proud hopeful calm relaxed grateful".split())
_NEG = set("bad sad tired hate awful worse worst lonely angry anxious stressed hopeless worried "
           "exhausted depressed upset hurt empty scared difficult hard".split())


def _lexicon(texts):
    out = []
    for t in texts:
        w = re.findall(r"[a-z']+", str(t).lower())
        p, n = sum(x in _POS for x in w), sum(x in _NEG for x in w)
        out.append((p - n) / max(p + n, 1))
    return out


@lru_cache(maxsize=1)
def _roberta():
    from transformers import pipeline
    return pipeline("sentiment-analysis", model=config.SENTIMENT_MODEL, top_k=None, truncation=True)


def score(texts, backend: str = "roberta") -> list[float]:
    texts = [str(t) for t in texts]
    if not texts:
        return []
    if backend == "lexicon":
        return _lexicon(texts)
    clf = _roberta()
    out = []
    for res in clf(texts, batch_size=16):
        probs = {r["label"].lower(): r["score"] for r in res}
        out.append(probs.get("positive", 0.0) - probs.get("negative", 0.0))
    return out
