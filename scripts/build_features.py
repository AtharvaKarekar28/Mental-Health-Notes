"""Build one row of features per participant from an E-DAIC-style folder.

  python scripts/build_features.py --root data/edaic --out data/processed/features.csv
  python scripts/build_features.py --root data/synthetic --out data/processed/features_synthetic.csv --sentiment lexicon
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import edaic, sentiment  # noqa: E402
from src.features import session_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sentiment", choices=["roberta", "lexicon", "none"], default="roberta",
                    help="Must match what the app uses (the app uses roberta).")
    a = ap.parse_args()

    root = Path(a.root)
    labels = edaic.load_labels(root).set_index("id")
    people = edaic.participants(root)
    rows = []
    for i, (pid, folder) in enumerate(people.items(), 1):
        if pid not in labels.index:
            continue
        face, voice, utts = edaic.load_session(folder)
        sent = None
        if a.sentiment != "none" and utts is not None and len(utts):
            sent = sentiment.score(utts["text"].tolist(), backend=a.sentiment)
        feats = session_features(face, voice, utts, sent)
        feats.update({"id": pid, "phq8": labels.loc[pid, "phq8"], "split": labels.loc[pid, "split"]})
        rows.append(feats)
        print(f"[{i}/{len(people)}] participant {pid}: {len(feats) - 3} features")

    df = pd.DataFrame(rows)
    df = df[["id", "phq8", "split"] + [c for c in df.columns if c not in ("id", "phq8", "split")]]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps({"sentiment_backend": a.sentiment, "source": str(root)}, indent=2))
    print(f"Saved {len(df)} participants x {df.shape[1] - 3} features -> {out}")


if __name__ == "__main__":
    main()
