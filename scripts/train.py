"""Compare face / voice / text / all-combined for flagging PHQ-8 >= 10, then save a model for the app.

  python scripts/train.py --features data/processed/features.csv

Outputs:
  results/metrics.csv          cross-validated + held-out test scores per modality and model
  results/modality_auc.png     bar chart of ROC AUC by modality
  results/top_features.csv     what drives the combined model (standardised logistic regression weights)
  models/model.joblib          combined model + feature list, loaded by the app
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.features import columns_for  # noqa: E402

MODALITIES = ["face", "voice", "text", "all"]


def models():
    return {
        "baseline (always majority)": DummyClassifier(strategy="most_frequent"),
        "logistic regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                             LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000)),
        "random forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                              class_weight="balanced", random_state=0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--model-out", default="models/model.joblib")
    a = ap.parse_args()

    df = pd.read_csv(a.features)
    df["y"] = (df["phq8"] >= config.PHQ_CUTOFF).astype(int)
    has_test = "split" in df and (df["split"] == "test").any()
    dev = df[df["split"] != "test"] if has_test else df
    test = df[df["split"] == "test"] if has_test else None
    print(f"{len(df)} participants | {df['y'].mean():.0%} PHQ-8 >= {config.PHQ_CUTOFF} | "
          f"train/dev={len(dev)} test={len(test) if has_test else 0}")

    n_splits = int(min(5, dev["y"].value_counts().min()))
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=5, random_state=0)
    rows = []
    for mod in MODALITIES:
        cols = columns_for(mod, df.columns)
        if not cols:
            print(f"  skipping {mod}: no features")
            continue
        for name, model in models().items():
            cvres = cross_validate(model, dev[cols], dev["y"], cv=cv,
                                   scoring={"auc": "roc_auc", "bal_acc": "balanced_accuracy", "f1": "f1"})
            row = {"modality": mod, "model": name, "n_features": len(cols),
                   "cv_auc": cvres["test_auc"].mean(), "cv_auc_sd": cvres["test_auc"].std(),
                   "cv_bal_acc": cvres["test_bal_acc"].mean(), "cv_f1": cvres["test_f1"].mean()}
            if has_test and test["y"].nunique() == 2:
                fitted = model.fit(dev[cols], dev["y"])
                p = fitted.predict_proba(test[cols])[:, 1]
                row.update({"test_auc": roc_auc_score(test["y"], p),
                            "test_bal_acc": balanced_accuracy_score(test["y"], p >= 0.5),
                            "test_f1": f1_score(test["y"], p >= 0.5)})
            rows.append(row)
            print(f"  {mod:5s} | {name:27s} | CV AUC {row['cv_auc']:.2f} ± {row['cv_auc_sd']:.2f}"
                  + (f" | test AUC {row['test_auc']:.2f}" if "test_auc" in row else ""))

    res_dir = Path(a.results)
    res_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(res_dir / "metrics.csv", index=False)

    # Chart: AUC by modality (logistic regression vs random forest), 0.5 = chance
    fig, ax = plt.subplots(figsize=(7, 4))
    piv = metrics[metrics["model"] != "baseline (always majority)"].pivot(index="modality", columns="model", values="cv_auc")
    piv = piv.reindex([m for m in MODALITIES if m in piv.index])
    piv.plot.bar(ax=ax, rot=0, color=["#4C72B0", "#55A868"])
    ax.axhline(0.5, color="grey", ls="--", lw=1, label="chance")
    ax.set_ylim(0.3, 1.0)
    ax.set_ylabel("Cross-validated ROC AUC")
    ax.set_title(f"Flagging PHQ-8 ≥ {config.PHQ_CUTOFF}: which signal helps most?")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(res_dir / "modality_auc.png", dpi=150)

    # Final interpretable model on all modalities
    cols = columns_for("all", df.columns)
    final = models()["logistic regression"].fit(dev[cols], dev["y"])
    coefs = final[-1].coef_[0]
    top = (pd.DataFrame({"feature": cols, "weight": coefs})
           .assign(abs_weight=lambda d: d["weight"].abs())
           .sort_values("abs_weight", ascending=False).drop(columns="abs_weight"))
    top["direction"] = np.where(top["weight"] > 0, "higher -> more likely PHQ-8 >= 10", "higher -> less likely")
    top.to_csv(res_dir / "top_features.csv", index=False)
    print("\nTop 8 features in combined model:\n" + top.head(8).to_string(index=False))

    meta_path = Path(a.features).with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    Path(a.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": cols, "cutoff": config.PHQ_CUTOFF,
                 "train_features": dev[cols].reset_index(drop=True),
                 "sentiment_backend": meta.get("sentiment_backend", "unknown"),
                 "source": meta.get("source", a.features)}, a.model_out)
    print(f"\nSaved metrics -> {res_dir}/ and model -> {a.model_out}")


if __name__ == "__main__":
    main()
