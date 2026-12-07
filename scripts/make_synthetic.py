"""Create FAKE participants in the E-DAIC folder layout so the whole pipeline runs before real data arrives.

Results on this data mean nothing. It only proves the code works end to end.
Higher PHQ-8 participants are given slightly less smiling, more brow lowering, flatter voice
and more negative / first-person language, plus lots of noise.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

POS = ["it was a good week", "i enjoy going for walks", "work has been fine", "i feel better lately",
       "my friends are great", "we had fun at the game", "i am glad i came"]
NEG = ["i feel tired all the time", "i never sleep well", "nothing really helps", "i feel lonely",
       "i am always stressed", "i hate how hard everything is", "i feel empty and hopeless"]
NEU = ["i live in the city", "i work at a store", "i moved here two years ago", "we talked about school",
       "i usually cook at home", "the weather was cold", "i have a brother"]


def make_participant(pid: int, phq: int, root: Path, rng: np.random.Generator, seconds=60):
    sev = phq / 24 + rng.normal(0, 0.25)  # noisy severity signal
    folder = root / f"{pid}_P"
    (folder / "features").mkdir(parents=True, exist_ok=True)

    # Face: OpenFace-style columns (with the leading spaces real OpenFace files have)
    n = seconds * 30
    t = np.arange(n) / 30
    face = {"frame": np.arange(1, n + 1), " timestamp": t,
            " confidence": rng.uniform(0.85, 0.99, n), " success": (rng.random(n) > 0.03).astype(int)}
    au_bias = {12: -1.2 * sev, 6: -0.8 * sev, 4: 0.9 * sev, 15: 0.6 * sev, 1: 0.4 * sev}
    for au in sorted(set(config.AU_INTENSITY) | set(config.AU_PRESENCE)):
        base = 0.6 + au_bias.get(au, 0)
        wave = np.clip(base + 0.5 * np.sin(t / rng.uniform(3, 9)) + rng.normal(0, 0.4, n), 0, 5)
        face[f" AU{au:02d}_r"] = wave
        face[f" AU{au:02d}_c"] = (wave > 1.0).astype(float)
    pd.DataFrame(face).to_csv(folder / "features" / f"{pid}_OpenFace2.1.0_Pose_gaze_AUs.csv", index=False)

    # Voice: openSMILE eGeMAPS LLD style (';' separated, 100 frames/sec)
    m = seconds * 100
    tv = np.arange(m) / 100
    voiced = rng.random(m) > 0.4
    f0_var = max(3.5 - 2.0 * sev, 0.5)
    voice = pd.DataFrame({
        "name": "'unknown'", "frameTime": tv,
        "Loudness_sma3": np.clip(1.0 - 0.3 * sev + rng.normal(0, 0.35 - 0.1 * sev, m), 0, None),
        "alphaRatio_sma3": rng.normal(-12 - 2 * sev, 3, m),
        "hammarbergIndex_sma3": rng.normal(20 + 3 * sev, 4, m),
        "spectralFlux_sma3": np.abs(rng.normal(0.4 - 0.1 * sev, 0.2, m)),
        "F0semitoneFrom27.5Hz_sma3nz": np.where(voiced, rng.normal(30, f0_var, m), 0),
        "jitterLocal_sma3nz": np.where(voiced, np.abs(rng.normal(0.02 + 0.01 * sev, 0.01, m)), 0),
        "shimmerLocaldB_sma3nz": np.where(voiced, np.abs(rng.normal(1.0 + 0.3 * sev, 0.3, m)), 0),
        "HNRdBACF_sma3nz": np.where(voiced, rng.normal(8 - 2 * sev, 2, m), 0),
    })
    voice.to_csv(folder / "features" / f"{pid}_OpenSMILE2.3.0_egemaps.csv", sep=";", index=False)

    # Transcript
    rows, cur = [], 1.0
    p_neg = float(np.clip(0.15 + 0.5 * sev, 0.05, 0.9))
    for _ in range(12):
        r = rng.random()
        pool = NEG if r < p_neg else (POS if r < p_neg + (1 - p_neg) / 2 else NEU)
        text = pool[rng.integers(len(pool))]
        dur = rng.uniform(2, 5)
        rows.append({"Start_Time": round(cur, 2), "End_Time": round(cur + dur, 2), "Text": text,
                     "Confidence": 0.9})
        cur += dur + rng.uniform(0.5, 2)
    pd.DataFrame(rows).to_csv(folder / f"{pid}_Transcript.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    root = Path(a.out)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / "README_SYNTHETIC.txt").write_text("FAKE DATA for pipeline testing only. Not E-DAIC. Results are meaningless.\n")

    ids = np.arange(300, 300 + a.n)
    phq = np.clip(rng.gamma(2.5, 3.5, a.n).round().astype(int), 0, 24)
    split = rng.choice(["train", "dev", "test"], size=a.n, p=[0.6, 0.2, 0.2])
    for pid, score in zip(ids, phq):
        make_participant(int(pid), int(score), root, rng)
    lab = pd.DataFrame({"Participant_ID": ids, "PHQ_Score": phq, "PHQ_Binary": (phq >= config.PHQ_CUTOFF).astype(int)})
    for s in ("train", "dev", "test"):
        lab[split == s].to_csv(root / "labels" / f"{s}_split.csv", index=False)
    print(f"Wrote {a.n} synthetic participants to {root} ({(phq >= config.PHQ_CUTOFF).mean():.0%} PHQ-8 >= 10)")


if __name__ == "__main__":
    main()
