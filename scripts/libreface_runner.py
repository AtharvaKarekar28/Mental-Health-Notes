"""Runs LibreFace on one video and writes a CSV. Executed with the separate LibreFace environment
(.venv-face), because LibreFace pins old package versions that clash with the main app.

  .venv-face/bin/python scripts/libreface_runner.py --video in.mp4 --out aus.csv
"""
import argparse
from pathlib import Path

import libreface
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", default="tmp/libreface_tmp")
    ap.add_argument("--weights", default="weights_libreface")
    a = ap.parse_args()
    res = libreface.get_facial_attributes(
        a.video,
        output_save_path=a.out,
        temp_dir=a.tmp,
        weights_download_dir=str(Path(a.weights).resolve()),
        device="cpu",
    )
    if isinstance(res, pd.DataFrame) and not Path(a.out).exists():
        res.to_csv(a.out, index=False)
    print(f"LibreFace wrote {a.out}")


if __name__ == "__main__":
    main()
