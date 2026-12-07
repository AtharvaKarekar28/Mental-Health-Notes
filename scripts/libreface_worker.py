"""Long-running LibreFace process for live sessions (runs in .venv-face).

Importing torch/mediapipe/LibreFace takes several seconds, so live mode keeps this process open and
sends it one job per answer. Protocol: one JSON object per line on stdin
  {"video": "...", "out": "...", "tmp": "...", "weights": "..."}
and one JSON line back on stdout: {"ok": true, "out": "..."} or {"ok": false, "error": "..."}.
Any other output from LibreFace goes to stderr so it can't break the protocol.
"""
import contextlib
import json
import sys
import traceback
from pathlib import Path

_real_stdout = sys.stdout
sys.stdout = sys.stderr  # LibreFace prints progress; keep stdout for our replies only

import libreface  # noqa: E402
import pandas as pd  # noqa: E402


def reply(obj):
    _real_stdout.write(json.dumps(obj) + "\n")
    _real_stdout.flush()


reply({"ready": True})
for line in sys.stdin:
    if not line.strip():
        continue
    try:
        job = json.loads(line)
        with contextlib.redirect_stdout(sys.stderr):
            res = libreface.get_facial_attributes(
                job["video"], output_save_path=job["out"], temp_dir=job["tmp"],
                weights_download_dir=str(Path(job["weights"]).resolve()), device="cpu")
        if isinstance(res, pd.DataFrame) and not Path(job["out"]).exists():
            res.to_csv(job["out"], index=False)
        reply({"ok": True, "out": job["out"]})
    except Exception as e:  # report and keep serving
        traceback.print_exc()
        reply({"ok": False, "error": f"{type(e).__name__}: {e}"})
