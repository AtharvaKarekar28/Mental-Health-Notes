"""Extract face, voice and words from an uploaded video. Used by the app.

Heavy libraries are imported inside functions so the rest of the project works without them.
"""
from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import pandas as pd


def _run(cmd: list[str]):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stdout


def video_duration(path: Path) -> float:
    out = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)])
    return float(json.loads(out)["format"]["duration"])


def prepare_media(video: Path, out_dir: Path, fps: int = 5, height: int = 480) -> tuple[Path, Path]:
    """Makes (1) a small low-fps copy of the video for fast face analysis and (2) a 16 kHz mono wav."""
    out_dir.mkdir(parents=True, exist_ok=True)
    small = out_dir / "video_small.mp4"
    wav = out_dir / "audio.wav"
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-an",
          "-vf", f"fps={fps},scale=-2:{height}", str(small)])
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(wav)])
    return small, wav


# ---------------------------------------------------------------- face
ROOT = Path(__file__).resolve().parents[1]
FACE_ENV = ROOT / ".venv-face" / "bin" / "python"


def libreface_python() -> Path:
    """LibreFace lives in its own environment (.venv-face) because it pins old package versions."""
    env = os.environ.get("LIBREFACE_PYTHON")
    if env:
        return Path(env)
    if FACE_ENV.exists():
        return FACE_ENV
    raise RuntimeError("LibreFace environment not found. In the terminal run:  bash scripts/setup_face_env.sh")


def run_libreface(video_small: Path, out_dir: Path, fps: int) -> pd.DataFrame:
    """Per-frame facial action units with LibreFace. Adds a 'timestamp' column in seconds."""
    csv = out_dir / "libreface.csv"
    _run([str(libreface_python()), str(ROOT / "scripts" / "libreface_runner.py"),
          "--video", str(Path(video_small).resolve()), "--out", str(csv.resolve()),
          "--tmp", str((out_dir / "libreface_tmp").resolve()),
          "--weights", str(ROOT / "weights_libreface")])
    return add_face_timestamps(pd.read_csv(csv), fps)


def add_face_timestamps(df: pd.DataFrame, fps: int) -> pd.DataFrame:
    df.columns = [str(c).strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}
    # frame_idx / fps is exact (we resampled the video to `fps`). Note: LibreFace's
    # "frame_time_in_ms" column actually holds seconds, so it is only a fallback.
    if "frame_idx" in low:
        df["timestamp"] = df[low["frame_idx"]] / fps
    elif "frame_time_in_ms" in low:
        df["timestamp"] = df[low["frame_time_in_ms"]]
    else:
        df["timestamp"] = [i / fps for i in range(len(df))]
    return df


class LibreFaceWorker:
    """Keeps one LibreFace process open (live sessions), so each answer skips the slow start-up.
    Falls back to the one-shot runner if the worker can't start."""

    def __init__(self, start_timeout: float = 180, job_timeout: float = 300):
        self.start_timeout, self.job_timeout = start_timeout, job_timeout
        self.proc, self.lines = None, None
        self.log_path = ROOT / "tmp" / "libreface_worker.log"
        import threading
        self.lock = threading.Lock()  # one job at a time (the app may serve several therapists)

    def _start(self):
        import queue
        import threading
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [str(libreface_python()), "-u", str(ROOT / "scripts" / "libreface_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(self.log_path, "ab"),
            text=True, cwd=str(ROOT))
        self.lines = queue.Queue()

        def pump(stream, q):
            for line in stream:
                q.put(line)
            q.put(None)  # process ended
        threading.Thread(target=pump, args=(self.proc.stdout, self.lines), daemon=True).start()
        msg = self._read(self.start_timeout)
        if not msg.get("ready"):
            raise RuntimeError(f"LibreFace worker failed to start: {msg}")

    def _read(self, timeout: float) -> dict:
        import queue
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError(f"LibreFace worker timed out (see {self.log_path})")
        if line is None:
            raise RuntimeError(f"LibreFace worker stopped (see {self.log_path})")
        return json.loads(line)

    def warm(self):
        """Start the process ahead of the first job (called in a background thread)."""
        try:
            with self.lock:
                if not self.alive():
                    self._start()
        except Exception:
            pass  # the first real job will retry and report the error
        finally:
            self.warming = False

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def run(self, video_small: Path, out_dir: Path, fps: int) -> pd.DataFrame:
        with self.lock:
            return self._run_job(video_small, out_dir, fps)

    def _run_job(self, video_small: Path, out_dir: Path, fps: int) -> pd.DataFrame:
        if not self.alive():
            self._start()
        csv = (out_dir / "libreface.csv").resolve()
        job = {"video": str(Path(video_small).resolve()), "out": str(csv),
               "tmp": str((out_dir / "libreface_tmp").resolve()), "weights": str(ROOT / "weights_libreface")}
        self.proc.stdin.write(json.dumps(job) + "\n")
        self.proc.stdin.flush()
        res = self._read(self.job_timeout)
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "LibreFace failed"))
        return add_face_timestamps(pd.read_csv(csv), fps)

    def close(self):
        if self.alive():
            self.proc.stdin.close()
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# ---------------------------------------------------------------- voice
def run_opensmile(wav: Path) -> pd.DataFrame:
    """eGeMAPS low-level descriptors (~100 frames per second) with a 'timestamp' column in seconds."""
    import opensmile

    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
    df = smile.process_file(str(wav))
    starts = df.index.get_level_values("start")
    df = df.reset_index(drop=True)
    df["timestamp"] = starts.total_seconds()
    return df


# ---------------------------------------------------------------- words
@lru_cache(maxsize=2)
def _whisper_model(model_size: str):
    """Loaded once per size and reused (loading takes seconds; matters for live sessions)."""
    from faster_whisper import WhisperModel
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def run_whisper(wav: Path, model_size: str = "base") -> pd.DataFrame:
    """Transcript as utterances (start, end, text). Uses voice-activity detection and drops
    low-confidence segments, which cuts down Whisper 'hallucinating' text during silence."""
    model = _whisper_model(model_size)
    segments, _info = model.transcribe(str(wav), vad_filter=True, beam_size=1, language="en")
    rows = []
    for s in segments:
        if s.no_speech_prob > 0.6 or s.avg_logprob < -1.0 or not s.text.strip():
            continue
        rows.append({"start": s.start, "end": s.end, "text": s.text.strip()})
    return pd.DataFrame(rows, columns=["start", "end", "text"])
