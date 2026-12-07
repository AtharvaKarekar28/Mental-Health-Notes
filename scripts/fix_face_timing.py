"""One-off patch: correct LibreFace timestamps and chart scales. Safe to run more than once."""
from pathlib import Path

PATCHES = {
    "src/extract.py": [(
        '''    if "frame_time_in_ms" in low:
        df["timestamp"] = df[low["frame_time_in_ms"]] / 1000.0
    elif "frame_idx" in low:
        df["timestamp"] = df[low["frame_idx"]] / fps''',
        '''    # frame_idx / fps is exact (we resampled the video to `fps`). Note: LibreFace's
    # "frame_time_in_ms" column actually holds seconds, so it is only a fallback.
    if "frame_idx" in low:
        df["timestamp"] = df[low["frame_idx"]] / fps
    elif "frame_time_in_ms" in low:
        df["timestamp"] = df[low["frame_time_in_ms"]]''',
    )],
    "src/pipeline.py": [(
        '''    frames, lld, utts = read("face_frames.csv"), read("voice_lld.csv"), read("utterances.csv")''',
        '''    frames, lld, utts = read("face_frames.csv"), read("voice_lld.csv"), read("utterances.csv")
    if frames is not None and "frame_idx" in frames:  # rebuild timing (fixes sessions analysed before the fix)
        frames["timestamp"] = frames["frame_idx"] / meta.get("settings", {}).get("fps", 5)''',
    )],
    "app.py": [(
        '''        fig.update_layout(height=720, legend=dict(orientation="h", y=-0.08))''',
        '''        fig.update_layout(height=720, legend=dict(orientation="h", y=-0.08))
        fig.update_yaxes(range=[0, 5], title_text="intensity", row=1, col=1)
        fig.update_yaxes(rangemode="tozero", row=2, col=1)
        fig.update_yaxes(range=[-1.05, 1.05], row=3, col=1)''',
    )],
}

for file, edits in PATCHES.items():
    p = Path(file)
    text = p.read_text()
    for old, new in edits:
        if new in text:
            print(f"{file}: already patched")
        elif old in text:
            text = text.replace(old, new, 1)
            print(f"{file}: patched")
        else:
            print(f"{file}: !! expected code not found, nothing changed")
    p.write_text(text)
