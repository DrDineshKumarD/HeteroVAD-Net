"""Bytes per frame of every ShanghaiTech / UCF-Crime / XD-Violence video as distributed, and of ShanghaiTech after C1."""
import os
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE.parents[1] / "three/data/metadata/metadata_all.csv", dtype={"video_id": str})
df = df[df.dataset_name.isin(["shanghaitech", "ucfcrime", "xdviolence"])]
def size(r):
    if r.input_type == "frame_folder":
        return sum(e.stat().st_size for e in os.scandir(r.source_path) if e.is_file())
    return os.path.getsize(r.source_path)
t = df[["dataset_name", "split", "video_id", "video_label", "num_frames"]].copy()
t["bytes_per_frame"] = [size(r) / r.num_frames for r in df.itertuples()]
c = pd.read_csv(HERE.parent / "results/convert_c1.csv", dtype={"video_id": str})
t = t.merge(c[["video_id", "bytes_per_frame"]].rename(columns={"bytes_per_frame": "after_c1"}), on="video_id", how="left")
t.loc[t.dataset_name != "shanghaitech", "after_c1"] = float("nan")
t.to_csv(HERE / "bytes_per_frame.csv", index=False)
print(len(t), "videos written")
