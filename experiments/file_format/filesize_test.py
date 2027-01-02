"""Step 1. Score every test video ONLY by bytes per frame on disk (no pixels, no model) and measure ROC AUC.
UCF-Crime and XD-Violence are controls."""
import json, os
from collections import Counter
from pathlib import Path
import cv2, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

R8 = Path(__file__).resolve().parents[2] / "runs" / "three"
df = pd.read_csv(R8 / "data/metadata/metadata_all.csv", dtype={"video_id": str})

def size_of(r):
    p = r.source_path
    if r.input_type == "frame_folder":
        return sum(e.stat().st_size for e in os.scandir(p) if e.is_file())
    return os.path.getsize(p)

def props(r):
    if r.input_type == "frame_folder":
        first = sorted(e.path for e in os.scandir(r.source_path) if e.is_file())[0]
        h, w = cv2.imread(first).shape[:2]
        return Path(first).suffix.lower(), f"{w}x{h}", 0.0
    c = cv2.VideoCapture(r.source_path)
    four = int(c.get(cv2.CAP_PROP_FOURCC))
    out = (Path(r.source_path).suffix.lower() + " " + "".join(chr((four >> 8 * i) & 255) for i in range(4)),
           f"{int(c.get(3))}x{int(c.get(4))}", round(c.get(cv2.CAP_PROP_FPS), 2))
    c.release()
    return out

result = {}
for name in ["shanghaitech", "ucfcrime", "xdviolence"]:
    for split in ["test", "train"]:
        d = df[(df.dataset_name == name) & (df.split == split)].copy()
        d["bpf"] = [size_of(r) / r.num_frames for r in d.itertuples()]
        y = d.video_label.values
        out = {"videos": int(len(d)), "abnormal": int(y.sum()), "video_auc": 100 * roc_auc_score(y, d.bpf),
               "median_kB_per_frame_normal": float(d.bpf[y == 0].median() / 1000),
               "median_kB_per_frame_abnormal": float(d.bpf[y == 1].median() / 1000),
               "range_normal_kB": [float(d.bpf[y == 0].min() / 1000), float(d.bpf[y == 0].max() / 1000)],
               "range_abnormal_kB": [float(d.bpf[y == 1].min() / 1000), float(d.bpf[y == 1].max() / 1000)]}
        if name == "shanghaitech":
            seen = Counter((int(r.video_label),) + props(r) for r in d.itertuples())
            out["formats"] = {" | ".join(map(str, k)): v for k, v in sorted(seen.items())}
            out["source_dirs"] = dict(Counter(f"label {r.video_label}: " + r.source_path.split("Campus/")[-1].rsplit("/", 1)[0]
                                              for r in d.itertuples()))
            if split == "test":
                ys, ss, oracle_in = [], [], []
                for r in d.itertuples():
                    lab = np.zeros(r.num_frames, np.int8)
                    if r.video_label == 1:
                        raw = (np.load(r.annotation_path).reshape(-1) > 0).astype(np.int8)
                        lab[:min(len(raw), r.num_frames)] = raw[:r.num_frames]
                    ys.append(lab); ss.append(np.full(r.num_frames, r.bpf))
                y_all = np.concatenate(ys)
                out["frame_auc"] = 100 * roc_auc_score(y_all, np.concatenate(ss))
                out["frame_auc_perfect_video_labels"] = 100 * roc_auc_score(y_all, np.concatenate([np.full(len(l), int(l.any())) for l in ys]))
                out["frames"] = int(len(y_all)); out["anomalous_frames"] = int(y_all.sum())
        result[f"{name}_{split}"] = out
        print(name, split, json.dumps(out), flush=True)
json.dump(result, open(Path(__file__).parent / "results/filesize_test.json", "w"), indent=1)
