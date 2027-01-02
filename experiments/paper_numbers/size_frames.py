"""Frame-level ROC-AUC of the file-size rule, and of perfect video labels, from the saved frame labels."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
t = pd.read_csv(HERE / "bytes_per_frame.csv", dtype={"video_id": str})
out = {}
for d in ["shanghaitech", "ucfcrime", "xdviolence"]:
    z = np.load(HERE.parent / "c1/results/clip_hetero3_seed42" / f"{d}_frame_scores.npz")
    y, L, ids = z["labels"], z["lengths"], [str(i) for i in z["video_ids"]]
    rows = t[(t.dataset_name == d) & (t.split == "test")].set_index("video_id").loc[ids]
    size = np.repeat(rows.bytes_per_frame.values, L)
    perfect = np.repeat(rows.video_label.values, L)
    o = {"frames": int(len(y)), "anomalous": int(y.sum()), "frame_auc_size": float(100 * roc_auc_score(y, size)),
         "frame_auc_perfect_labels": float(100 * roc_auc_score(y, perfect)),
         "video_auc_size": float(100 * roc_auc_score(rows.video_label, rows.bytes_per_frame))}
    if d == "shanghaitech":
        o["video_auc_size_c1"] = float(100 * roc_auc_score(rows.video_label, rows.after_c1))
        o["frame_auc_size_c1"] = float(100 * roc_auc_score(y, np.repeat(rows.after_c1.values, L)))
        o["median_kb_c1"] = {str(k): float(v / 1000) for k, v in rows.groupby("video_label").after_c1.median().items()}
    out[d] = o
json.dump(out, open(HERE / "size_frames.json", "w"), indent=1)
print(json.dumps(out))
