"""Results per anomaly type, from saved scores (no training).

For one type: its abnormal test videos against all normal test videos of the same dataset.
An XD-Violence video with several labels counts for each of its types.
Usage: python3 perclass.py RESULTS_DIR MODEL [MODEL ...]     (folders RESULTS_DIR/clip_MODEL_seedS)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
XD = {"B1": "Fighting", "B2": "Shooting", "B4": "Riot", "B5": "Abuse", "B6": "Car accident", "G": "Explosion"}
results, models = Path(sys.argv[1]).expanduser(), sys.argv[2:]
meta = pd.read_csv(ROOT.parents[1] / "features" / "data" / "metadata" / "metadata_all.csv")

rows = []
for dataset in ["ucfcrime", "xdviolence"]:
    test = meta[(meta.dataset_name == dataset) & (meta.split == "test")]
    kinds = {}
    for r in test[test.video_label == 1].itertuples():
        names = [r.anomaly_class] if dataset == "ucfcrime" else [XD[t] for t in r.anomaly_class.split("-") if t in XD]
        for n in names:
            kinds.setdefault(n, set()).add(r.video_id)
    normal = set(test[test.video_label == 0].video_id)
    for model in models:
        for seed in (42, 43, 44):
            d = results / f"clip_{model}_seed{seed}"
            video = pd.read_csv(d / f"{dataset}_video_scores.csv")
            z = np.load(d / f"{dataset}_frame_scores.npz")
            labels, scores, lengths = z["labels"], z["scores"], z["lengths"]   # read each array once
            frames = {v: (labels[e - n:e], scores[e - n:e])
                      for v, n, e in zip(z["video_ids"], lengths, np.cumsum(lengths))}
            for kind, ids in kinds.items():
                part = video[video.video_id.isin(ids | normal)]
                assert len(part) == len(ids) + len(normal)
                y = np.concatenate([frames[v][0] for v in sorted(ids | normal)])
                s = np.concatenate([frames[v][1] for v in sorted(ids | normal)])
                inside = [roc_auc_score(*frames[v]) for v in ids if 0 < frames[v][0].sum() < len(frames[v][0])]
                rows.append({"dataset": dataset, "type": kind, "videos": len(ids), "model": model, "seed": seed,
                             "video_auc": roc_auc_score(part.label, part.score), "frame_auc": roc_auc_score(y, s),
                             "within_video_auc": np.mean(inside) if inside else np.nan})
table = pd.DataFrame(rows)
mean = table.groupby(["dataset", "type", "videos", "model"], sort=False)[["video_auc", "frame_auc", "within_video_auc"]].mean()
out = (100 * mean).round(1).unstack("model")
(ROOT / "results").mkdir(exist_ok=True)
table.to_csv(ROOT / "results" / "perclass_per_seed.csv", index=False)
out.to_csv(ROOT / "results" / "perclass.csv")
print(out.to_string())
