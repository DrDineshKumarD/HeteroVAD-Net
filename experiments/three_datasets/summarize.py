"""Mean and sample standard deviation over seeds 42-44 for every model of the three-dataset study."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
MODELS = ["ucfonly", "xdonly", "shonly", "hetero3", "noSH", "noXD", "noUCF"]


def within(path):
    d = np.load(path)
    y, s, out, at = d["labels"], d["scores"], [], 0
    for n in d["lengths"]:
        part = y[at:at + n]
        if 0 < part.sum() < n:
            out.append(roc_auc_score(part, s[at:at + n]))
        at += n
    return float(np.mean(out))


rows = []
for m in MODELS:
    for seed in (42, 43, 44):
        d = ROOT / "results" / f"clip_{m}_seed{seed}"
        for name in ["ucfcrime", "xdviolence", "shanghaitech", "ucsd"]:
            f = d / f"{name}_metrics.json"
            if not f.exists():
                continue
            j = json.loads(f.read_text())
            r = {"model": m, "seed": seed, "dataset": name}
            r["video_auc"] = j["video_level"].get("roc_auc")
            if "frame_level" in j:
                r["frame_auc"] = j["frame_level"].get("roc_auc")
                r["frame_ap"] = j["frame_level"].get("pr_auc")
                r["within_video_auc"] = within(d / f"{name}_frame_scores.npz")
            if name == "xdviolence" and (d / "xdviolence_frame_metrics.json").exists():
                x = json.loads((d / "xdviolence_frame_metrics.json").read_text())
                r.update(frame_auc=x["roc_auc"], frame_ap=x["ap"], within_video_auc=x["within_video_auc"])
            rows.append(r)
table = pd.DataFrame(rows)
table.to_csv(ROOT / "results" / "summary_per_seed.csv", index=False)
value = [c for c in ["video_auc", "frame_auc", "frame_ap", "within_video_auc"] if c in table]
g = table.groupby(["dataset", "model"], sort=False)[value]
text = (100 * g.mean()).round(1).astype(str) + " ± " + (100 * g.std(ddof=1)).round(1).astype(str)
text["seeds"] = table.groupby(["dataset", "model"], sort=False).size()
text = text.sort_index()
text.to_csv(ROOT / "results" / "summary.csv")
print(text.to_string())
