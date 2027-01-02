"""Ablation of the three-dataset model (ViT-L/14): mean and sample SD over seeds 42-44, from the saved result files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent / "results"
RUNS = {"full": "clip_hetero3"}
for v in ["no_bigru", "no_mil", "no_normality", "no_temporal_loss", "no_hard_normal", "no_normal_only",
          "no_pretrain", "no_balance"]:
    RUNS[v] = f"clip_abl_{v}"


def within(path):
    z = np.load(path)
    y, s, lengths = z["labels"], z["scores"], z["lengths"]
    out, at = [], 0
    for n in lengths:
        part = y[at:at + n]
        if 0 < part.sum() < n:
            out.append(roc_auc_score(part, s[at:at + n]))
        at += n
    return float(np.mean(out))


rows = []
for variant, prefix in RUNS.items():
    for seed in (42, 43, 44):
        d = ROOT / f"{prefix}_seed{seed}"
        for name in ["ucfcrime", "xdviolence", "shanghaitech", "ucsd"]:
            j = json.loads((d / f"{name}_metrics.json").read_text())
            r = {"variant": variant, "seed": seed, "dataset": name, "video_auc": j["video_level"].get("roc_auc")}
            if name == "xdviolence":
                x = json.loads((d / "xdviolence_frame_metrics.json").read_text())
                r.update(frame_auc=x["roc_auc"], frame_ap=x["ap"], within_auc=x["within_video_auc"])
            else:
                r.update(frame_auc=j["frame_level"]["roc_auc"], frame_ap=j["frame_level"]["pr_auc"],
                         within_auc=within(d / f"{name}_frame_scores.npz"))
            rows.append(r)
table = pd.DataFrame(rows)
table.to_csv(ROOT / "ablation_per_seed.csv", index=False)
values = ["video_auc", "frame_auc", "frame_ap", "within_auc"]
g = table.groupby(["dataset", "variant"], sort=False)[values]
mean, sd = 100 * g.mean(), 100 * g.std(ddof=1)
mean.round(2).add_suffix("_mean").join(sd.round(2).add_suffix("_sd")).reset_index().to_csv(
    ROOT / "ablation_summary.csv", index=False)
text = mean.round(1).astype(str) + "±" + sd.round(1).astype(str)
with pd.option_context("display.width", 200):
    print(text.to_string())
