"""Collects every file-format test result into one table (mean and SD over seeds 42-44)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

R9 = Path(__file__).resolve().parent
R8 = R9.parent / "three"
rows = []


def read(res_dir, train, test, model, seed, dataset):
    f = res_dir / f"{dataset}_metrics.json"
    if not f.exists():
        return
    j = json.loads(f.read_text())
    r = {"model": model, "train": train, "test": test, "dataset": dataset, "seed": seed,
         "video_auc": 100 * j["video_level"].get("roc_auc", np.nan)}
    if "frame_level" in j:
        d = np.load(res_dir / f"{dataset}_frame_scores.npz")
        y, s, at, within, abn = d["labels"], d["scores"], 0, [], np.zeros(len(d["labels"]), bool)
        for n in d["lengths"]:
            part = y[at:at + n]
            if part.sum() > 0:
                abn[at:at + n] = True
                if part.sum() < n:
                    within.append(roc_auc_score(part, s[at:at + n]))
            at += n
        r.update(frame_auc=100 * j["frame_level"].get("roc_auc", np.nan), frame_ap=100 * j["frame_level"].get("pr_auc", np.nan),
                 within_auc=100 * float(np.mean(within)), abnormal_only_auc=100 * roc_auc_score(y[abn], s[abn]))
    x = res_dir / "xdviolence_frame_metrics.json"
    if dataset == "xdviolence" and x.exists():
        v = json.loads(x.read_text())
        r.update(frame_auc=100 * v["roc_auc"], frame_ap=100 * v["ap"], within_auc=100 * v["within_video_auc"])
    rows.append(r)


for seed in (42, 43, 44):
    for ds in ["shanghaitech", "ucfcrime", "xdviolence", "ucsd"]:
        for m in ["ucfonly", "xdonly", "shonly", "hetero3", "noSH", "noXD", "noUCF"]:
            never = m in ("ucfonly", "xdonly", "noSH")   # these never train on ShanghaiTech
            read(R8 / "results" / f"clip_{m}_seed{seed}", "none" if never else "orig", "orig", m, seed, ds)
            for p in ["c1", "c2"]:
                read(R9 / p / "results" / f"clip_{m}_seed{seed}", "none" if never else p, p, m, seed, ds)
                if not never:
                    read(R9 / p / "results" / f"cross_orig_{m}_seed{seed}", "orig", p, m, seed, ds)
                    read(R9 / p / "results" / f"cross_back_{m}_seed{seed}", p, "orig", m, seed, ds)
table = pd.DataFrame(rows)
table.to_csv(R9 / "results" / "format_per_seed.csv", index=False)
cols = [c for c in ["video_auc", "frame_auc", "frame_ap", "within_auc", "abnormal_only_auc"] if c in table]
g = table.groupby(["dataset", "model", "train", "test"])[cols]
mean, sd = g.mean().round(1), g.std(ddof=1).round(1)
out = mean.astype(str) + " +-" + sd.astype(str)
out["seeds"] = g.size()
out.to_csv(R9 / "results" / "format_summary.csv")
print(out.loc["shanghaitech"].to_string())
