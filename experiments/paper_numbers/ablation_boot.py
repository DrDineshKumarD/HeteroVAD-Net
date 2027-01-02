"""Paired bootstrap over test videos: each ablation variant minus the full three-dataset model."""
import importlib.util
import json
import multiprocessing
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent / "c1" / "results"
spec = importlib.util.spec_from_file_location("bootstrap", HERE.parents[2] / "analysis" / "bootstrap.py")
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
SEEDS = [42, 43, 44]
VARIANTS = ["no_bigru", "no_mil", "no_normality", "no_temporal_loss", "no_hard_normal", "no_normal_only",
            "no_pretrain", "no_balance"]
TASKS = [(d, "video", "auc") for d in ["ucfcrime", "xdviolence", "shanghaitech"]]
TASKS += [("ucfcrime", "frame", "auc"), ("xdviolence", "frame", "auc"), ("shanghaitech", "frame", "auc"),
          ("xdviolence", "frame", "ap")]
folder = lambda m, s: R / (f"clip_hetero3_seed{s}" if m == "full" else f"clip_abl_{m}_seed{s}")
models = ["full"] + VARIANTS
data = {(t, m, s): B.prepare(B.blocks(folder(m, s), t[0], t[1])) for t in TASKS for m in models for s in SEEDS}
point = {(t, m): np.array([B.measure(data[t, m, s], np.ones(data[t, m, s][-1]), t[2]) for s in SEEDS])
         for t in TASKS for m in models}
sizes = {d: data[(d, "video", "auc"), "full", 42][-1] for d in ["ucfcrime", "xdviolence", "shanghaitech"]}
rng = np.random.default_rng(0)
weights = [{d: np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for d, n in sizes.items()} for _ in range(2000)]


def one(w):
    return [[np.mean([B.measure(data[t, m, s], w[t[0]], t[2]) for s in SEEDS]) for m in models] for t in TASKS]


with multiprocessing.get_context("fork").Pool(12) as pool:
    got = np.array(pool.map(one, weights, chunksize=10))
draws = {(t, m): got[:, i, j] for i, t in enumerate(TASKS) for j, m in enumerate(models)}
out = {}
for m in VARIANTS:
    for t in TASKS:
        lo, hi = np.percentile(draws[t, m] - draws[t, "full"], [2.5, 97.5]) * 100
        d = (point[t, m] - point[t, "full"]) * 100
        out[f"{m} {t[0]}.{t[1]}.{t[2]}"] = {"diff": round(float(d.mean()), 2), "ci": [round(float(lo), 2), round(float(hi), 2)],
                                             "seeds_agree": bool(np.all(d > 0) or np.all(d < 0)),
                                             "consistent": bool((lo > 0 or hi < 0) and (np.all(d > 0) or np.all(d < 0)))}
(HERE / "ablation_bootstrap.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    if v["consistent"]:
        print(k, v)
print("written")
