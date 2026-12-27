"""Paired bootstrap over test videos: 95% intervals of HeteroVAD-Net minus each single-dataset model.

Run analysis/compute_numbers.py first. Frame results are exact: equal consecutive scores are grouped into blocks.
Writes results/summary/bootstrap.json (differences in percentage points).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "results", ROOT / "results" / "summary"
MODELS = ["baseline", "xdonly", "hetero"]
SEEDS = [42, 43, 44]
TASKS = [("ucfcrime", "video", "auc"), ("xdviolence", "video", "auc"), ("ucfcrime", "frame", "auc"),
         ("xdviolence", "frame", "auc"), ("xdviolence", "frame", "ap")]
DRAWS = 2000


def blocks(folder, dataset, level):
    if level == "video":
        v = pd.read_csv(folder / f"{dataset}_video_scores.csv")
        return v.score.values, v.label.values.astype(float), 1.0 - v.label.values, np.arange(len(v)), len(v)
    z = np.load(folder / f"{dataset}_frame_scores.npz")
    y, s, lengths = z["labels"], z["scores"], z["lengths"]
    vid = np.repeat(np.arange(len(lengths)), lengths)
    start = np.flatnonzero(np.r_[True, (s[1:] != s[:-1]) | (vid[1:] != vid[:-1])])
    size = np.diff(np.r_[start, len(s)])
    pos = np.add.reduceat(y.astype(np.int64), start).astype(float)
    return s[start], pos, size - pos, vid[start], len(lengths)


def prepare(b):
    s, pos, neg, vid, n = b
    order = np.argsort(-s, kind="stable")
    s, pos, neg, vid = s[order], pos[order], neg[order], vid[order]
    return pos, neg, vid, np.flatnonzero(np.r_[True, s[1:] != s[:-1]]), n


def measure(p, weight, kind):
    pos, neg, vid, ties, _ = p
    w = weight[vid]
    tp = np.add.reduceat(pos * w, ties)
    fp = np.add.reduceat(neg * w, ties)
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    if kind == "auc":     # scores are sorted from high to low
        return float(np.sum(fp * (ctp - tp / 2)) / (ctp[-1] * cfp[-1]))
    keep = tp > 0
    return float(np.sum(tp[keep] * ctp[keep] / (ctp[keep] + cfp[keep])) / ctp[-1])


def interval(x):
    return [round(float(v) * 100, 2) for v in np.percentile(x, [2.5, 97.5])]


def main():
    data = {(t, m, s): prepare(blocks(R / f"clip_{m}_seed{s}", t[0], t[1])) for t in TASKS for m in MODELS for s in SEEDS}
    numbers = json.loads((OUT / "numbers.json").read_text())
    for t in TASKS:   # the block method must give the same value as the direct computation
        for m in MODELS:
            got = np.mean([measure(data[t, m, s], np.ones(data[t, m, s][-1]), t[2]) for s in SEEDS])
            assert abs(got - numbers["results"][m][f"{t[0]}.{t[1]}.{t[2]}"]["mean"]) < 1e-6, (t, m, got)

    sizes = {d: data[(d, "video", "auc"), "hetero", 42][-1] for d in ["ucfcrime", "xdviolence"]}
    rng = np.random.default_rng(0)
    draws = {(t, m): np.zeros(DRAWS) for t in TASKS for m in MODELS}
    for i in range(DRAWS):
        w = {d: np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for d, n in sizes.items()}
        for t in TASKS:
            for m in MODELS:
                draws[t, m][i] = np.mean([measure(data[t, m, s], w[t[0]], t[2]) for s in SEEDS])
    out = {}
    for other in ["baseline", "xdonly"]:
        for t in TASKS:
            out[f"hetero-{other} {t[0]}.{t[1]}.{t[2]}"] = interval(draws[t, "hetero"] - draws[t, other])
        for level in ["video", "frame"]:
            def mean(m):
                return (draws[("ucfcrime", level, "auc"), m] + draws[("xdviolence", level, "auc"), m]) / 2
            out[f"hetero-{other} mean2.{level}.auc"] = interval(mean("hetero") - mean(other))
    (OUT / "bootstrap.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:45s} {v}")


if __name__ == "__main__":
    main()
