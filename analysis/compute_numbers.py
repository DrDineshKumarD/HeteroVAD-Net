"""All numbers of the three models (UCF-only, XD-only, HeteroVAD-Net), seeds 42-44, from the saved results.

Needs data/metadata/metadata_all.csv and data/metadata/val_split.csv, and in results/clip_<model>_seed<seed>/ the
*_metrics.json, *_video_scores.csv and *_frame_scores.npz files (run evaluate_features.py and save_xd_frames.py first).
Writes results/summary/numbers.json and results/summary/curves.npz.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA, R, OUT = ROOT / "data" / "metadata", ROOT / "results", ROOT / "results" / "summary"
MODELS = ["baseline", "xdonly", "hetero"]
SEEDS = [42, 43, 44]
# UCF-Crime test videos that are byte-identical to training videos
DUPLICATES = [f"Normal_Videos_{i}_x264" for i in (203, 217, 597, 603, 621, 634, 641, 894)]


def stats(values):
    v = np.array(values, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "seeds": v.tolist()}


def auc(y, s):
    return float(roc_auc_score(y, s))


def f1_curve(y, s, grid):
    order, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    positives = len(order)
    tp = positives - np.searchsorted(order, grid, side="left")
    fp = len(neg) - np.searchsorted(neg, grid, side="left")
    return 2 * tp / np.maximum(tp + fp + positives, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA / "metadata_all.csv")
    out = {}
    counts = {}
    for (d, split), g in df.groupby(["dataset_name", "split"]):
        counts[f"{d}/{split}"] = {"n": len(g), "abnormal": int(g.video_label.sum()), "frames": int(g.num_frames.sum()),
                                  "input": g.input_type.value_counts().to_dict()}
    out["counts"] = counts
    out["input_total"] = df.input_type.value_counts().to_dict()
    out["total"] = len(df)
    held = pd.read_csv(DATA / "val_split.csv")["key"]
    out["held"] = held.str.split("/").str[0].value_counts().to_dict()
    train_films = set(df[(df.dataset_name == "xdviolence") & (df.split == "train")]
                      .video_id.astype(str).str.split("__#").str[0])
    xd_test = df[(df.dataset_name == "xdviolence") & (df.split == "test")]
    out["xd_test_shared_film_clips"] = int(xd_test.video_id.astype(str).str.split("__#").str[0].isin(train_films).sum())

    res, curves = {}, {}
    for m in MODELS:
        acc = {}

        def add(k, v):
            acc.setdefault(k, []).append(v)

        for s in SEEDS:
            folder = R / f"clip_{m}_seed{s}"
            for d in ["ucfcrime", "xdviolence"]:
                v = pd.read_csv(folder / f"{d}_video_scores.csv")
                y, p = v.label.values, v.score.values
                add(f"{d}.video.auc", auc(y, p))
                add(f"{d}.video.ap", float(average_precision_score(y, p)))
                add(f"{d}.video.f1", float(f1_score(y, p >= 0.5)))
                if d == "ucfcrime":
                    keep = ~v.video_id.isin(DUPLICATES)
                    add("ucfcrime.video.auc_nodup", auc(y[keep], p[keep]))
                else:
                    new = ~v.video_id.astype(str).str.split("__#").str[0].isin(train_films)
                    out["xd_new_film_clips"] = [int(new.sum()), int(y[new].sum())]
                    add("xdviolence.video.auc_newfilms", auc(y[new], p[new]))
                    add("xdviolence.video.ap_newfilms", float(average_precision_score(y[new], p[new])))
            for d in ["ucfcrime", "xdviolence", "shanghaitech", "ucsd"]:
                z = np.load(folder / f"{d}_frame_scores.npz")
                y, p, lengths, ids = z["labels"], z["scores"], z["lengths"], z["video_ids"]
                add(f"{d}.frame.auc", auc(y, p))
                add(f"{d}.frame.ap", float(average_precision_score(y, p)))
                grid = np.linspace(0, 1, 101) if d in ("ucfcrime", "xdviolence") else np.linspace(0.01, 0.99, 99)
                c = f1_curve(y, p, grid)
                add(f"{d}.frame.f1", float(f1_curve(y, p, np.array([0.5]))[0]))
                best = int(np.argmax(c))
                add(f"{d}.frame.bestf1", float(c[best]))
                add(f"{d}.frame.bestthr", float(grid[best]))
                curves.setdefault((m, d), []).append(c)
                ends = np.cumsum(lengths)
                within = [auc(y[a:e], p[a:e]) for a, e in zip(ends - lengths, ends) if 0 < y[a:e].sum() < e - a]
                add(f"{d}.frame.within", float(np.mean(within)))
                out.setdefault("within_n", {})[d] = len(within)
                out.setdefault("pos_share", {})[d] = float(y.mean())
                if d == "ucfcrime":
                    mask = np.ones(len(y), bool)
                    for i, a, e in zip(ids, ends - lengths, ends):
                        if str(i) in DUPLICATES:
                            mask[a:e] = False
                    add("ucfcrime.frame.auc_nodup", auc(y[mask], p[mask]))
                if d == "xdviolence":
                    mask = np.zeros(len(y), bool)
                    for i, a, e in zip(ids, ends - lengths, ends):
                        if str(i).split("__#")[0] not in train_films:
                            mask[a:e] = True
                    add("xdviolence.frame.auc_newfilms", auc(y[mask], p[mask]))
                    add("xdviolence.frame.ap_newfilms", float(average_precision_score(y[mask], p[mask])))
        res[m] = {k: stats(v) for k, v in acc.items()}
        print(m, "done", flush=True)
    out["results"] = res
    for m in MODELS:   # mean of the two weakly labelled benchmarks, per seed
        for level, metric in [("video", "auc"), ("video", "ap"), ("frame", "auc")]:
            a = np.array(res[m][f"ucfcrime.{level}.{metric}"]["seeds"])
            b = np.array(res[m][f"xdviolence.{level}.{metric}"]["seeds"])
            res[m][f"mean2.{level}.{metric}"] = stats((a + b) / 2)
    np.savez(OUT / "curves.npz", **{f"{m}__{d}": np.mean(v, axis=0) for (m, d), v in curves.items()})
    (OUT / "numbers.json").write_text(json.dumps(out, indent=1))
    print_tables(res)


def print_tables(r):
    names = {"baseline": "UCF-only", "xdonly": "XD-only", "hetero": "HeteroVAD-Net"}
    for level, keys, datasets in [
            ("video", ["auc", "ap", "f1"], ["ucfcrime", "xdviolence"]),
            ("frame", ["auc", "ap", "within", "f1", "bestf1"], ["ucfcrime", "xdviolence", "shanghaitech", "ucsd"])]:
        print(f"\n== {level} level (percent, mean +- sd over seeds): " + ", ".join(keys))
        for d in datasets:
            for m in MODELS:
                cells = [r[m][f"{d}.{level}.{k}"] for k in keys]
                print(f"{d:13s} {names[m]:14s}" + "".join(f" {c['mean'] * 100:6.1f} +-{c['sd'] * 100:4.1f}" for c in cells))


if __name__ == "__main__":
    main()
