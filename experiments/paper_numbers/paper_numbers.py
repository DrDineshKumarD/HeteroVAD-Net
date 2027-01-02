"""Main numbers of the paper (three-dataset model, ViT-L/14), seeds 42-44, from the saved results."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
R9 = HERE.parent
R8 = R9.parent / "three"
ROOT = R9 / "c1"
R = ROOT / "results"
spec = importlib.util.spec_from_file_location("bootstrap", HERE.parents[2] / "analysis" / "bootstrap.py")
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
MODELS = ["ucfonly", "xdonly", "shonly", "hetero3", "noSH", "noXD", "noUCF"]
SEEDS = [42, 43, 44]
DUPLICATES = [f"Normal_Videos_{i}_x264" for i in (203, 217, 597, 603, 621, 634, 641, 894)]


def auc(y, s):
    return float(roc_auc_score(y, s))


def f1_curve(y, s, grid):
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    tp = len(pos) - np.searchsorted(pos, grid, side="left")
    fp = len(neg) - np.searchsorted(neg, grid, side="left")
    return 2 * tp / np.maximum(tp + fp + len(pos), 1)


def stats(v):
    v = np.array(v, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "seeds": v.tolist()}


df = pd.read_csv(ROOT / "data" / "metadata" / "metadata_all.csv")
held = pd.read_csv(ROOT / "data" / "metadata" / "val_split.csv")["key"]
out = {"total": len(df), "input_total": df.input_type.value_counts().to_dict(),
       "counts": {f"{d}/{s}": {"n": len(g), "abnormal": int(g.video_label.sum()), "frames": int(g.num_frames.sum()),
                               "input": g.input_type.value_counts().to_dict()}
                  for (d, s), g in df.groupby(["dataset_name", "split"])},
       "held": held.str.split("/").str[0].value_counts().to_dict()}
train_films = set(df[(df.dataset_name == "xdviolence") & (df.split == "train")].video_id.astype(str).str.split("__#").str[0])
res, curves = {}, {}
for m in MODELS:
    acc = {}
    add = lambda k, v: acc.setdefault(k, []).append(v)
    for s in SEEDS:
        folder = R / f"clip_{m}_seed{s}"
        for d in ["ucfcrime", "xdviolence", "shanghaitech"]:
            v = pd.read_csv(folder / f"{d}_video_scores.csv")
            y, p = v.label.values, v.score.values
            add(f"{d}.video.auc", auc(y, p))
            add(f"{d}.video.ap", float(average_precision_score(y, p)))
            add(f"{d}.video.f1", float(f1_score(y, p >= 0.5)))
            if d == "ucfcrime":
                keep = ~v.video_id.isin(DUPLICATES)
                add("ucfcrime.video.auc_nodup", auc(y[keep], p[keep]))
            if d == "xdviolence":
                new = ~v.video_id.astype(str).str.split("__#").str[0].isin(train_films)
                out["xd_new_film_clips"] = [int(new.sum()), int(y[new].sum())]
                add("xdviolence.video.auc_newfilms", auc(y[new], p[new]))
                add("xdviolence.video.ap_newfilms", float(average_precision_score(y[new], p[new])))
        for d in ["ucfcrime", "xdviolence", "shanghaitech", "ucsd"]:
            z = np.load(folder / f"{d}_frame_scores.npz")
            y, p, lengths, ids = z["labels"], z["scores"], z["lengths"], z["video_ids"]
            add(f"{d}.frame.auc", auc(y, p))
            add(f"{d}.frame.ap", float(average_precision_score(y, p)))
            grid = np.linspace(0, 1, 101)
            c = f1_curve(y, p, grid)
            add(f"{d}.frame.f1", float(f1_curve(y, p, np.array([0.5]))[0]))
            best = int(np.argmax(c))
            add(f"{d}.frame.bestf1", float(c[best]))
            add(f"{d}.frame.bestthr", float(grid[best]))
            curves.setdefault((m, d), []).append(c)
            ends = np.cumsum(lengths)
            within = [auc(y[a:e], p[a:e]) for a, e in zip(ends - lengths, ends) if 0 < y[a:e].sum() < e - a]
            inside = np.zeros(len(y), bool)
            for a, e in zip(ends - lengths, ends):
                inside[a:e] = y[a:e].any()
            add(f"{d}.frame.abnormal_only", auc(y[inside], p[inside]))
            add(f"{d}.frame.within", float(np.mean(within)))
            out.setdefault("within_n", {})[d] = len(within)
            out.setdefault("pos_share", {})[d] = float(y.mean())
            out.setdefault("frames", {})[d] = [int(len(y)), int(y.sum()), len(lengths)]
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
                out["xd_new_film_pos_share"] = float(y[mask].mean())
    res[m] = {k: stats(v) for k, v in acc.items()}
    for level, metric in [("video", "auc"), ("video", "ap"), ("frame", "auc")]:
        a = sum(np.array(res[m][f"{d}.{level}.{metric}"]["seeds"]) for d in ["ucfcrime", "xdviolence", "shanghaitech"]) / 3
        res[m][f"mean3.{level}.{metric}"] = stats(a)
    print(m, "done", flush=True)
out["results"] = res

# paired bootstrap over test videos: three-dataset model minus each single-dataset model
TASKS = [(d, lv, "auc") for d in ["ucfcrime", "xdviolence", "shanghaitech"] for lv in ["video", "frame"]]
TASKS += [("xdviolence", "frame", "ap")]
BM = ["hetero3", "ucfonly", "xdonly", "shonly"]
data = {(t, m, s): B.prepare(B.blocks(R / f"clip_{m}_seed{s}", t[0], t[1])) for t in TASKS for m in BM for s in SEEDS}
for t in TASKS:
    for m in BM:
        got = np.mean([B.measure(data[t, m, s], np.ones(data[t, m, s][-1]), t[2]) for s in SEEDS])
        assert abs(got - res[m][f"{t[0]}.{t[1]}.{t[2]}"]["mean"]) < 1e-6, (t, m, got)
sizes = {d: data[(d, "video", "auc"), "hetero3", 42][-1] for d in ["ucfcrime", "xdviolence", "shanghaitech"]}
rng = np.random.default_rng(0)
draws = {(t, m): np.zeros(2000) for t in TASKS for m in BM}
for i in range(2000):
    w = {d: np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for d, n in sizes.items()}
    for t in TASKS:
        for m in BM:
            draws[t, m][i] = np.mean([B.measure(data[t, m, s], w[t[0]], t[2]) for s in SEEDS])
boot = {}
ci = lambda x: [round(float(v) * 100, 2) for v in np.percentile(x, [2.5, 97.5])]
for other in BM[1:]:
    for t in TASKS:
        k = f"{t[0]}.{t[1]}.{t[2]}"
        boot[f"hetero3-{other} {k}"] = {"diff": round(100 * (res["hetero3"][k]["mean"] - res[other][k]["mean"]), 2),
                                        "ci": ci(draws[t, "hetero3"] - draws[t, other])}
    for lv in ["video", "frame"]:
        mean3 = lambda m: sum(draws[(d, lv, "auc"), m] for d in ["ucfcrime", "xdviolence", "shanghaitech"]) / 3
        k = f"mean3.{lv}.auc"
        boot[f"hetero3-{other} {k}"] = {"diff": round(100 * (res["hetero3"][k]["mean"] - res[other][k]["mean"]), 2),
                                        "ci": ci(mean3("hetero3") - mean3(other))}
out["bootstrap"] = boot
SH = [("shanghaitech", "video", "auc"), ("shanghaitech", "frame", "auc")]
SOURCE = {"hetero3 orig>orig": (R8 / "results", "clip_hetero3"), "hetero3 orig>c1": (R9 / "c1/results", "cross_orig_hetero3"),
          "hetero3 orig>c2": (R9 / "c2/results", "cross_orig_hetero3"), "hetero3 c1>c1": (R9 / "c1/results", "clip_hetero3"),
          "hetero3 c2>c2": (R9 / "c2/results", "clip_hetero3"), "shonly orig>orig": (R8 / "results", "clip_shonly"),
          "shonly orig>c1": (R9 / "c1/results", "cross_orig_shonly"), "shonly orig>c2": (R9 / "c2/results", "cross_orig_shonly"),
          "shonly c1>c1": (R9 / "c1/results", "clip_shonly"), "shonly c2>c2": (R9 / "c2/results", "clip_shonly")}
PAIRS = [("hetero3 orig>c1", "hetero3 orig>orig"), ("hetero3 orig>c2", "hetero3 orig>orig"), ("shonly orig>c1", "shonly orig>orig"),
         ("shonly orig>c2", "shonly orig>orig"), ("hetero3 c1>c1", "shonly c1>c1"), ("hetero3 c2>c2", "shonly c2>c2"),
         ("hetero3 c1>c1", "hetero3 orig>c1"), ("hetero3 c2>c2", "hetero3 orig>c2"), ("shonly c1>c1", "shonly orig>c1"),
         ("shonly c2>c2", "shonly orig>c2")]
sdata = {(t, k, s): B.prepare(B.blocks(d / f"{n}_seed{s}", t[0], t[1])) for t in SH for k, (d, n) in SOURCE.items() for s in SEEDS}
point = {(t, k): 100 * float(np.mean([B.measure(sdata[t, k, s], np.ones(sdata[t, k, s][-1]), t[2]) for s in SEEDS])) for t in SH for k in SOURCE}
rng = np.random.default_rng(0)
n = sdata[SH[0], "hetero3 c1>c1", 42][-1]
sdraw = {(t, k): np.zeros(2000) for t in SH for k in SOURCE}
for i in range(2000):
    w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    for t in SH:
        for k in SOURCE:
            sdraw[t, k][i] = np.mean([B.measure(sdata[t, k, s], w, t[2]) for s in SEEDS])
out["sh_point"] = {f"{k} {t[1]}": round(v, 3) for (t, k), v in point.items()}
out["sh_bootstrap"] = {f"{a} - {b} {t[1]}": {"diff": round(point[t, a] - point[t, b], 2), "ci": ci(sdraw[t, a] - sdraw[t, b])}
                       for a, b in PAIRS for t in SH}
np.savez(HERE / "paper_curves.npz", **{f"{m}__{d}": np.mean(v, axis=0) for (m, d), v in curves.items()})
(HERE / "paper_numbers.json").write_text(json.dumps(out, indent=1))
print("written")
