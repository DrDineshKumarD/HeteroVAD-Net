"""Pick the example videos of the qualitative figure and save their scores and two frames each."""
import cv2, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

MODELS = ["ucfonly", "xdonly", "shonly", "hetero3"]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c1"))
from src.datasets.unified_clip_constructor import get_frame_files
HERE = Path(__file__).resolve().parent
C1 = HERE.parent / "c1"
out = HERE / "qual"; out.mkdir(exist_ok=True)
def load(model, ds):
    runs = []
    for s in (42, 43, 44):
        z = np.load(C1 / "results" / f"clip_{model}_seed{s}" / f"{ds}_frame_scores.npz")
        y, p, L, ids = z["labels"], z["scores"], z["lengths"], z["video_ids"]
        e = np.cumsum(L)
        runs.append({str(i): (y[b - n:b], p[b - n:b]) for i, n, b in zip(ids, L, e)})
    return runs
data = {(m, d): load(m, d) for m in MODELS for d in ["ucfcrime", "xdviolence", "shanghaitech", "ucsd"]}

def median_video(ds):
    runs = data["hetero3", ds]
    vals = []
    for v, (y, _) in runs[0].items():
        if 0 < y.sum() < len(y):
            vals.append((np.mean([roc_auc_score(*r[v]) for r in runs]), v))
    vals.sort()
    return vals[len(vals) // 2][1], vals[len(vals) // 2][0], len(vals)

chosen = []
for ds in ["ucfcrime", "xdviolence"]:
    v, a, n = median_video(ds); chosen.append((ds, v, a, n))
chosen.append(("ucfcrime", "Arson009_x264", None, None))
chosen.append(("ucsd", "UCSDped2_Test006", None, None))
v, a, n = median_video("shanghaitech"); chosen.append(("shanghaitech", v, a, n))

meta = pd.read_csv(C1 / "data/metadata/metadata_all.csv")
save, info = {}, []
def runs_of(y):
    idx = np.flatnonzero(y); cut = np.flatnonzero(np.diff(idx) > 1)
    return list(zip(np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]]))
for k, (ds, v, auc, n) in enumerate(chosen):
    y = data["hetero3", ds][0][v][0]
    save[f"{k}_labels"] = y
    per = {}
    for m in MODELS:
        p = np.mean([r[v][1] for r in data[m, ds]], axis=0)
        save[f"{k}_{m}"] = p.astype(np.float32)
        per[m] = [float(np.mean([roc_auc_score(*r[v]) for r in data[m, ds]])) if 0 < y.sum() < len(y) else None, float(p.min()), float(p.max())]
    row = meta[(meta.dataset_name == ds) & (meta.video_id.astype(str) == v)].iloc[0]
    frames = []
    if k >= 2:
        if v == "Arson009_x264": frames = [464, 314]
        elif v == "UCSDped2_Test006": frames = [178, 1]
        else:
            normal = max(runs_of(1 - y), key=lambda r: r[1] - r[0]); bad = max(runs_of(y), key=lambda r: r[1] - r[0])
            frames = [int(sum(normal) // 2), int(sum(bad) // 2)]
        for f, word in zip(frames, ["normal", "abnormal"]):
            assert bool(y[f]) == (word == "abnormal"), (v, f, word)
            if row.input_type == "frame_folder":
                img = cv2.imread(str(get_frame_files(row.source_path)[f]))
            else:
                cap = cv2.VideoCapture(row.source_path)
                for _ in range(f): cap.grab()
                ok, img = cap.read(); assert ok
            cv2.imwrite(str(out / f"{k}_{word}.png"), img)
    info.append(dict(dataset=ds, video=v, median_within=None if auc is None else float(auc), of=n, frames=frames, models=per, length=len(y)))
np.savez_compressed(out / "curves.npz", **save)
json.dump(info, open(out / "info.json", "w"), indent=1)
for i in info: print(i["dataset"], i["video"], i["length"], i["median_within"], i["of"], i["frames"], {m: [None if x is None else round(x, 3) for x in p] for m, p in i["models"].items()})
