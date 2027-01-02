"""Original ShanghaiTech split: why is the frame AUC below 50%? A check only; nothing here chooses a model.
Uses the ViT-B/16 models of run_clip.sh and run_xdonly.sh. Run inside runs/features/."""
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
from eval_common import clip_starts
from extract_features import feature_path
from src.datasets.unified_clip_constructor import get_frame_files
from train_features import FeatureHeteroVAD, snippet_scores

R6 = Path(__file__).resolve().parents[2]   # repository folder: the models of run_clip.sh and run_xdonly.sh
df = pd.read_csv("data/metadata/metadata_all.csv")
rows = df[(df.dataset_name == "shanghaitech") & (df.split == "test")].to_dict("records")

problems, labels, values = [], [], set()
for r in rows:
    files = get_frame_files(r["source_path"])
    n = int(r["num_frames"])
    mask = np.load(r["annotation_path"]).reshape(-1)
    values |= set(np.unique(mask).tolist())
    numbers = [int(f.stem) for f in files]
    feats = np.load(feature_path(r))
    if not (len(files) == n == len(mask)):
        problems.append((r["video_id"], "length", len(files), n, len(mask)))
    if numbers != list(range(len(files))):
        problems.append((r["video_id"], "order or gap", numbers[:5]))
    if len(feats) != len(clip_starts(n, 16)):
        problems.append((r["video_id"], "features", len(feats)))
    labels.append((mask > 0).astype(np.int8))
print("videos", len(rows), "| problems:", problems[:10], "| count", len(problems), "| mask values", values)
y_all = np.concatenate(labels)
print("frames", len(y_all), "abnormal", int(y_all.sum()))

def frames(n, s):
    total, count = np.zeros(n), np.zeros(n)
    for a, v in zip(clip_starts(n, 16), s):
        total[a:a + 16] += v
        count[a:a + 16] += 1
    return total / count

def report(name, per_video):
    within = [roc_auc_score(y, s) for y, s in zip(labels, per_video) if 0 < y.sum() < len(y)]
    print(f"{name:34s} all-frame AUC {100*roc_auc_score(y_all, np.concatenate(per_video)):5.1f}  "
          f"within-video AUC {100*np.mean(within):5.1f}  (videos {len(within)})")

report("position only: ends high", [np.abs(np.arange(len(y)) - (len(y) - 1) / 2) for y in labels])
report("position only: later high", [np.arange(len(y), dtype=float) for y in labels])

where = [(np.arange(len(y)) / max(1, len(y) - 1), y) for y in labels]
pos = np.concatenate([p for p, _ in where])
for a, b in [(0, .1), (.1, .3), (.3, .7), (.7, .9), (.9, 1.01)]:
    m = (pos >= a) & (pos < b)
    print(f"  part {a:.1f}-{min(b,1):.1f} of video: abnormal share {100*y_all[m].mean():5.1f}%")

@torch.no_grad()
def alone(model, f):
    """Every snippet as its own sequence of length 1, all in one batch."""
    x = torch.from_numpy(f.astype(np.float32))[:, None].cuda()
    return model(x, torch.ones(len(f), dtype=torch.long, device="cuda"))[0][:, 0].sigmoid().cpu().numpy()

for model_name in ["baseline", "xdonly", "hetero"]:
    for mode in ["whole video (as in paper)", "each snippet alone"]:
        res = []
        for seed in (42, 43, 44):
            model = FeatureHeteroVAD().cuda()
            model.load_state_dict(torch.load(R6 / "checkpoints" / f"clip_{model_name}_seed{seed}_best.pth")["model_state_dict"])
            model.eval()
            out = []
            for r, y in zip(rows, labels):
                f = np.load(feature_path(r))
                s = snippet_scores(model, f, "cuda") if mode.startswith("whole") else \
                    alone(model, f)
                out.append(frames(len(y), s))
            res.append(out)
        per_seed = []
        for k in range(3):
            within = [roc_auc_score(y, s) for y, s in zip(labels, res[k]) if 0 < y.sum() < len(y)]
            per_seed.append((100 * roc_auc_score(y_all, np.concatenate(res[k])), 100 * np.mean(within)))
        a = np.array(per_seed)
        print(f"{model_name}: {mode:26s} mean of 3 seeds: all-frame AUC {a[:,0].mean():.1f} +- {a[:,0].std(ddof=1):.1f}  "
              f"within-video AUC {a[:,1].mean():.1f} +- {a[:,1].std(ddof=1):.1f}")
