"""XD-Violence frame labels and scores of the C1 models (same method as evaluate_xd_frames.py). Run from ../c1."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path.cwd()))
from eval_common import clip_starts
from extract_features import feature_path
from ablation import NoBiGRU, VARIANTS
from train_features import FeatureHeteroVAD, snippet_scores

C1 = Path.cwd()
config = yaml.safe_load((C1 / "configs" / "base.yaml").read_text())
marks = {}
for line in (Path(config["datasets"]["xdviolence"]) / "annotations.txt").read_text().split("\n"):
    p = line.split()
    if p:
        v = [int(x) for x in p[1:]]
        marks[Path(p[0]).name.removesuffix(".mp4")] = list(zip(v[::2], v[1::2]))
df = pd.read_csv(C1 / "data" / "metadata" / "metadata_all.csv")
rows = df[(df.dataset_name == "xdviolence") & (df.split == "test")].to_dict("records")
labels = []
for row in rows:
    y = np.zeros(int(row["num_frames"]), np.int8)
    if int(row["video_label"]) == 1:
        for a, b in marks[row["video_id"]]:
            y[a:b] = 1
    labels.append(y)
feats = [np.load(feature_path(r)) for r in rows]
models = ["ucfonly", "xdonly", "shonly", "hetero3", "noSH", "noXD", "noUCF"] + [f"abl_{v}" for v in VARIANTS]
for m in models:
    for s in (42, 43, 44):
        tag = f"clip_{m}_seed{s}"
        target = C1 / "results" / tag / "xdviolence_frame_scores.npz"
        model = (NoBiGRU if m == "abl_no_bigru" else FeatureHeteroVAD)().cuda()
        model.load_state_dict(torch.load(C1 / "checkpoints" / f"{tag}_best.pth")["model_state_dict"])
        model.eval()
        out = []
        for y, f in zip(labels, feats):
            n = len(y)
            total, count = np.zeros(n), np.zeros(n)
            for start, value in zip(clip_starts(n, 16), snippet_scores(model, f, "cuda")):
                total[start:start + 16] += value
                count[start:start + 16] += 1
            out.append((total / count).astype(np.float32))
        want = json.loads((C1 / "results" / tag / "xdviolence_frame_metrics.json").read_text())["roc_auc"]
        got = roc_auc_score(np.concatenate(labels), np.concatenate(out))
        assert abs(got - want) < 1e-4, (tag, got, want)
        np.savez_compressed(target, labels=np.concatenate(labels), scores=np.concatenate(out),
                            video_ids=np.array([r["video_id"] for r in rows]), lengths=np.array([len(y) for y in labels]))
        print(tag, "saved", round(float(got), 4), "matches metrics file", flush=True)
