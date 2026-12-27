"""Save XD-Violence frame labels and scores of one ablation variant (argument) (same method as evaluate_xd_frames.py)."""
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
from eval_common import clip_starts
from extract_features import feature_path
from train_features import FeatureHeteroVAD, snippet_scores

ROOT = Path(__file__).resolve().parent
config = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
marks = {}
for line in (Path(config["datasets"]["xdviolence"]) / "annotations.txt").read_text().split("\n"):
    p = line.split()
    if p:
        v = [int(x) for x in p[1:]]
        marks[Path(p[0]).name.removesuffix(".mp4")] = list(zip(v[::2], v[1::2]))
df = pd.read_csv(ROOT / "data" / "metadata" / "metadata_all.csv")
rows = df[(df.dataset_name == "xdviolence") & (df.split == "test")].to_dict("records")
labels = []
for row in rows:
    y = np.zeros(int(row["num_frames"]), np.int8)
    if int(row["video_label"]) == 1:
        for a, b in marks[row["video_id"]]:
            y[a:b] = 1
    labels.append(y)
import sys, ablation
if sys.argv[1] == "no_bigru":
    FeatureHeteroVAD = ablation.NoBiGRU
for m in ["abl_" + sys.argv[1]]:
    for s in (42, 43, 44):
        tag = f"clip_{m}_seed{s}"
        model = FeatureHeteroVAD().cuda()
        model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{tag}_best.pth")["model_state_dict"])
        model.eval()
        out = []
        for row, y in zip(rows, labels):
            n = len(y)
            total, count = np.zeros(n), np.zeros(n)
            for start, value in zip(clip_starts(n, 16), snippet_scores(model, np.load(feature_path(row)), "cuda")):
                total[start:start + 16] += value
                count[start:start + 16] += 1
            out.append((total / count).astype(np.float32))
        np.savez_compressed(ROOT / "results" / tag / "xdviolence_frame_scores.npz", labels=np.concatenate(labels),
                            scores=np.concatenate(out), video_ids=np.array([r["video_id"] for r in rows]),
                            lengths=np.array([len(y) for y in labels]))
        print(tag, "saved", flush=True)
