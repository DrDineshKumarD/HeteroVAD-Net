"""XD-Violence frame-level AUC and AP (the usual XD metric). Model names as arguments; default baseline hetero."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from eval_common import clip_starts
from extract_features import feature_path
from train_features import FeatureHeteroVAD, snippet_scores

ROOT = Path(__file__).resolve().parent


def main():
    config = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    marks = {}
    for line in (Path(config["datasets"]["xdviolence"]) / "annotations.txt").read_text().split("\n"):
        parts = line.split()
        if parts:
            numbers = [int(v) for v in parts[1:]]
            marks[Path(parts[0]).name.removesuffix(".mp4")] = list(zip(numbers[::2], numbers[1::2]))
    df = pd.read_csv(ROOT / "data" / "metadata" / "metadata_all.csv")
    rows = df[(df.dataset_name == "xdviolence") & (df.split == "test")].to_dict("records")
    labels = []
    for row in rows:
        y = np.zeros(int(row["num_frames"]), np.int8)
        if int(row["video_label"]) == 1:
            for a, b in marks[row["video_id"]]:   # fails loudly if a violent video has no annotation
                y[a:b] = 1
        labels.append(y)
    print(f"test videos {len(rows)}, annotated {len(marks)}, violent frames "
          f"{100 * sum(y.sum() for y in labels) / sum(map(len, labels)):.1f}%", flush=True)

    for model_name in sys.argv[1:] or ["baseline", "hetero"]:
        for seed in (42, 43, 44):
            tag = f"clip_{model_name}_seed{seed}"
            out_file = ROOT / "results" / tag / "xdviolence_frame_metrics.json"
            if out_file.exists():
                raise FileExistsError(out_file)
            model = FeatureHeteroVAD().cuda()
            model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{tag}_best.pth")["model_state_dict"])
            model.eval()
            scores, within = [], []
            for row, y in zip(rows, labels):
                n = len(y)
                s = snippet_scores(model, np.load(feature_path(row)), "cuda")
                total, count = np.zeros(n), np.zeros(n)
                for start, value in zip(clip_starts(n, 16), s):
                    total[start:start + 16] += value
                    count[start:start + 16] += 1
                frame = (total / count).astype(np.float32)
                scores.append(frame)
                if 0 < y.sum() < n:
                    within.append(roc_auc_score(y, frame))
            y_all, s_all = np.concatenate(labels), np.concatenate(scores)
            result = {"roc_auc": float(roc_auc_score(y_all, s_all)),
                      "ap": float(average_precision_score(y_all, s_all)),
                      "within_video_auc": float(np.mean(within)), "within_videos": len(within)}
            out_file.write_text(json.dumps(result, indent=2))
            print(model_name, seed, {k: round(v, 4) for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    main()
