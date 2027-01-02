"""Test a CLIP-feature model on all datasets. Metrics and frame labels come from eval_common.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score

from eval_common import clip_starts, frame_labels, metrics, ucf_intervals
from extract_features import MODEL_DIR, OFFSETS, feature_path
from train_features import FeatureHeteroVAD, snippet_scores, video_score

ROOT = Path(__file__).resolve().parent
FRAME_DATASETS = {"ucfcrime", "ucsd", "shanghaitech"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--allow_missing", action="store_true", help="trial only")
    args = ap.parse_args()
    out_dir = ROOT / "results" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    model = FeatureHeteroVAD().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device)["model_state_dict"])
    model.eval()
    df = pd.read_csv(ROOT / "data" / "metadata" / "metadata_all.csv")
    config = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    ucf = ucf_intervals(Path(config["datasets"]["ucfcrime"]) / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt")

    for dataset in ["ucsd", "avenue", "shanghaitech", "ucfcrime", "xdviolence"]:
        summary_file = out_dir / f"{dataset}_metrics.json"
        if summary_file.exists():
            raise FileExistsError(f"{summary_file} exists. Results are never overwritten; use a new --tag.")
        rows = df[(df.dataset_name == dataset) & (df.split == "test")].to_dict("records")
        if args.allow_missing:
            rows = [r for r in rows if feature_path(r).exists()]
        videos, ys, ss, ids, lengths = [], [], [], [], []
        for row in rows:
            n = int(row["num_frames"])
            scores = snippet_scores(model, np.load(feature_path(row)), device)
            starts = clip_starts(n, 16)
            assert len(starts) == len(scores), row["video_id"]
            videos.append({"video_id": row["video_id"], "label": int(row["video_label"]),
                           "score": video_score(scores), "num_frames": n})
            if dataset in FRAME_DATASETS:
                total, count = np.zeros(n), np.zeros(n)
                for s, value in zip(starts, scores):
                    total[s:s + 16] += value
                    count[s:s + 16] += 1
                assert count.min() > 0, f"uncovered frames in {row['video_id']}"
                ss.append(total / count)
                ys.append(frame_labels(dataset, row, n, ucf))
                ids.append(row["video_id"])
                lengths.append(n)
        videos = pd.DataFrame(videos)
        videos.to_csv(out_dir / f"{dataset}_video_scores.csv", index=False)
        summary = {"checkpoint": str(Path(args.checkpoint).resolve()), "dataset": dataset,
                   "trial_subset": args.allow_missing, "features": f"{MODEL_DIR.name}, {len(OFFSETS)} frame(s) averaged per 16 frames",
                   "video_level": metrics(videos.label.values, videos.score.values)}
        if dataset in FRAME_DATASETS:
            y, s = np.concatenate(ys), np.concatenate(ss)
            np.savez_compressed(out_dir / f"{dataset}_frame_scores.npz", labels=y, scores=s,
                                video_ids=np.array(ids), lengths=np.array(lengths))
            frame = metrics(y, s)
            if "roc_auc" in frame:
                grid = np.linspace(0, 1, 101) if dataset == "ucfcrime" else np.linspace(0.01, 0.99, 99)
                f1s = [f1_score(y, s >= t, zero_division=0) for t in grid]
                best = int(np.argmax(f1s))
                frame.update(oracle_best_f1=float(f1s[best]), oracle_threshold=float(grid[best]))
            summary["frame_level"] = frame
        summary_file.write_text(json.dumps(summary, indent=2))
        line = {k: round(v["roc_auc"], 4) for k, v in summary.items()
                if k.endswith("_level") and "roc_auc" in v}
        print(dataset, len(videos), "videos", line, flush=True)


if __name__ == "__main__":
    main()
