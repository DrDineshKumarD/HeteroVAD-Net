import sys
from pathlib import Path
import math

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

import torch
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from src.datasets.unified_clip_constructor import load_clip
from src.models.heterovad_net import HeteroVADNet


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "hetero_multidataset_v1_best.pth"
RESULT_DIR = PROJECT_ROOT / "results" / "within_dataset"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def generate_start_indices(num_frames, clip_len, stride):
    num_frames = int(num_frames)

    if num_frames <= clip_len:
        return [0]

    starts = list(range(0, num_frames - clip_len + 1, stride))

    last_start = num_frames - clip_len
    if starts[-1] != last_start:
        starts.append(last_start)

    return starts


def predict_video_score(
    model,
    row,
    device,
    clip_len=16,
    frame_size=224,
    eval_stride=64,
    clip_batch_size=16,
):
    source_path = row["source_path"]
    input_type = row["input_type"]
    num_frames = int(row["num_frames"])

    start_indices = generate_start_indices(
        num_frames=num_frames,
        clip_len=clip_len,
        stride=eval_stride,
    )

    all_clip_scores = []

    model.eval()

    with torch.no_grad():
        for i in range(0, len(start_indices), clip_batch_size):
            batch_starts = start_indices[i:i + clip_batch_size]
            clips = []

            for start in batch_starts:
                clip_np = load_clip(
                    source_path=source_path,
                    input_type=input_type,
                    start=start,
                    clip_len=clip_len,
                    frame_size=frame_size,
                )

                # [T, H, W, C] -> [T, C, H, W]
                clip_tensor = torch.from_numpy(clip_np).permute(0, 3, 1, 2).float()
                clips.append(clip_tensor)

            clips = torch.stack(clips, dim=0).to(device)

            outputs = model(clips)

            # One anomaly score per clip
            scores = outputs["video_topk_scores"].detach().cpu().numpy()
            all_clip_scores.extend(scores.tolist())

    all_clip_scores = np.array(all_clip_scores)

    # Full-video score using top-k clips
    k = max(1, min(5, len(all_clip_scores)))
    topk_scores = np.sort(all_clip_scores)[-k:]
    video_score = float(np.mean(topk_scores))

    return video_score, len(start_indices), float(np.mean(all_clip_scores)), float(np.max(all_clip_scores))


def main():
    print("=" * 80)
    print("UCF-Crime Multi-Clip Full-Video Evaluation")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    clip_len = checkpoint.get("clip_len", 16)
    frame_size = checkpoint.get("frame_size", 224)
    feature_dim = checkpoint.get("feature_dim", 256)
    hidden_dim = checkpoint.get("hidden_dim", 256)
    top_k = checkpoint.get("top_k", 4)

    eval_stride = 64
    clip_batch_size = 16

    print("Checkpoint      :", CHECKPOINT_PATH)
    print("clip_len        :", clip_len)
    print("frame_size      :", frame_size)
    print("eval_stride     :", eval_stride)
    print("clip_batch_size :", clip_batch_size)

    model = HeteroVADNet(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        top_k=top_k,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    df = pd.read_csv(METADATA_PATH)
    test_df = df[(df["dataset_name"] == "ucfcrime") & (df["split"] == "test")].reset_index(drop=True)

    print("UCF-Crime test videos:", len(test_df))

    results = []

    for idx, row in test_df.iterrows():
        try:
            video_score, num_clips, mean_score, max_score = predict_video_score(
                model=model,
                row=row,
                device=device,
                clip_len=clip_len,
                frame_size=frame_size,
                eval_stride=eval_stride,
                clip_batch_size=clip_batch_size,
            )

            results.append({
                "video_id": row["video_id"],
                "anomaly_class": row["anomaly_class"],
                "label": int(row["video_label"]),
                "score_topk": video_score,
                "score_mean": mean_score,
                "score_max": max_score,
                "num_frames": int(row["num_frames"]),
                "num_clips": num_clips,
                "source_path": row["source_path"],
            })

            print(
                f"[{idx + 1:03d}/{len(test_df):03d}] "
                f"{row['video_id']} | "
                f"label={int(row['video_label'])} | "
                f"clips={num_clips} | "
                f"score={video_score:.4f}"
            )

        except Exception as e:
            print(f"FAILED: {row['video_id']} | Error: {e}")

    result_df = pd.DataFrame(results)

    labels = result_df["label"].values
    scores = result_df["score_topk"].values

    roc_auc = roc_auc_score(labels, scores)
    pr_auc = average_precision_score(labels, scores)

    pred_labels = (scores >= 0.5).astype(int)
    f1 = f1_score(labels, pred_labels)

    output_csv = RESULT_DIR / "ucf_hetero_v1_multiclip_video_level_results.csv"
    result_df.to_csv(output_csv, index=False)

    print("\nEvaluation completed.")
    print("=" * 80)
    print(f"ROC-AUC : {roc_auc:.4f}")
    print(f"PR-AUC  : {pr_auc:.4f}")
    print(f"F1@0.5  : {f1:.4f}")
    print("=" * 80)

    print("\nScore summary:")
    print(result_df.groupby("label")["score_topk"].describe())

    print("\nResults saved to:")
    print(output_csv)


if __name__ == "__main__":
    main()
