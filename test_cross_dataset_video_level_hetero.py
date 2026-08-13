import sys
from pathlib import Path
import argparse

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

RESULT_DIR = PROJECT_ROOT / "results" / "cross_dataset"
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
    eval_stride=128,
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

                clip_tensor = torch.from_numpy(clip_np).permute(0, 3, 1, 2).float()
                clips.append(clip_tensor)

            clips = torch.stack(clips, dim=0).to(device)

            outputs = model(clips)

            scores = outputs["video_topk_scores"].detach().cpu().numpy()
            all_clip_scores.extend(scores.tolist())

    all_clip_scores = np.array(all_clip_scores, dtype=np.float32)

    k = max(1, min(5, len(all_clip_scores)))
    topk_scores = np.sort(all_clip_scores)[-k:]

    video_score_topk = float(np.mean(topk_scores))
    video_score_mean = float(np.mean(all_clip_scores))
    video_score_max = float(np.max(all_clip_scores))

    return video_score_topk, video_score_mean, video_score_max, len(start_indices)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["xdviolence", "ucsd", "shanghaitech", "avenue"],
        help="Dataset name to evaluate.",
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "test"],
        help="Dataset split to evaluate.",
    )

    parser.add_argument(
        "--eval_stride",
        type=int,
        default=128,
        help="Stride between evaluation clips.",
    )

    parser.add_argument(
        "--max_videos",
        type=int,
        default=-1,
        help="Use a small number for testing. Use -1 for all videos.",
    )

    args = parser.parse_args()

    print("=" * 80)
    print("Cross-Dataset Video-Level Evaluation")
    print("=" * 80)
    print("Dataset     :", args.dataset)
    print("Split       :", args.split)
    print("Eval stride :", args.eval_stride)
    print("Max videos  :", args.max_videos)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device      :", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    clip_len = checkpoint.get("clip_len", 16)
    frame_size = checkpoint.get("frame_size", 224)
    feature_dim = checkpoint.get("feature_dim", 256)
    hidden_dim = checkpoint.get("hidden_dim", 256)
    top_k = checkpoint.get("top_k", 4)

    print("Checkpoint  :", CHECKPOINT_PATH)
    print("clip_len    :", clip_len)
    print("frame_size  :", frame_size)

    model = HeteroVADNet(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        top_k=top_k,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    df = pd.read_csv(METADATA_PATH)

    test_df = df[
        (df["dataset_name"] == args.dataset) &
        (df["split"] == args.split)
    ].reset_index(drop=True)

    if args.max_videos > 0:
        test_df = test_df.head(args.max_videos).reset_index(drop=True)

    print("Videos found:", len(test_df))

    print("\nLabel count:")
    print(test_df["video_label"].value_counts())

    results = []

    for idx, row in test_df.iterrows():
        try:
            score_topk, score_mean, score_max, num_clips = predict_video_score(
                model=model,
                row=row,
                device=device,
                clip_len=clip_len,
                frame_size=frame_size,
                eval_stride=args.eval_stride,
                clip_batch_size=16,
            )

            results.append({
                "dataset_name": row["dataset_name"],
                "video_id": row["video_id"],
                "scene_id": row["scene_id"],
                "anomaly_class": row["anomaly_class"],
                "supervision_type": row["supervision_type"],
                "label": int(row["video_label"]),
                "score_topk": score_topk,
                "score_mean": score_mean,
                "score_max": score_max,
                "num_frames": int(row["num_frames"]),
                "num_clips": num_clips,
                "source_path": row["source_path"],
            })

            print(
                f"[{idx + 1:04d}/{len(test_df):04d}] "
                f"{row['video_id']} | "
                f"label={int(row['video_label'])} | "
                f"clips={num_clips} | "
                f"score={score_topk:.4f}"
            )

        except Exception as e:
            print(f"FAILED: {row['video_id']} | Error: {e}")

    result_df = pd.DataFrame(results)

    output_csv = RESULT_DIR / f"{args.dataset}_ucftrained_video_level_results.csv"
    result_df.to_csv(output_csv, index=False)

    print("\nEvaluation completed.")
    print("=" * 80)

    if len(result_df) == 0:
        print("No successful predictions.")
        return

    labels = result_df["label"].values
    scores = result_df["score_topk"].values

    unique_labels = np.unique(labels)

    if len(unique_labels) >= 2:
        roc_auc = roc_auc_score(labels, scores)
        pr_auc = average_precision_score(labels, scores)

        pred_labels = (scores >= 0.5).astype(int)
        f1 = f1_score(labels, pred_labels)

        print(f"ROC-AUC : {roc_auc:.4f}")
        print(f"PR-AUC  : {pr_auc:.4f}")
        print(f"F1@0.5  : {f1:.4f}")
    else:
        print("ROC-AUC / PR-AUC not computed because only one class is present.")
        print("Unique labels:", unique_labels)

    print("\nScore summary:")
    print(result_df.groupby("label")["score_topk"].describe())

    print("\nResults saved to:")
    print(output_csv)


if __name__ == "__main__":
    main()
