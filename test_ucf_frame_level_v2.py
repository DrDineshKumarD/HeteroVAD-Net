import sys
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

import torch
import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.datasets.unified_clip_constructor import load_clip
from src.models.heterovad_net import HeteroVADNet


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"

CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

UCF_ROOT = Path(config["datasets"]["ucfcrime"])

ANNOTATION_PATH = (
    UCF_ROOT / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
)

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "ucf_balanced_best.pth"

RESULT_DIR = PROJECT_ROOT / "results" / "within_dataset"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def clean_video_id(name):
    name = str(name).strip()
    name = Path(name).stem
    return name


def parse_ucf_temporal_annotations(annotation_path):
    annotations = {}

    with open(annotation_path, "r") as f:
        for line in f:
            line = line.strip()

            if line == "":
                continue

            parts = line.split()

            if len(parts) < 5:
                continue

            video_id = clean_video_id(parts[0])

            numbers = []
            for item in parts[1:]:
                try:
                    numbers.append(int(float(item)))
                except ValueError:
                    pass

            intervals = []

            for i in range(0, len(numbers), 2):
                if i + 1 >= len(numbers):
                    break

                start = numbers[i]
                end = numbers[i + 1]

                if start < 0 or end < 0:
                    continue

                if end <= start:
                    continue

                intervals.append((start, end))

            annotations[video_id] = intervals

    return annotations


def make_frame_labels(num_frames, intervals):
    labels = np.zeros(num_frames, dtype=np.int8)

    for start, end in intervals:
        start = max(0, int(start))
        end = min(num_frames - 1, int(end))

        if end > start:
            labels[start:end + 1] = 1

    return labels


def generate_start_indices(num_frames, clip_len, stride):
    num_frames = int(num_frames)

    if num_frames <= clip_len:
        return [0]

    starts = list(range(0, num_frames - clip_len + 1, stride))

    last_start = num_frames - clip_len
    if starts[-1] != last_start:
        starts.append(last_start)

    return starts


def find_best_threshold(labels, scores):
    thresholds = np.linspace(0.0, 1.0, 101)

    best_f1 = -1.0
    best_threshold = 0.5
    best_precision = 0.0
    best_recall = 0.0

    for th in thresholds:
        preds = (scores >= th).astype(np.int32)

        f1 = f1_score(labels, preds, zero_division=0)
        precision = precision_score(labels, preds, zero_division=0)
        recall = recall_score(labels, preds, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = th
            best_precision = precision
            best_recall = recall

    return best_threshold, best_f1, best_precision, best_recall


def predict_frame_scores_for_video_v2(
    model,
    row,
    device,
    clip_len=16,
    frame_size=224,
    eval_stride=16,
    clip_batch_size=32,
):
    source_path = row["source_path"]
    input_type = row["input_type"]
    num_frames = int(row["num_frames"])

    start_indices = generate_start_indices(
        num_frames=num_frames,
        clip_len=clip_len,
        stride=eval_stride,
    )

    frame_score_sum = np.zeros(num_frames, dtype=np.float32)
    frame_score_count = np.zeros(num_frames, dtype=np.float32)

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

            # IMPORTANT:
            # clip_scores shape: [batch_size, clip_len]
            # This gives one anomaly score for each frame inside the clip.
            batch_frame_scores = outputs["clip_scores"].detach().cpu().numpy()

            for start, score_sequence in zip(batch_starts, batch_frame_scores):
                for offset, score in enumerate(score_sequence):
                    frame_index = start + offset

                    if frame_index < num_frames:
                        frame_score_sum[frame_index] += float(score)
                        frame_score_count[frame_index] += 1.0

    covered = frame_score_count > 0

    if covered.sum() == 0:
        frame_scores = np.zeros(num_frames, dtype=np.float32)
    else:
        frame_scores = np.zeros(num_frames, dtype=np.float32)
        frame_scores[covered] = frame_score_sum[covered] / frame_score_count[covered]

        # Forward fill uncovered frames
        last_value = frame_scores[covered][0]
        for i in range(num_frames):
            if covered[i]:
                last_value = frame_scores[i]
            else:
                frame_scores[i] = last_value

        # Backward fill uncovered starting frames
        next_value = frame_scores[covered][-1]
        for i in range(num_frames - 1, -1, -1):
            if covered[i]:
                next_value = frame_scores[i]
            else:
                frame_scores[i] = next_value

    return frame_scores, len(start_indices)


def main():
    print("=" * 80)
    print("UCF-Crime Frame-Level Evaluation V2")
    print("Using outputs['clip_scores'] instead of outputs['video_topk_scores']")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    if not ANNOTATION_PATH.exists():
        raise FileNotFoundError(f"Annotation file not found: {ANNOTATION_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    clip_len = checkpoint.get("clip_len", 16)
    frame_size = checkpoint.get("frame_size", 224)
    feature_dim = checkpoint.get("feature_dim", 256)
    hidden_dim = checkpoint.get("hidden_dim", 256)
    top_k = checkpoint.get("top_k", 4)

    eval_stride = 16
    clip_batch_size = 32

    print("Checkpoint      :", CHECKPOINT_PATH)
    print("clip_len        :", clip_len)
    print("frame_size      :", frame_size)
    print("eval_stride     :", eval_stride)
    print("clip_batch_size :", clip_batch_size)

    annotations = parse_ucf_temporal_annotations(ANNOTATION_PATH)

    model = HeteroVADNet(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        top_k=top_k,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    df = pd.read_csv(METADATA_PATH)

    test_df = df[
        (df["dataset_name"] == "ucfcrime") &
        (df["split"] == "test")
    ].reset_index(drop=True)

    print("UCF-Crime test videos:", len(test_df))

    all_frame_labels = []
    all_frame_scores = []
    video_results = []

    for idx, row in test_df.iterrows():
        video_id = row["video_id"]
        num_frames = int(row["num_frames"])
        video_label = int(row["video_label"])

        intervals = annotations.get(video_id, [])

        if video_label == 0:
            intervals = []

        frame_labels = make_frame_labels(num_frames, intervals)

        frame_scores, num_clips = predict_frame_scores_for_video_v2(
            model=model,
            row=row,
            device=device,
            clip_len=clip_len,
            frame_size=frame_size,
            eval_stride=eval_stride,
            clip_batch_size=clip_batch_size,
        )

        all_frame_labels.append(frame_labels)
        all_frame_scores.append(frame_scores)

        video_results.append({
            "video_id": video_id,
            "anomaly_class": row["anomaly_class"],
            "video_label": video_label,
            "num_frames": num_frames,
            "num_clips": num_clips,
            "anomaly_frames": int(frame_labels.sum()),
            "mean_score": float(frame_scores.mean()),
            "max_score": float(frame_scores.max()),
        })

        print(
            f"[{idx + 1:03d}/{len(test_df):03d}] "
            f"{video_id} | "
            f"label={video_label} | "
            f"frames={num_frames} | "
            f"anomaly_frames={int(frame_labels.sum())} | "
            f"clips={num_clips} | "
            f"mean_score={float(frame_scores.mean()):.4f} | "
            f"max_score={float(frame_scores.max()):.4f}"
        )

    all_frame_labels = np.concatenate(all_frame_labels)
    all_frame_scores = np.concatenate(all_frame_scores)

    frame_roc_auc = roc_auc_score(all_frame_labels, all_frame_scores)
    frame_pr_auc = average_precision_score(all_frame_labels, all_frame_scores)

    pred_05 = (all_frame_scores >= 0.5).astype(np.int32)

    frame_f1_05 = f1_score(all_frame_labels, pred_05, zero_division=0)
    frame_precision_05 = precision_score(all_frame_labels, pred_05, zero_division=0)
    frame_recall_05 = recall_score(all_frame_labels, pred_05, zero_division=0)

    best_threshold, best_f1, best_precision, best_recall = find_best_threshold(
        all_frame_labels,
        all_frame_scores,
    )

    video_result_df = pd.DataFrame(video_results)

    output_video_csv = RESULT_DIR / "ucf_frame_level_v2_video_summary.csv"
    video_result_df.to_csv(output_video_csv, index=False)

    output_npz = RESULT_DIR / "ucf_frame_level_v2_scores_labels.npz"
    np.savez_compressed(
        output_npz,
        frame_labels=all_frame_labels,
        frame_scores=all_frame_scores,
    )

    print("\nFrame-level V2 evaluation completed.")
    print("=" * 80)
    print(f"Frame ROC-AUC     : {frame_roc_auc:.4f}")
    print(f"Frame PR-AUC      : {frame_pr_auc:.4f}")
    print(f"Frame F1@0.5      : {frame_f1_05:.4f}")
    print(f"Precision@0.5     : {frame_precision_05:.4f}")
    print(f"Recall@0.5        : {frame_recall_05:.4f}")
    print()
    print(f"Best F1           : {best_f1:.4f}")
    print(f"Best threshold    : {best_threshold:.2f}")
    print(f"Best precision    : {best_precision:.4f}")
    print(f"Best recall       : {best_recall:.4f}")
    print("=" * 80)

    print("\nFrame label count:")
    unique, counts = np.unique(all_frame_labels, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Label {u}: {c}")

    print("\nScore summary:")
    print(pd.DataFrame({
        "label": all_frame_labels,
        "score": all_frame_scores,
    }).groupby("label")["score"].describe())

    print("\nVideo summary saved to:")
    print(output_video_csv)

    print("\nFrame scores and labels saved to:")
    print(output_npz)


if __name__ == "__main__":
    main()
