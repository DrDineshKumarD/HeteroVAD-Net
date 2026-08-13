from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import scipy.io
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score

from src.models.heterovad_net import HeteroVADNet
from src.datasets.unified_clip_constructor import load_clip


PROJECT_ROOT = Path(__file__).resolve().parent
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "hetero_multidataset_v1_best.pth"

OUT_DIR = PROJECT_ROOT / "results" / "frame_level"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "avenue_hetero_v1_frame_level_video_summary.csv"
OUT_NPZ = OUT_DIR / "avenue_hetero_v1_frame_level_scores_labels.npz"


def build_avenue_frame_labels(annotation_path, num_frames):
    mat = scipy.io.loadmat(str(annotation_path))
    vol = mat["vol"]

    # Avenue vol shape is usually [H, W, T]
    if vol.ndim != 3:
        raise ValueError(f"Unexpected Avenue vol shape: {vol.shape}")

    if vol.shape[2] == num_frames:
        labels = (vol.max(axis=(0, 1)) > 0).astype(np.int64)
    elif vol.shape[0] == num_frames:
        labels = (vol.max(axis=(1, 2)) > 0).astype(np.int64)
    else:
        raise ValueError(f"Cannot match vol shape {vol.shape} with num_frames={num_frames}")

    if len(labels) > num_frames:
        labels = labels[:num_frames]
    elif len(labels) < num_frames:
        pad = np.zeros(num_frames - len(labels), dtype=np.int64)
        labels = np.concatenate([labels, pad])

    return labels


def make_start_indices(num_frames, clip_len, stride):
    if num_frames <= clip_len:
        return [0]

    starts = list(range(0, num_frames - clip_len + 1, stride))
    last_start = num_frames - clip_len

    if starts[-1] != last_start:
        starts.append(last_start)

    return starts


@torch.no_grad()
def predict_frame_scores(model, row, device, clip_len, frame_size, eval_stride, clip_batch_size):
    num_frames = int(row["num_frames"])
    source_path = row["source_path"]
    input_type = row["input_type"]

    frame_score_sum = np.zeros(num_frames, dtype=np.float32)
    frame_score_count = np.zeros(num_frames, dtype=np.float32)

    starts = make_start_indices(num_frames, clip_len, eval_stride)

    clips = []
    clip_starts = []

    for start in starts:
        clip = load_clip(
            source_path=source_path,
            input_type=input_type,
            start=start,
            clip_len=clip_len,
            frame_size=frame_size,
        )

        clip = torch.from_numpy(clip).permute(0, 3, 1, 2).float()
        clips.append(clip)
        clip_starts.append(start)

        if len(clips) == clip_batch_size:
            batch = torch.stack(clips, dim=0).to(device)
            outputs = model(batch)
            scores = outputs["clip_scores"].detach().cpu().numpy()

            for b, s in enumerate(clip_starts):
                end = min(s + clip_len, num_frames)
                valid_len = end - s
                frame_score_sum[s:end] += scores[b, :valid_len]
                frame_score_count[s:end] += 1.0

            clips = []
            clip_starts = []

    if len(clips) > 0:
        batch = torch.stack(clips, dim=0).to(device)
        outputs = model(batch)
        scores = outputs["clip_scores"].detach().cpu().numpy()

        for b, s in enumerate(clip_starts):
            end = min(s + clip_len, num_frames)
            valid_len = end - s
            frame_score_sum[s:end] += scores[b, :valid_len]
            frame_score_count[s:end] += 1.0

    frame_score_count[frame_score_count == 0] = 1.0
    frame_scores = frame_score_sum / frame_score_count

    return frame_scores, len(starts)


def main():
    print("=" * 80)
    print("Avenue Frame-Level Evaluation - Hetero V1")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    clip_len = int(checkpoint.get("clip_len", 16))
    frame_size = int(checkpoint.get("frame_size", 224))

    eval_stride = 8
    clip_batch_size = 4

    print(f"Checkpoint      : {CHECKPOINT_PATH}")
    print(f"clip_len        : {clip_len}")
    print(f"frame_size      : {frame_size}")
    print(f"eval_stride     : {eval_stride}")
    print(f"clip_batch_size : {clip_batch_size}")

    model = HeteroVADNet(feature_dim=256, hidden_dim=256, top_k=4)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    df = pd.read_csv(METADATA_PATH)
    df = df[(df["dataset_name"] == "avenue") & (df["split"] == "test")].reset_index(drop=True)

    print(f"Avenue test videos: {len(df)}")

    all_scores = []
    all_labels = []
    summary_rows = []

    for idx, row in df.iterrows():
        video_id = row["video_id"]
        num_frames = int(row["num_frames"])

        gt_labels = build_avenue_frame_labels(row["annotation_path"], num_frames)

        frame_scores, num_clips = predict_frame_scores(
            model=model,
            row=row,
            device=device,
            clip_len=clip_len,
            frame_size=frame_size,
            eval_stride=eval_stride,
            clip_batch_size=clip_batch_size,
        )

        usable_len = min(len(gt_labels), len(frame_scores))
        gt_labels = gt_labels[:usable_len]
        frame_scores = frame_scores[:usable_len]

        all_labels.append(gt_labels)
        all_scores.append(frame_scores)

        anomaly_frames = int(gt_labels.sum())
        mean_score = float(frame_scores.mean())
        max_score = float(frame_scores.max())

        print(
            f"[{idx+1:03d}/{len(df):03d}] {video_id} | "
            f"frames={usable_len} | anomaly_frames={anomaly_frames} | "
            f"clips={num_clips} | mean_score={mean_score:.4f} | max_score={max_score:.4f}"
        )

        summary_rows.append({
            "video_id": video_id,
            "num_frames": usable_len,
            "anomaly_frames": anomaly_frames,
            "num_clips": num_clips,
            "mean_score": mean_score,
            "max_score": max_score,
        })

    all_labels = np.concatenate(all_labels)
    all_scores = np.concatenate(all_scores)

    roc_auc = roc_auc_score(all_labels, all_scores)
    pr_auc = average_precision_score(all_labels, all_scores)

    pred_05 = (all_scores >= 0.5).astype(np.int64)
    f1_05 = f1_score(all_labels, pred_05)
    precision_05 = precision_score(all_labels, pred_05, zero_division=0)
    recall_05 = recall_score(all_labels, pred_05, zero_division=0)

    thresholds = np.linspace(0.01, 0.99, 99)
    best = {
        "threshold": 0.5,
        "f1": f1_05,
        "precision": precision_05,
        "recall": recall_05,
    }

    for th in thresholds:
        pred = (all_scores >= th).astype(np.int64)
        f1 = f1_score(all_labels, pred)
        precision = precision_score(all_labels, pred, zero_division=0)
        recall = recall_score(all_labels, pred, zero_division=0)

        if f1 > best["f1"]:
            best = {
                "threshold": float(th),
                "f1": float(f1),
                "precision": float(precision),
                "recall": float(recall),
            }

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_CSV, index=False)

    np.savez_compressed(
        OUT_NPZ,
        labels=all_labels,
        scores=all_scores,
    )

    print("\n" + "=" * 80)
    print("Avenue Frame-Level Evaluation Completed")
    print("=" * 80)
    print(f"Total frames        : {len(all_labels)}")
    print(f"Normal frames       : {int((all_labels == 0).sum())}")
    print(f"Anomaly frames      : {int((all_labels == 1).sum())}")
    print(f"Frame ROC-AUC       : {roc_auc:.4f}")
    print(f"Frame PR-AUC        : {pr_auc:.4f}")
    print(f"F1@0.5              : {f1_05:.4f}")
    print(f"Precision@0.5       : {precision_05:.4f}")
    print(f"Recall@0.5          : {recall_05:.4f}")
    print(f"Best F1             : {best['f1']:.4f}")
    print(f"Best threshold      : {best['threshold']:.2f}")
    print(f"Best precision      : {best['precision']:.4f}")
    print(f"Best recall         : {best['recall']:.4f}")
    print("=" * 80)

    print("\nSaved files:")
    print(OUT_CSV)
    print(OUT_NPZ)


if __name__ == "__main__":
    main()
