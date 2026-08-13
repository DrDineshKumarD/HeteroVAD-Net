from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCORE_PATH = PROJECT_ROOT / "results" / "within_dataset" / "ucf_frame_level_scores_labels.npz"
VIDEO_SUMMARY_PATH = PROJECT_ROOT / "results" / "within_dataset" / "ucf_frame_level_video_summary.csv"


def minmax_normalize(x):
    x = np.asarray(x, dtype=np.float32)
    mn = float(x.min())
    mx = float(x.max())

    if mx - mn < 1e-8:
        return np.zeros_like(x)

    return (x - mn) / (mx - mn)


def evaluate_scores(labels, scores, name):
    roc_auc = roc_auc_score(labels, scores)
    pr_auc = average_precision_score(labels, scores)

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

    preds_05 = (scores >= 0.5).astype(np.int32)

    f1_05 = f1_score(labels, preds_05, zero_division=0)
    precision_05 = precision_score(labels, preds_05, zero_division=0)
    recall_05 = recall_score(labels, preds_05, zero_division=0)

    print("=" * 80)
    print(name)
    print("=" * 80)
    print(f"ROC-AUC          : {roc_auc:.4f}")
    print(f"PR-AUC           : {pr_auc:.4f}")
    print(f"F1@0.5           : {f1_05:.4f}")
    print(f"Precision@0.5    : {precision_05:.4f}")
    print(f"Recall@0.5       : {recall_05:.4f}")
    print()
    print(f"Best F1          : {best_f1:.4f}")
    print(f"Best threshold   : {best_threshold:.2f}")
    print(f"Best precision   : {best_precision:.4f}")
    print(f"Best recall      : {best_recall:.4f}")
    print()
    print("Score summary:")
    print(pd.DataFrame({"label": labels, "score": scores}).groupby("label")["score"].describe())
    print()

    return {
        "name": name,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1_05": f1_05,
        "precision_05": precision_05,
        "recall_05": recall_05,
        "best_f1": best_f1,
        "best_threshold": best_threshold,
        "best_precision": best_precision,
        "best_recall": best_recall,
    }


def per_video_minmax(labels, scores, video_summary):
    normalized_scores = np.zeros_like(scores, dtype=np.float32)

    start = 0

    for _, row in video_summary.iterrows():
        num_frames = int(row["num_frames"])
        end = start + num_frames

        video_scores = scores[start:end]
        normalized_scores[start:end] = minmax_normalize(video_scores)

        start = end

    return normalized_scores


def main():
    if not SCORE_PATH.exists():
        raise FileNotFoundError(f"Score file not found: {SCORE_PATH}")

    if not VIDEO_SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Video summary file not found: {VIDEO_SUMMARY_PATH}")

    data = np.load(SCORE_PATH)
    labels = data["frame_labels"].astype(np.int32)
    raw_scores = data["frame_scores"].astype(np.float32)

    video_summary = pd.read_csv(VIDEO_SUMMARY_PATH)

    print("Loaded frame scores:")
    print("  Labels shape:", labels.shape)
    print("  Scores shape:", raw_scores.shape)
    print("  Total videos:", len(video_summary))
    print()

    print("Frame label count:")
    unique, counts = np.unique(labels, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  Label {u}: {c}")
    print()

    results = []

    # 1. Raw model scores
    results.append(evaluate_scores(labels, raw_scores, "Raw frame scores"))

    # 2. Global min-max normalized scores
    global_norm_scores = minmax_normalize(raw_scores)
    results.append(evaluate_scores(labels, global_norm_scores, "Global min-max normalized scores"))

    # 3. Per-video min-max normalized scores
    per_video_norm_scores = per_video_minmax(labels, raw_scores, video_summary)
    results.append(evaluate_scores(labels, per_video_norm_scores, "Per-video min-max normalized scores"))

    result_df = pd.DataFrame(results)

    output_csv = PROJECT_ROOT / "results" / "within_dataset" / "ucf_frame_score_analysis.csv"
    result_df.to_csv(output_csv, index=False)

    print("=" * 80)
    print("Final comparison")
    print("=" * 80)
    print(result_df)

    print("\nSaved analysis to:")
    print(output_csv)


if __name__ == "__main__":
    main()
