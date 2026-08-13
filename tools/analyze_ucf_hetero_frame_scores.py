from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

NPZ_PATH = PROJECT_ROOT / "results" / "within_dataset" / "ucf_hetero_v1_frame_level_scores_labels.npz"
OUT_CSV = PROJECT_ROOT / "results" / "within_dataset" / "ucf_hetero_v1_frame_score_analysis.csv"

data = np.load(NPZ_PATH)

print("=" * 80)
print("UCF Hetero V1 Frame Score Analysis")
print("=" * 80)

print("NPZ file:")
print(NPZ_PATH)

print("\nAvailable keys:")
print(data.files)

# Automatically detect label and score arrays
label_key = None
score_key = None

possible_label_keys = ["labels", "all_labels", "frame_labels", "y_true", "gt_labels"]
possible_score_keys = ["scores", "all_scores", "frame_scores", "y_scores", "pred_scores"]


for k in possible_label_keys:
    if k in data.files:
        label_key = k
        break

for k in possible_score_keys:
    if k in data.files:
        score_key = k
        break

# Fallback: choose arrays based on integer/binary label style
if label_key is None or score_key is None:
    for k in data.files:
        arr = data[k]
        if arr.ndim == 1:
            unique_vals = np.unique(arr[:min(len(arr), 10000)])
            if set(unique_vals.tolist()).issubset({0, 1, 0.0, 1.0}):
                label_key = k
            else:
                score_key = k

if label_key is None or score_key is None:
    raise KeyError(
        f"Could not automatically find label/score keys. Available keys: {data.files}"
    )

labels = data[label_key].astype(np.int64)
scores = data[score_key].astype(np.float32)

print(f"\nUsing label key: {label_key}")
print(f"Using score key: {score_key}")

print(f"\nLabels shape: {labels.shape}")
print(f"Scores shape: {scores.shape}")

if labels.shape != scores.shape:
    min_len = min(len(labels), len(scores))
    labels = labels[:min_len]
    scores = scores[:min_len]
    print(f"Trimmed both arrays to length: {min_len}")

print("\nFrame label count:")
print(f"  Label 0: {(labels == 0).sum()}")
print(f"  Label 1: {(labels == 1).sum()}")

roc_auc = roc_auc_score(labels, scores)
pr_auc = average_precision_score(labels, scores)

pred_05 = (scores >= 0.5).astype(np.int64)
f1_05 = f1_score(labels, pred_05)
precision_05 = precision_score(labels, pred_05, zero_division=0)
recall_05 = recall_score(labels, pred_05, zero_division=0)

best = {
    "threshold": 0.5,
    "f1": f1_05,
    "precision": precision_05,
    "recall": recall_05,
}

rows = []

for th in np.linspace(0.01, 0.99, 99):
    pred = (scores >= th).astype(np.int64)

    f1 = f1_score(labels, pred)
    precision = precision_score(labels, pred, zero_division=0)
    recall = recall_score(labels, pred, zero_division=0)

    rows.append({
        "threshold": round(float(th), 2),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    })

    if f1 > best["f1"]:
        best = {
            "threshold": float(th),
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
        }

pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

print("\nRaw frame scores:")
print(f"ROC-AUC          : {roc_auc:.4f}")
print(f"PR-AUC           : {pr_auc:.4f}")
print(f"F1@0.5           : {f1_05:.4f}")
print(f"Precision@0.5    : {precision_05:.4f}")
print(f"Recall@0.5       : {recall_05:.4f}")

print("\nBest threshold analysis:")
print(f"Best F1          : {best['f1']:.4f}")
print(f"Best threshold   : {best['threshold']:.2f}")
print(f"Best precision   : {best['precision']:.4f}")
print(f"Best recall      : {best['recall']:.4f}")

print("\nSaved:")
print(OUT_CSV)
print("=" * 80)
