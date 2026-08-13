import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# Fig. 7: Threshold Sensitivity Analysis
# =========================

files = {
    "UCF-Crime": {
        "path": "./results/within_dataset/ucf_hetero_v1_frame_level_scores_labels.npz",
        "label_key": "frame_labels",
        "score_key": "frame_scores",
    },
    "UCSD": {
        "path": "./results/frame_level/ucsd_hetero_v1_frame_level_scores_labels.npz",
        "label_key": "labels",
        "score_key": "scores",
    },
    "ShanghaiTech": {
        "path": "./results/frame_level/shanghaitech_hetero_v1_frame_level_scores_labels.npz",
        "label_key": "labels",
        "score_key": "scores",
    },
}

thresholds = np.arange(0.0, 1.01, 0.01)

def compute_f1(labels, scores, threshold):
    labels = labels.astype(int)
    preds = (scores >= threshold).astype(int)

    tp = np.sum((preds == 1) & (labels == 1))
    fp = np.sum((preds == 1) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return precision, recall, f1

all_results = []

plt.figure(figsize=(7.8, 4.2))

for dataset_name, info in files.items():
    npz_path = Path(info["path"])
    data = np.load(npz_path, allow_pickle=True)

    labels = data[info["label_key"]].astype(int)
    scores = data[info["score_key"]].astype(float)

    scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)

    print("\nDataset:", dataset_name)
    print("Labels shape:", labels.shape)
    print("Scores shape:", scores.shape)
    print("Label distribution:", np.unique(labels, return_counts=True))
    print("Score range:", float(np.min(scores)), "to", float(np.max(scores)))

    f1_values = []
    precision_values = []
    recall_values = []

    for th in thresholds:
        precision, recall, f1 = compute_f1(labels, scores, th)
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

        all_results.append({
            "Dataset": dataset_name,
            "Threshold": th,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        })

    f1_values = np.array(f1_values)
    best_idx = int(np.argmax(f1_values))
    best_threshold = thresholds[best_idx]
    best_f1 = f1_values[best_idx]

    print("Best threshold:", round(float(best_threshold), 2))
    print("Best F1:", round(float(best_f1), 4))

    plt.plot(
        thresholds,
        f1_values,
        linewidth=2,
        marker="o",
        markersize=3,
        markevery=10,
        label=f"{dataset_name} (best={best_threshold:.2f}, F1={best_f1:.3f})"
    )

    plt.scatter(best_threshold, best_f1, s=45)

# =========================
# Plot formatting
# =========================
plt.xlabel("Decision threshold")
plt.ylabel("F1-score")
plt.title("Threshold Sensitivity Analysis")
plt.xlim(0, 1)
plt.ylim(0, 1.0)
plt.grid(True, linestyle="--", alpha=0.35)
plt.legend(fontsize=8, loc="best")
plt.tight_layout()

# =========================
# Save outputs
# =========================
output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)

png_path = output_dir / "threshold_sensitivity.png"
pdf_path = output_dir / "threshold_sensitivity.pdf"
csv_path = output_dir / "threshold_sensitivity_values.csv"

plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")

df = pd.DataFrame(all_results)
df.to_csv(csv_path, index=False)

plt.show()

print("\nSaved PNG:", png_path)
print("Saved PDF:", pdf_path)
print("Saved CSV:", csv_path)
