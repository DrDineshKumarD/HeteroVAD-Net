import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# Fig. 4: Video-Level Performance Comparison
# =========================

# Confirmed video-level results
data = {
    "Dataset": ["UCF-Crime", "XD-Violence", "UCSD"],

    "UCF-only V2 ROC-AUC": [0.8619, 0.5101, 0.6941],
    "Hetero V1 ROC-AUC":   [0.8537, 0.6295, 0.7185],

    "UCF-only V2 PR-AUC":  [0.8543, 0.6420, 0.7750],
    "Hetero V1 PR-AUC":    [0.8087, 0.7557, 0.7847],

    "UCF-only V2 F1@0.5":  [0.7581, 0.7248, 0.6286],
    "Hetero V1 F1@0.5":    [0.7688, 0.7230, 0.6286],
}

df = pd.DataFrame(data)

# Output folder
output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Plot settings
datasets = df["Dataset"].values
x = np.arange(len(datasets))
width = 0.35

metrics = [
    ("ROC-AUC", "UCF-only V2 ROC-AUC", "Hetero V1 ROC-AUC"),
    ("PR-AUC", "UCF-only V2 PR-AUC", "Hetero V1 PR-AUC"),
    ("F1@0.5", "UCF-only V2 F1@0.5", "Hetero V1 F1@0.5"),
]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)

for ax, (metric_name, ucf_col, hetero_col) in zip(axes, metrics):
    bars1 = ax.bar(x - width / 2, df[ucf_col], width, label="UCF-only V2")
    bars2 = ax.bar(x + width / 2, df[hetero_col], width, label="Hetero V1")

    ax.set_title(metric_name)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.015,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=8
            )

axes[0].set_ylabel("Score")
axes[0].legend(loc="lower left", fontsize=8)

fig.suptitle("Video-Level Performance Comparison", fontsize=13)
plt.tight_layout()

# Save figure
png_path = output_dir / "video_level_comparison.png"
pdf_path = output_dir / "video_level_comparison.pdf"

plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.show()

print("Saved PNG:", png_path)
print("Saved PDF:", pdf_path)
