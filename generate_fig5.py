import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# Fig. 5: Frame-Level Anomaly Score Timeline
# =========================

npz_path = Path("./results/within_dataset/ucf_hetero_v1_frame_level_scores_labels.npz")

data = np.load(npz_path, allow_pickle=True)

labels = data["frame_labels"].astype(int)
scores = data["frame_scores"].astype(float)

print("Loaded:", npz_path)
print("Labels shape:", labels.shape)
print("Scores shape:", scores.shape)
print("Label values:", np.unique(labels, return_counts=True))

# =========================
# Find abnormal intervals
# =========================
abnormal = labels > 0

if abnormal.sum() == 0:
    raise ValueError("No abnormal frames found in frame_labels.")

# Find continuous abnormal segments
padded = np.r_[False, abnormal, False]
changes = np.diff(padded.astype(int))
starts = np.where(changes == 1)[0]
ends = np.where(changes == -1)[0] - 1

segments = []
for s, e in zip(starts, ends):
    length = e - s + 1
    if length >= 30:  # ignore very tiny abnormal segments
        seg_scores = scores[s:e + 1]
        max_score = float(np.max(seg_scores))
        mean_score = float(np.mean(seg_scores))
        segments.append((s, e, length, max_score, mean_score))

if len(segments) == 0:
    raise ValueError("No valid abnormal segment found.")

# Select segment with highest maximum anomaly score
segments = sorted(segments, key=lambda x: x[3], reverse=True)
seg_start, seg_end, seg_len, seg_max, seg_mean = segments[0]

print("Selected abnormal segment:")
print("Start:", seg_start)
print("End:", seg_end)
print("Length:", seg_len)
print("Max score:", seg_max)
print("Mean score:", seg_mean)

# =========================
# Select plotting window
# =========================
padding = 800
max_window = 5000

peak_frame = seg_start + int(np.argmax(scores[seg_start:seg_end + 1]))

view_start = max(0, peak_frame - max_window // 2)
view_end = min(len(scores), view_start + max_window)

# Ensure abnormal segment is included as much as possible
if seg_start < view_start:
    view_start = max(0, seg_start - padding)
    view_end = min(len(scores), view_start + max_window)

if seg_end > view_end:
    view_end = min(len(scores), seg_end + padding)
    view_start = max(0, view_end - max_window)

plot_scores = scores[view_start:view_end]
plot_labels = labels[view_start:view_end]
frames = np.arange(view_start, view_end)

# Smooth score curve for better visualization
smooth_window = 25
kernel = np.ones(smooth_window) / smooth_window
smooth_scores = np.convolve(plot_scores, kernel, mode="same")

# =========================
# Plot figure
# =========================
plt.figure(figsize=(8.5, 3.2))

plt.plot(
    frames,
    plot_scores,
    linewidth=0.8,
    alpha=0.45,
    label="Predicted anomaly score"
)

plt.plot(
    frames,
    smooth_scores,
    linewidth=1.8,
    label="Smoothed anomaly score"
)

plt.fill_between(
    frames,
    0,
    1,
    where=plot_labels > 0,
    alpha=0.22,
    label="Ground-truth abnormal interval"
)

plt.xlabel("Frame index")
plt.ylabel("Anomaly score")
plt.ylim(0, 1.05)
plt.title("Frame-Level Anomaly Score Timeline on UCF-Crime")
plt.grid(axis="y", linestyle="--", alpha=0.35)
plt.legend(loc="upper right", fontsize=8)
plt.tight_layout()

# =========================
# Save figure
# =========================
output_dir = Path("figures")
output_dir.mkdir(parents=True, exist_ok=True)

png_path = output_dir / "frame_score_timeline.png"
pdf_path = output_dir / "frame_score_timeline.pdf"

plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.show()

print("Saved PNG:", png_path)
print("Saved PDF:", pdf_path)
