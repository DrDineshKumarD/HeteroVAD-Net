import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import cv2

# =========================
# Fig. 6: Cleaner Qualitative Localization Examples
# =========================

DATASETS = {
    "UCF-Crime": {
        "summary": "results/within_dataset/ucf_hetero_v1_frame_level_video_summary.csv",
        "metadata": "data/metadata/metadata_ucfcrime.csv",
        "npz": "results/within_dataset/ucf_hetero_v1_frame_level_scores_labels.npz",
        "label_key": "frame_labels",
        "score_key": "frame_scores",
        "split": "test",
    },
    "UCSD": {
        "summary": "results/frame_level/ucsd_hetero_v1_frame_level_video_summary.csv",
        "metadata": "data/metadata/metadata_ucsd.csv",
        "npz": "results/frame_level/ucsd_hetero_v1_frame_level_scores_labels.npz",
        "label_key": "labels",
        "score_key": "scores",
        "split": "test",
    },
    "ShanghaiTech": {
        "summary": "results/frame_level/shanghaitech_hetero_v1_frame_level_video_summary.csv",
        "metadata": "data/metadata/metadata_shanghaitech.csv",
        "npz": "results/frame_level/shanghaitech_hetero_v1_frame_level_scores_labels.npz",
        "label_key": "labels",
        "score_key": "scores",
        "split": "test",
    },
}

OUTPUT_DIR = Path("figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_FRAMES_PER_ROW = 5


def read_image_from_frame_folder(folder_path, frame_idx):
    folder_path = Path(folder_path)
    image_files = sorted(
        list(folder_path.glob("*.jpg")) +
        list(folder_path.glob("*.png")) +
        list(folder_path.glob("*.bmp")) +
        list(folder_path.glob("*.tif"))
    )

    if len(image_files) == 0:
        raise FileNotFoundError(f"No image files found in {folder_path}")

    frame_idx = int(np.clip(frame_idx, 0, len(image_files) - 1))
    img = Image.open(image_files[frame_idx]).convert("RGB")
    return np.array(img)


def read_image_from_video(video_path, frame_idx):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    frame_idx = int(max(0, frame_idx))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise RuntimeError(f"Cannot read frame {frame_idx} from {video_path}")

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame


def read_frame(source_path, input_type, frame_idx):
    if input_type == "frame_folder":
        return read_image_from_frame_folder(source_path, frame_idx)
    elif input_type == "video":
        return read_image_from_video(source_path, frame_idx)
    else:
        raise ValueError(f"Unknown input_type: {input_type}")


def prepare_dataset_table(cfg):
    summary = pd.read_csv(cfg["summary"])
    metadata = pd.read_csv(cfg["metadata"])

    if "split" in metadata.columns:
        metadata = metadata[metadata["split"] == cfg["split"]].copy()

    metadata = metadata[["video_id", "source_path", "input_type"]].drop_duplicates("video_id")
    df = summary.merge(metadata, on="video_id", how="left")

    df["start_idx"] = df["num_frames"].cumsum() - df["num_frames"]
    df["end_idx"] = df["start_idx"] + df["num_frames"]

    return df


def select_clear_frames(local_scores, local_labels):
    local_scores = np.asarray(local_scores)
    local_labels = np.asarray(local_labels)

    n = len(local_scores)
    frame_indices = np.arange(n)

    abnormal_idx = np.where(local_labels > 0)[0]
    normal_idx = np.where(local_labels == 0)[0]

    if len(abnormal_idx) < 3 or len(normal_idx) < 2:
        return None, None

    first_abn = int(abnormal_idx[0])
    last_abn = int(abnormal_idx[-1])

    # Normal frames away from abnormal region
    normal_before = normal_idx[normal_idx < max(0, first_abn - 20)]
    normal_after = normal_idx[normal_idx > min(n - 1, last_abn + 20)]

    normal_candidates = np.concatenate([normal_before, normal_after])

    if len(normal_candidates) < 2:
        normal_candidates = normal_idx

    # Choose two low-score normal frames
    normal_sorted = normal_candidates[np.argsort(local_scores[normal_candidates])]
    selected_normal = list(normal_sorted[:2])

    # Choose three high-score abnormal frames
    abnormal_sorted = abnormal_idx[np.argsort(local_scores[abnormal_idx])[::-1]]
    selected_abnormal = list(abnormal_sorted[:3])

    selected_frames = selected_normal + selected_abnormal
    selected_frames = sorted(list(dict.fromkeys([int(x) for x in selected_frames])))

    # Fill if duplicate issue occurs
    if len(selected_frames) < N_FRAMES_PER_ROW:
        extra = np.linspace(0, n - 1, N_FRAMES_PER_ROW * 3).astype(int)
        for f in extra:
            if int(f) not in selected_frames:
                selected_frames.append(int(f))
            if len(selected_frames) == N_FRAMES_PER_ROW:
                break

    selected_frames = sorted(selected_frames[:N_FRAMES_PER_ROW])

    # Quality score: high abnormal score and low normal score
    abn_mean = float(np.mean(local_scores[selected_abnormal]))
    norm_mean = float(np.mean(local_scores[selected_normal]))
    quality = abn_mean - norm_mean

    info = {
        "abn_mean": abn_mean,
        "norm_mean": norm_mean,
        "quality": quality,
        "selected_normal": selected_normal,
        "selected_abnormal": selected_abnormal,
    }

    return selected_frames, info


def choose_best_example(dataset_name, cfg):
    df = prepare_dataset_table(cfg)

    data = np.load(cfg["npz"], allow_pickle=True)
    labels = data[cfg["label_key"]].astype(int)
    scores = data[cfg["score_key"]].astype(float)

    scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)

    print("\n" + "=" * 90)
    print("Dataset:", dataset_name)
    print("Summary videos:", len(df))
    print("Total frames in summary:", int(df["num_frames"].sum()))
    print("NPZ scores:", scores.shape)
    print("NPZ labels:", labels.shape)

    candidates = df[df["anomaly_frames"] > 0].copy()

    best = None
    best_quality = -999

    for _, row in candidates.iterrows():
        source_path = row["source_path"]

        if pd.isna(source_path):
            continue

        if not Path(source_path).exists():
            continue

        start = int(row["start_idx"])
        end = int(row["end_idx"])

        if end > len(scores):
            continue

        local_scores = scores[start:end]
        local_labels = labels[start:end]

        selected_frames, info = select_clear_frames(local_scores, local_labels)

        if selected_frames is None:
            continue

        quality = info["quality"]

        # Prefer examples where abnormal scores are reasonably higher than normal scores
        if quality > best_quality:
            best_quality = quality
            best = {
                "dataset_name": dataset_name,
                "video_id": row["video_id"],
                "source_path": source_path,
                "input_type": row["input_type"],
                "num_frames": int(row["num_frames"]),
                "local_scores": local_scores,
                "local_labels": local_labels,
                "display_frames": selected_frames,
                "quality": quality,
                "abn_mean": info["abn_mean"],
                "norm_mean": info["norm_mean"],
                "mean_score": float(row["mean_score"]),
                "max_score": float(row["max_score"]),
            }

    if best is None:
        raise RuntimeError(f"No valid example found for {dataset_name}")

    print("Selected video:", best["video_id"])
    print("Input type:", best["input_type"])
    print("Source path:", best["source_path"])
    print("Selected frames:", best["display_frames"])
    print("Mean abnormal selected score:", round(best["abn_mean"], 4))
    print("Mean normal selected score:", round(best["norm_mean"], 4))
    print("Quality difference:", round(best["quality"], 4))

    return best


# =========================
# Select examples
# =========================

examples = []

selection_rows = []

for dataset_name, cfg in DATASETS.items():
    ex = choose_best_example(dataset_name, cfg)
    examples.append(ex)

    for f in ex["display_frames"]:
        selection_rows.append({
            "dataset": dataset_name,
            "video_id": ex["video_id"],
            "frame": f,
            "score": float(ex["local_scores"][f]),
            "gt": int(ex["local_labels"][f]),
            "source_path": ex["source_path"],
        })

selection_df = pd.DataFrame(selection_rows)
selection_df.to_csv(OUTPUT_DIR / "qualitative_selected_frames.csv", index=False)

# =========================
# Plot qualitative examples with clear dataset labels
# =========================

fig, axes = plt.subplots(
    nrows=len(examples),
    ncols=N_FRAMES_PER_ROW + 1,   # extra column for dataset names
    figsize=(14.8, 6.2),
    gridspec_kw={"width_ratios": [0.55, 1, 1, 1, 1, 1]}
)

if len(examples) == 1:
    axes = np.expand_dims(axes, axis=0)

for row_idx, ex in enumerate(examples):
    dataset_name = ex["dataset_name"]
    video_id = ex["video_id"]
    source_path = ex["source_path"]
    input_type = ex["input_type"]
    frame_ids = ex["display_frames"]

    # -------------------------
    # Left-side dataset label
    # -------------------------
    label_ax = axes[row_idx, 0]
    label_ax.axis("off")

    label_ax.text(
        0.5,
        0.5,
        f"{dataset_name}\n{video_id}",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        rotation=90,
        transform=label_ax.transAxes
    )

    # -------------------------
    # Frame images
    # -------------------------
    for col_idx in range(N_FRAMES_PER_ROW):
        ax = axes[row_idx, col_idx + 1]
        ax.axis("off")

        local_idx = frame_ids[col_idx]
        score = float(ex["local_scores"][local_idx])
        gt = int(ex["local_labels"][local_idx])

        try:
            img = read_frame(source_path, input_type, local_idx)
            ax.imshow(img)
        except Exception as e:
            ax.text(
                0.5,
                0.5,
                f"Frame read error\n{str(e)[:60]}",
                ha="center",
                va="center",
                fontsize=8,
                transform=ax.transAxes,
            )

        gt_text = "Abnormal" if gt > 0 else "Normal"

        ax.set_title(
            f"Frame {local_idx}\nScore={score:.3f}, GT={gt_text}",
            fontsize=8
        )

        # Red border = abnormal, green border = normal
        border_color = "red" if gt > 0 else "green"
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(2.2)
            spine.set_edgecolor(border_color)

fig.suptitle("Qualitative Localization Examples of HeteroVAD-Net", fontsize=13)

plt.tight_layout(rect=[0.01, 0.02, 1, 0.95])

png_path = OUTPUT_DIR / "qualitative_examples_clean.png"
pdf_path = OUTPUT_DIR / "qualitative_examples_clean.pdf"

plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.show()

print("\nSaved PNG:", png_path)
print("Saved PDF:", pdf_path)
print("Saved selected-frame CSV:", OUTPUT_DIR / "qualitative_selected_frames.csv")
