from pathlib import Path
import yaml
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"

CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

UCF_ROOT = Path(config["datasets"]["ucfcrime"])

ANNOTATION_PATH = (
    UCF_ROOT / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
)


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
    labels = np.zeros(num_frames, dtype=np.int32)

    for start, end in intervals:
        start = max(0, int(start))
        end = min(num_frames - 1, int(end))

        if end > start:
            labels[start:end + 1] = 1

    return labels


def main():
    print("=" * 80)
    print("Testing UCF-Crime Temporal Annotation Parser")
    print("=" * 80)

    if not ANNOTATION_PATH.exists():
        raise FileNotFoundError(f"Annotation file not found: {ANNOTATION_PATH}")

    annotations = parse_ucf_temporal_annotations(ANNOTATION_PATH)

    print("Annotation file:", ANNOTATION_PATH)
    print("Annotated videos:", len(annotations))

    df = pd.read_csv(METADATA_PATH)
    test_df = df[(df["dataset_name"] == "ucfcrime") & (df["split"] == "test")].reset_index(drop=True)

    print("UCF test videos in metadata:", len(test_df))

    matched = 0
    missing = []

    for _, row in test_df.iterrows():
        video_id = row["video_id"]
        label = int(row["video_label"])

        if label == 1:
            if video_id in annotations:
                matched += 1
            else:
                missing.append(video_id)

    print("Matched anomaly test videos:", matched)
    print("Missing anomaly annotations :", len(missing))

    if len(missing) > 0:
        print("\nFirst missing items:")
        for item in missing[:20]:
            print(item)

    print("\nFirst 10 annotation examples:")
    count = 0
    for video_id, intervals in annotations.items():
        print(video_id, "=>", intervals)
        count += 1
        if count >= 10:
            break

    print("\nGround-truth label test:")
    for _, row in test_df.iterrows():
        if int(row["video_label"]) == 1 and row["video_id"] in annotations:
            video_id = row["video_id"]
            num_frames = int(row["num_frames"])
            intervals = annotations[video_id]
            frame_labels = make_frame_labels(num_frames, intervals)

            print("Video ID      :", video_id)
            print("Num frames    :", num_frames)
            print("Intervals     :", intervals)
            print("Anomaly frames:", int(frame_labels.sum()))
            print("Normal frames :", int((frame_labels == 0).sum()))
            break

    print("\nParser test completed.")


if __name__ == "__main__":
    main()
