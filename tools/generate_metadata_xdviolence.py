from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import yaml
import csv
import cv2


CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"
OUTPUT_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_xdviolence.csv"

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def read_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        return 0, 0.0

    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    cap.release()
    return num_frames, fps


def extract_label_from_filename(filename):
    """
    Example:
    A.Beautiful.Mind.2001__#00-25-20_00-29-20_label_A.mp4
    Bad.Boys.1995__#01-33-51_01-34-37_label_B2-0-0.mp4
    """
    stem = Path(filename).stem

    if "_label_" not in stem:
        return "Unknown"

    return stem.split("_label_")[-1]


def is_normal_label(label):
    """
    In XD-Violence filenames, label_A is treated as normal.
    Other labels such as B1, B2, B4, B6, G-B2-B6, etc. are treated as abnormal.
    """
    return label == "A"


def collect_videos(folder, split_name, annotation_file):
    rows = []

    video_paths = sorted([
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ])

    print(f"{split_name} videos found: {len(video_paths)}")

    for idx, video_path in enumerate(video_paths, start=1):
        label_code = extract_label_from_filename(video_path.name)
        video_label = 0 if is_normal_label(label_code) else 1

        num_frames, fps = get_video_info(video_path)

        rows.append({
            "dataset_name": "xdviolence",
            "video_id": video_path.stem,
            "source_path": str(video_path),
            "input_type": "video",
            "split": split_name,
            "video_label": video_label,
            "anomaly_class": label_code,
            "scene_id": "unknown",
            "annotation_path": str(annotation_file) if annotation_file.exists() else "",
            "mask_path": "",
            "num_frames": num_frames,
            "fps": fps,
            "supervision_type": "weak_video",
        })

        if idx % 500 == 0:
            print(f"  Processed {idx}/{len(video_paths)} videos...")

    return rows


def summarize(rows, split_name):
    normal = sum(1 for r in rows if r["video_label"] == 0)
    anomaly = sum(1 for r in rows if r["video_label"] == 1)

    print(f"\n{split_name} summary:")
    print(f"  Normal  : {normal}")
    print(f"  Anomaly : {anomaly}")
    print(f"  Total   : {len(rows)}")


def main():
    config = read_yaml(CONFIG_PATH)
    root = Path(config["datasets"]["xdviolence"])

    if not root.exists():
        raise FileNotFoundError(f"XD-Violence root not found: {root}")

    train_root = root / "Training"
    test_root = root / "Testing" / "videos"
    annotation_file = root / "annotations.txt"

    if not train_root.exists():
        raise FileNotFoundError(f"Training folder not found: {train_root}")

    if not test_root.exists():
        raise FileNotFoundError(f"Testing videos folder not found: {test_root}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"XD-Violence root: {root}")
    print(f"Train root       : {train_root}")
    print(f"Test root        : {test_root}")
    print(f"Annotation file  : {annotation_file}")

    train_rows = collect_videos(train_root, "train", annotation_file)
    test_rows = collect_videos(test_root, "test", annotation_file)

    all_rows = train_rows + test_rows

    fieldnames = [
        "dataset_name",
        "video_id",
        "source_path",
        "input_type",
        "split",
        "video_label",
        "anomaly_class",
        "scene_id",
        "annotation_path",
        "mask_path",
        "num_frames",
        "fps",
        "supervision_type",
    ]

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\nMetadata created successfully.")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Total rows : {len(all_rows)}")
    print(f"Train rows : {len(train_rows)}")
    print(f"Test rows  : {len(test_rows)}")

    summarize(train_rows, "Train")
    summarize(test_rows, "Test")


if __name__ == "__main__":
    main()
