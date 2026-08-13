from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import yaml
import csv
import cv2


CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"
OUTPUT_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_avenue.csv"

VIDEO_EXTS = {".avi", ".mp4", ".mkv", ".mov"}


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


def main():
    config = read_yaml(CONFIG_PATH)
    root = Path(config["datasets"]["avenue"])

    if not root.exists():
        raise FileNotFoundError(f"Avenue root not found: {root}")

    train_video_dir = root / "training_videos"
    test_video_dir = root / "testing_videos"
    train_vol_dir = root / "training_vol"
    test_vol_dir = root / "testing_vol"

    if not train_video_dir.exists():
        raise FileNotFoundError(f"Training video folder not found: {train_video_dir}")

    if not test_video_dir.exists():
        raise FileNotFoundError(f"Testing video folder not found: {test_video_dir}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    print(f"Avenue root      : {root}")
    print(f"Training videos  : {train_video_dir}")
    print(f"Testing videos   : {test_video_dir}")
    print(f"Training vol     : {train_vol_dir}")
    print(f"Testing vol      : {test_vol_dir}")

    # Training videos: normal only
    train_videos = sorted([
        p for p in train_video_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ])

    print(f"\nTraining videos found: {len(train_videos)}")

    for video_path in train_videos:
        video_id = video_path.stem
        num_frames, fps = get_video_info(video_path)

        # Example: 01.avi -> vol01.mat
        vol_name = f"vol{video_id}.mat"
        vol_path = train_vol_dir / vol_name

        rows.append({
            "dataset_name": "avenue",
            "video_id": video_id,
            "source_path": str(video_path),
            "input_type": "video",
            "split": "train",
            "video_label": 0,
            "anomaly_class": "Normal",
            "scene_id": "avenue",
            "annotation_path": str(vol_path) if vol_path.exists() else "",
            "mask_path": "",
            "num_frames": num_frames,
            "fps": fps,
            "supervision_type": "normal_only",
        })

    # Testing videos: anomaly evaluation videos
    test_videos = sorted([
        p for p in test_video_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ])

    print(f"Testing videos found: {len(test_videos)}")

    for video_path in test_videos:
        video_id = video_path.stem
        num_frames, fps = get_video_info(video_path)

        # Example: 01.avi -> vol01.mat
        vol_name = f"vol{video_id}.mat"
        vol_path = test_vol_dir / vol_name

        rows.append({
            "dataset_name": "avenue",
            "video_id": video_id,
            "source_path": str(video_path),
            "input_type": "video",
            "split": "test",
            "video_label": 1,
            "anomaly_class": "Abnormal",
            "scene_id": "avenue",
            "annotation_path": str(vol_path) if vol_path.exists() else "",
            "mask_path": "",
            "num_frames": num_frames,
            "fps": fps,
            "supervision_type": "frame_eval",
        })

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
        writer.writerows(rows)

    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]

    print("\nMetadata created successfully.")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Total rows : {len(rows)}")
    print(f"Train rows : {len(train_rows)}")
    print(f"Test rows  : {len(test_rows)}")

    print("\nClass summary:")
    print(f"Train normal : {sum(1 for r in train_rows if r['video_label'] == 0)}")
    print(f"Test anomaly : {sum(1 for r in test_rows if r['video_label'] == 1)}")

    missing_annotations = [r for r in rows if r["annotation_path"] == ""]
    print(f"\nMissing annotation files: {len(missing_annotations)}")
    if missing_annotations[:10]:
        for r in missing_annotations[:10]:
            print(f"  Missing annotation for: {r['video_id']} | split={r['split']}")


if __name__ == "__main__":
    main()
