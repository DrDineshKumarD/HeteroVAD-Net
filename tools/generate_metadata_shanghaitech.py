from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import yaml
import csv
import cv2
import numpy as np


CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"
OUTPUT_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_shanghaitech.csv"

VIDEO_EXTS = {".avi", ".mp4", ".mkv", ".mov"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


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


def count_images(folder):
    return len([
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])


def get_scene_id(video_id):
    if "_" in video_id:
        return video_id.split("_")[0]
    return "unknown"


def has_anomaly_from_npy(mask_path):
    if not mask_path.exists():
        return 1

    try:
        arr = np.load(mask_path)
        return 1 if arr.max() > 0 else 0
    except Exception:
        return 1


def main():
    config = read_yaml(CONFIG_PATH)
    root = Path(config["datasets"]["shanghaitech"])

    if not root.exists():
        raise FileNotFoundError(f"ShanghaiTech root not found: {root}")

    train_video_dir = root / "training" / "videos"
    test_frame_dir = root / "testing" / "frames"
    test_frame_mask_dir = root / "testing" / "test_frame_mask"
    test_pixel_mask_dir = root / "testing" / "test_pixel_mask"

    if not train_video_dir.exists():
        raise FileNotFoundError(f"Training video folder not found: {train_video_dir}")

    if not test_frame_dir.exists():
        raise FileNotFoundError(f"Testing frame folder not found: {test_frame_dir}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    print(f"ShanghaiTech root: {root}")
    print(f"Training videos  : {train_video_dir}")
    print(f"Testing frames   : {test_frame_dir}")
    print(f"Frame masks      : {test_frame_mask_dir}")
    print(f"Pixel masks      : {test_pixel_mask_dir}")

    # Training videos: normal only
    train_videos = sorted([
        p for p in train_video_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ])

    print(f"\nTraining videos found: {len(train_videos)}")

    for video_path in train_videos:
        video_id = video_path.stem
        num_frames, fps = get_video_info(video_path)

        rows.append({
            "dataset_name": "shanghaitech",
            "video_id": video_id,
            "source_path": str(video_path),
            "input_type": "video",
            "split": "train",
            "video_label": 0,
            "anomaly_class": "Normal",
            "scene_id": get_scene_id(video_id),
            "annotation_path": "",
            "mask_path": "",
            "num_frames": num_frames,
            "fps": fps,
            "supervision_type": "normal_only",
        })

    # Testing frame folders
    test_folders = sorted([
        p for p in test_frame_dir.iterdir()
        if p.is_dir()
    ])

    print(f"Testing frame folders found: {len(test_folders)}")

    for folder in test_folders:
        video_id = folder.name
        frame_mask = test_frame_mask_dir / f"{video_id}.npy"
        pixel_mask = test_pixel_mask_dir / f"{video_id}.npy"

        num_frames = count_images(folder)
        video_label = has_anomaly_from_npy(frame_mask)

        rows.append({
            "dataset_name": "shanghaitech",
            "video_id": video_id,
            "source_path": str(folder),
            "input_type": "frame_folder",
            "split": "test",
            "video_label": video_label,
            "anomaly_class": "Abnormal" if video_label == 1 else "Normal",
            "scene_id": get_scene_id(video_id),
            "annotation_path": str(frame_mask) if frame_mask.exists() else "",
            "mask_path": str(pixel_mask) if pixel_mask.exists() else "",
            "num_frames": num_frames,
            "fps": 25.0,
            "supervision_type": "frame_pixel_eval",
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
    print(f"Test normal  : {sum(1 for r in test_rows if r['video_label'] == 0)}")
    print(f"Test anomaly : {sum(1 for r in test_rows if r['video_label'] == 1)}")


if __name__ == "__main__":
    main()
