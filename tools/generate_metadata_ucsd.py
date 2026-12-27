from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import yaml
import csv
import re
import numpy as np


CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"
OUTPUT_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_ucsd.csv"

IMAGE_EXTS = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}


def read_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def is_valid_frame_file(path):
    if not path.is_file():
        return False

    name = path.name.lower()

    if name.startswith("."):
        return False

    if name.startswith("._"):
        return False

    return path.suffix.lower() in IMAGE_EXTS


def count_frames(folder):
    return len([
        p for p in folder.iterdir()
        if is_valid_frame_file(p)
    ])


def get_sequence_folders(parent_dir, prefix):
    folders = []

    for p in parent_dir.iterdir():
        if not p.is_dir():
            continue

        name = p.name

        if name.startswith("."):
            continue

        if name.endswith("_gt"):
            continue

        if name.startswith(prefix):
            folders.append(p)

    return sorted(folders, key=lambda x: x.name)


LABEL_DIR = PROJECT_ROOT / "data" / "labels" / "ucsd"


def read_official_intervals(m_file):
    """One list of (first, last) anomalous frames per test sequence (1-based, inclusive)."""
    text = m_file.read_text(errors="ignore")
    sequences = []
    for body in re.findall(r"gt_frame\s*=\s*\[([^\]]*)\]", text):
        sequences.append([(int(a), int(b)) for a, b in re.findall(r"(\d+)\s*:\s*(\d+)", body)])
    return sequences


def main():
    config = read_yaml(CONFIG_PATH)
    root = Path(config["datasets"]["ucsd"])

    if not root.exists():
        raise FileNotFoundError(f"UCSD root not found: {root}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    print(f"UCSD root: {root}")

    subsets = ["UCSDped1", "UCSDped2"]

    for subset in subsets:
        subset_root = root / subset
        train_dir = subset_root / "Train"
        test_dir = subset_root / "Test"

        if not subset_root.exists():
            print(f"Skipping missing subset: {subset_root}")
            continue

        if not train_dir.exists():
            print(f"Training folder not found: {train_dir}")
            continue

        if not test_dir.exists():
            print(f"Testing folder not found: {test_dir}")
            continue

        print("\n" + "=" * 70)
        print(f"Processing {subset}")
        print(f"Train dir: {train_dir}")
        print(f"Test dir : {test_dir}")

        # Training folders: normal only
        train_folders = get_sequence_folders(train_dir, "Train")
        print(f"Training sequences found: {len(train_folders)}")

        for folder in train_folders:
            video_id = f"{subset}_{folder.name}"
            num_frames = count_frames(folder)

            rows.append({
                "dataset_name": "ucsd",
                "video_id": video_id,
                "source_path": str(folder),
                "input_type": "frame_folder",
                "split": "train",
                "video_label": 0,
                "anomaly_class": "Normal",
                "scene_id": subset.lower(),
                "annotation_path": "",
                "mask_path": "",
                "num_frames": num_frames,
                "fps": 10.0,
                "supervision_type": "normal_only",
            })

        # Testing folders: use *_gt folder if available
        test_folders = get_sequence_folders(test_dir, "Test")
        print(f"Testing sequences found: {len(test_folders)}")

        official = read_official_intervals(test_dir / f"{subset}.m")
        if len(official) != len(test_folders):
            raise ValueError(
                f"{subset}: {len(official)} label lines for {len(test_folders)} test folders"
            )
        LABEL_DIR.mkdir(parents=True, exist_ok=True)

        for index, (folder, intervals) in enumerate(zip(test_folders, official), 1):
            if folder.name != f"Test{index:03d}":
                raise ValueError(f"{subset}: unexpected test folder order at {folder.name}")
            video_id = f"{subset}_{folder.name}"
            gt_folder = test_dir / f"{folder.name}_gt"
            num_frames = count_frames(folder)

            has_gt = gt_folder.exists()

            frame_labels = np.zeros(num_frames, dtype=np.int8)
            for first, last in intervals:
                if not 1 <= first <= last <= num_frames:
                    raise ValueError(f"{video_id}: interval {first}-{last} outside {num_frames} frames")
                frame_labels[first - 1:last] = 1
            label_file = LABEL_DIR / f"{video_id}.npy"
            np.save(label_file, frame_labels)
            video_label = int(frame_labels.any())

            rows.append({
                "dataset_name": "ucsd",
                "video_id": video_id,
                "source_path": str(folder),
                "input_type": "frame_folder",
                "split": "test",
                "video_label": video_label,
                "anomaly_class": "Abnormal" if video_label == 1 else "Normal",
                "scene_id": subset.lower(),
                "annotation_path": str(label_file),
                "mask_path": str(gt_folder) if has_gt else "",
                "num_frames": num_frames,
                "fps": 10.0,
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
    print(f"Test normal  : {sum(1 for r in test_rows if r['video_label'] == 0)}")
    print(f"Test anomaly : {sum(1 for r in test_rows if r['video_label'] == 1)}")

    zero_frame = [r for r in rows if int(r["num_frames"]) == 0]
    print(f"\nZero-frame sequences: {len(zero_frame)}")

    if zero_frame[:10]:
        for r in zero_frame[:10]:
            print(f"  {r['video_id']} | {r['source_path']}")


if __name__ == "__main__":
    main()
