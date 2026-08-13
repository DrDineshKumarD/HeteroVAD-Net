from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import yaml
import csv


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

        for folder in test_folders:
            video_id = f"{subset}_{folder.name}"
            gt_folder = test_dir / f"{folder.name}_gt"
            num_frames = count_frames(folder)

            has_gt = gt_folder.exists()
            video_label = 1 if has_gt else 0

            rows.append({
                "dataset_name": "ucsd",
                "video_id": video_id,
                "source_path": str(folder),
                "input_type": "frame_folder",
                "split": "test",
                "video_label": video_label,
                "anomaly_class": "Abnormal" if video_label == 1 else "Normal",
                "scene_id": subset.lower(),
                "annotation_path": "",
                "mask_path": str(gt_folder) if has_gt else "",
                "num_frames": num_frames,
                "fps": 10.0,
                "supervision_type": "pixel_eval" if has_gt else "frame_eval",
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
