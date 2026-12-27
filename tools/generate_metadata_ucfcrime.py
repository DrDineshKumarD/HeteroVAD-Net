from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import yaml
import csv
import cv2


CONFIG_PATH = PROJECT_ROOT / "configs" / "base.yaml"
OUTPUT_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_ucfcrime.csv"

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


def clean_split_line(line):
    line = line.strip()

    if not line:
        return None

    line = line.replace("\\", "/")

    parts = line.split()
    if len(parts) > 0:
        line = parts[0]

    return line


def get_anomaly_class_from_name(name):
    known_classes = [
        "Abuse",
        "Arrest",
        "Arson",
        "Assault",
        "Burglary",
        "Explosion",
        "Fighting",
        "RoadAccidents",
        "Robbery",
        "Shooting",
        "Shoplifting",
        "Stealing",
        "Vandalism",
    ]

    for cls in known_classes:
        if name.startswith(cls):
            return cls

    if name.startswith("Normal"):
        return "Normal"

    return "Unknown"


def build_video_index(root):
    video_index = {}

    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            video_index[path.name] = path

    return video_index


def file_has_content(path):
    if not path.exists():
        return False

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    return len(lines) > 0


def find_split_files(root):
    split_dir = root / "UCF_Crimes-Train-Test-Split" / "Anomaly_Detection_splits"
    if not split_dir.exists():
        split_dir = root / "Anomaly_Detection_splits"

    split_train_file = split_dir / "Anomaly_Train.txt"
    root_train_file = root / "Anomaly_Train.txt"
    test_file = split_dir / "Anomaly_Test.txt"

    if file_has_content(split_train_file):
        train_file = split_train_file
    elif file_has_content(root_train_file):
        train_file = root_train_file
    else:
        raise FileNotFoundError("No valid non-empty Anomaly_Train.txt found.")

    if not file_has_content(test_file):
        raise FileNotFoundError(f"No valid non-empty Anomaly_Test.txt found at: {test_file}")

    return train_file, test_file


def create_rows_from_split(split_file, split_name, video_index):
    rows = []
    missing = []

    with open(split_file, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    for line in lines:
        cleaned = clean_split_line(line)

        if cleaned is None:
            continue

        filename = Path(cleaned).name

        if filename not in video_index:
            missing.append(filename)
            continue

        video_path = video_index[filename]
        anomaly_class = get_anomaly_class_from_name(filename)
        video_label = 0 if anomaly_class == "Normal" else 1

        num_frames, fps = get_video_info(video_path)

        rows.append({
            "dataset_name": "ucfcrime",
            "video_id": video_path.stem,
            "source_path": str(video_path),
            "input_type": "video",
            "split": split_name,
            "video_label": video_label,
            "anomaly_class": anomaly_class,
            "scene_id": "unknown",
            "annotation_path": "",
            "mask_path": "",
            "num_frames": num_frames,
            "fps": fps,
            "supervision_type": "weak_video",
        })

    return rows, missing


def main():
    config = read_yaml(CONFIG_PATH)
    root = Path(config["datasets"]["ucfcrime"])

    if not root.exists():
        raise FileNotFoundError(f"UCF-Crime root not found: {root}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"UCF-Crime root: {root}")
    print("Building video index...")

    video_index = build_video_index(root)

    print(f"Total video files indexed: {len(video_index)}")

    train_file, test_file = find_split_files(root)

    print(f"Train split file: {train_file}")
    print(f"Test split file : {test_file}")

    train_rows, train_missing = create_rows_from_split(train_file, "train", video_index)
    test_rows, test_missing = create_rows_from_split(test_file, "test", video_index)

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

    print(f"\nMissing train videos: {len(train_missing)}")
    if train_missing[:10]:
        print("First missing train videos:", train_missing[:10])

    print(f"Missing test videos: {len(test_missing)}")
    if test_missing[:10]:
        print("First missing test videos:", test_missing[:10])

    normal_train = sum(1 for r in train_rows if r["video_label"] == 0)
    anomaly_train = sum(1 for r in train_rows if r["video_label"] == 1)
    normal_test = sum(1 for r in test_rows if r["video_label"] == 0)
    anomaly_test = sum(1 for r in test_rows if r["video_label"] == 1)

    print("\nClass summary:")
    print(f"Train normal  : {normal_train}")
    print(f"Train anomaly : {anomaly_train}")
    print(f"Test normal   : {normal_test}")
    print(f"Test anomaly  : {anomaly_test}")


if __name__ == "__main__":
    main()
