import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd

from src.datasets.unified_clip_constructor import load_clip, sample_start_index


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"


def test_one_sample(row, clip_len=16, frame_size=224):
    source_path = row["source_path"]
    input_type = row["input_type"]
    num_frames = int(row["num_frames"])

    start = sample_start_index(num_frames, clip_len, mode="middle")

    clip = load_clip(
        source_path=source_path,
        input_type=input_type,
        start=start,
        clip_len=clip_len,
        frame_size=frame_size,
    )

    print("Status        : SUCCESS")
    print(f"Dataset       : {row['dataset_name']}")
    print(f"Video ID      : {row['video_id']}")
    print(f"Input type    : {input_type}")
    print(f"Split         : {row['split']}")
    print(f"Label         : {row['video_label']}")
    print(f"Num frames    : {num_frames}")
    print(f"Start index   : {start}")
    print(f"Clip shape    : {clip.shape}")
    print(f"Clip dtype    : {clip.dtype}")
    print(f"Min value     : {clip.min():.4f}")
    print(f"Max value     : {clip.max():.4f}")
    print("-" * 80)


def main():
    df = pd.read_csv(METADATA_PATH)

    print("Testing Unified Clip Constructor")
    print("=" * 80)

    test_cases = []

    # One sample from each important data format
    test_cases.append(df[(df["dataset_name"] == "ucfcrime") & (df["input_type"] == "video")].iloc[0])
    test_cases.append(df[(df["dataset_name"] == "xdviolence") & (df["input_type"] == "video")].iloc[0])
    test_cases.append(df[(df["dataset_name"] == "shanghaitech") & (df["input_type"] == "video")].iloc[0])
    test_cases.append(df[(df["dataset_name"] == "shanghaitech") & (df["input_type"] == "frame_folder")].iloc[0])
    test_cases.append(df[(df["dataset_name"] == "avenue") & (df["input_type"] == "video")].iloc[0])
    test_cases.append(df[(df["dataset_name"] == "ucsd") & (df["input_type"] == "frame_folder")].iloc[0])

    failed = []

    for row in test_cases:
        try:
            test_one_sample(row)
        except Exception as e:
            print("Status        : FAILED")
            print(f"Dataset       : {row['dataset_name']}")
            print(f"Video ID      : {row['video_id']}")
            print(f"Input type    : {row['input_type']}")
            print(f"Source path   : {row['source_path']}")
            print(f"Error         : {e}")
            print("-" * 80)
            failed.append(row)

    print("\nFinal result")
    print("=" * 80)
    print(f"Total tested : {len(test_cases)}")
    print(f"Successful   : {len(test_cases) - len(failed)}")
    print(f"Failed       : {len(failed)}")


if __name__ == "__main__":
    main()
