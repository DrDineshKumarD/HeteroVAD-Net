from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import pandas as pd


METADATA_DIR = PROJECT_ROOT / "data" / "metadata"
OUTPUT_PATH = METADATA_DIR / "metadata_all.csv"

metadata_files = [
    METADATA_DIR / "metadata_ucfcrime.csv",
    METADATA_DIR / "metadata_xdviolence.csv",
    METADATA_DIR / "metadata_shanghaitech.csv",
    METADATA_DIR / "metadata_avenue.csv",
    METADATA_DIR / "metadata_ucsd.csv",
]


def main():
    all_dfs = []

    print("Merging metadata files...\n")

    for file_path in metadata_files:
        if not file_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {file_path}")

        df = pd.read_csv(file_path)
        all_dfs.append(df)

        print(f"{file_path.name}: {len(df)} rows")

    merged_df = pd.concat(all_dfs, ignore_index=True)

    merged_df.to_csv(OUTPUT_PATH, index=False)

    print("\nMerged metadata created successfully.")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Total rows: {len(merged_df)}")

    print("\nDataset count:")
    print(merged_df["dataset_name"].value_counts())

    print("\nSplit count:")
    print(merged_df["split"].value_counts())

    print("\nInput type count:")
    print(merged_df["input_type"].value_counts())

    print("\nSupervision type count:")
    print(merged_df["supervision_type"].value_counts())

    print("\nVideo label count:")
    print(merged_df["video_label"].value_counts())

    zero_frame = merged_df[merged_df["num_frames"] == 0]
    print(f"\nZero-frame rows: {len(zero_frame)}")

    if len(zero_frame) > 0:
        print(zero_frame[["dataset_name", "video_id", "source_path", "num_frames", "fps"]])


if __name__ == "__main__":
    main()
