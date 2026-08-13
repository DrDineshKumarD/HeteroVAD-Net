from pathlib import Path
import pandas as pd
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"

DATASETS_TO_CHECK = ["ucsd", "avenue", "shanghaitech"]


def safe_str(x):
    if pd.isna(x):
        return ""
    return str(x)


def inspect_path(path_text, name):
    path_text = safe_str(path_text)

    if path_text == "" or path_text.lower() == "nan":
        print(f"  {name}: EMPTY")
        return

    path = Path(path_text)
    print(f"  {name}: {path}")

    if not path.exists():
        print("    Exists: NO")
        return

    print("    Exists: YES")

    if path.is_file():
        print(f"    Type: file")
        print(f"    Suffix: {path.suffix}")
        print(f"    Size: {path.stat().st_size} bytes")

        if path.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if img is not None:
                print(f"    Image shape: {img.shape}")
                print(f"    Unique values sample: {np.unique(img)[:10]}")
            else:
                print("    Could not read image with cv2")

        if path.suffix.lower() == ".mat":
            try:
                import scipy.io
                mat = scipy.io.loadmat(str(path))
                keys = [k for k in mat.keys() if not k.startswith("__")]
                print(f"    MAT keys: {keys}")
                for k in keys:
                    v = mat[k]
                    if hasattr(v, "shape"):
                        print(f"      {k}: shape={v.shape}, dtype={getattr(v, 'dtype', '')}")
            except Exception as e:
                print(f"    Could not inspect MAT file: {e}")

    elif path.is_dir():
        print("    Type: directory")
        files = sorted([p for p in path.iterdir() if p.is_file()])
        print(f"    File count: {len(files)}")
        if len(files) > 0:
            print(f"    First file: {files[0].name}")
            print(f"    Last file : {files[-1].name}")
            suffixes = sorted(list(set([p.suffix.lower() for p in files])))
            print(f"    Suffixes: {suffixes}")

            sample = files[0]
            if sample.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
                img = cv2.imread(str(sample), cv2.IMREAD_UNCHANGED)
                if img is not None:
                    print(f"    Sample image shape: {img.shape}")
                    print(f"    Sample unique values: {np.unique(img)[:10]}")
                else:
                    print("    Could not read sample image with cv2")


def main():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

    df = pd.read_csv(METADATA_PATH)

    print("=" * 80)
    print("Frame-level Annotation Inspection")
    print("=" * 80)
    print(f"Metadata: {METADATA_PATH}")
    print(f"Total rows: {len(df)}")

    for dataset_name in DATASETS_TO_CHECK:
        print("\n" + "=" * 80)
        print(f"DATASET: {dataset_name}")
        print("=" * 80)

        sub = df[(df["dataset_name"] == dataset_name) & (df["split"] == "test")].reset_index(drop=True)

        print(f"Test rows: {len(sub)}")

        if len(sub) == 0:
            continue

        print("\nLabel count:")
        print(sub["video_label"].value_counts(dropna=False))

        print("\nInput type count:")
        print(sub["input_type"].value_counts(dropna=False))

        print("\nSupervision type count:")
        print(sub["supervision_type"].value_counts(dropna=False))

        print("\nAnnotation path empty/non-empty:")
        print((sub["annotation_path"].fillna("").astype(str) != "").value_counts())

        print("\nMask path empty/non-empty:")
        print((sub["mask_path"].fillna("").astype(str) != "").value_counts())

        print("\nSample rows:")
        show_cols = [
            "video_id",
            "scene_id",
            "video_label",
            "num_frames",
            "input_type",
            "supervision_type",
            "source_path",
            "annotation_path",
            "mask_path",
        ]
        available_cols = [c for c in show_cols if c in sub.columns]
        print(sub[available_cols].head(5).to_string(index=False))

        print("\nDetailed inspection of first 3 rows:")
        for i in range(min(3, len(sub))):
            row = sub.iloc[i]
            print("\n" + "-" * 80)
            print(f"Row {i+1}: video_id={row['video_id']}, label={row['video_label']}")
            inspect_path(row.get("source_path", ""), "source_path")
            inspect_path(row.get("annotation_path", ""), "annotation_path")
            inspect_path(row.get("mask_path", ""), "mask_path")

    print("\n" + "=" * 80)
    print("Inspection completed.")
    print("=" * 80)


if __name__ == "__main__":
    main()
