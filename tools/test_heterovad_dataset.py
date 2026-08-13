import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from torch.utils.data import DataLoader

from src.datasets.heterovad_dataset import HeteroVADDataset


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"


def test_dataset(dataset_name, split):
    print("=" * 80)
    print(f"Testing dataset_name={dataset_name}, split={split}")
    print("=" * 80)

    dataset = HeteroVADDataset(
        metadata_csv=METADATA_PATH,
        split=split,
        dataset_name=dataset_name,
        clip_len=16,
        frame_size=224,
        sampling_mode="middle",
    )

    print("Dataset length:", len(dataset))

    sample = dataset[0]

    print("Single sample:")
    print("  video_id        :", sample["video_id"])
    print("  dataset_name    :", sample["dataset_name"])
    print("  input_type      :", sample["input_type"])
    print("  split           :", sample["split"])
    print("  video_label     :", sample["video_label"].item())
    print("  anomaly_class   :", sample["anomaly_class"])
    print("  supervision_type:", sample["supervision_type"])
    print("  clip shape      :", sample["clip"].shape)
    print("  clip dtype      :", sample["clip"].dtype)
    print("  min value       :", sample["clip"].min().item())
    print("  max value       :", sample["clip"].max().item())

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    print("\nBatch sample:")
    print("  clip shape      :", batch["clip"].shape)
    print("  video_label     :", batch["video_label"])
    print("  dataset_name    :", batch["dataset_name"])
    print("  supervision_type:", batch["supervision_type"])
    print()


def main():
    test_cases = [
        ("ucfcrime", "train"),
        ("xdviolence", "train"),
        ("shanghaitech", "train"),
        ("shanghaitech", "test"),
        ("avenue", "train"),
        ("ucsd", "train"),
    ]

    for dataset_name, split in test_cases:
        test_dataset(dataset_name, split)

    print("=" * 80)
    print("All dataset tests completed.")
    print("=" * 80)


if __name__ == "__main__":
    main()
