import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import torch

from src.datasets.heterovad_dataset import HeteroVADDataset
from src.models.heterovad_net import HeteroVADNet
from src.losses.adaptive_loss import AdaptiveHeteroVADLoss


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"


def make_manual_batch(samples):
    batch = {}

    batch["clip"] = torch.stack([s["clip"] for s in samples], dim=0)
    batch["video_label"] = torch.stack([s["video_label"] for s in samples], dim=0)

    batch["dataset_name"] = [s["dataset_name"] for s in samples]
    batch["video_id"] = [s["video_id"] for s in samples]
    batch["input_type"] = [s["input_type"] for s in samples]
    batch["split"] = [s["split"] for s in samples]
    batch["anomaly_class"] = [s["anomaly_class"] for s in samples]
    batch["scene_id"] = [s["scene_id"] for s in samples]
    batch["supervision_type"] = [s["supervision_type"] for s in samples]
    batch["source_path"] = [s["source_path"] for s in samples]

    return batch


def get_weak_batch():
    dataset = HeteroVADDataset(
        metadata_csv=METADATA_PATH,
        split="train",
        dataset_name="ucfcrime",
        clip_len=16,
        frame_size=224,
        sampling_mode="middle",
    )

    df = dataset.df

    abnormal_index = df[df["video_label"] == 1].index[0]
    normal_index = df[df["video_label"] == 0].index[0]

    samples = [
        dataset[abnormal_index],
        dataset[normal_index],
    ]

    return make_manual_batch(samples)


def get_normality_batch():
    dataset = HeteroVADDataset(
        metadata_csv=METADATA_PATH,
        split="train",
        dataset_name="shanghaitech",
        clip_len=16,
        frame_size=224,
        sampling_mode="middle",
    )

    samples = [
        dataset[0],
        dataset[1],
    ]

    return make_manual_batch(samples)


def run_loss_test(batch_name, batch, model, criterion, device):
    print("=" * 80)
    print(f"Testing loss: {batch_name}")
    print("=" * 80)

    clips = batch["clip"].to(device)

    batch["video_label"] = batch["video_label"].to(device)

    print("Batch clips shape:", clips.shape)
    print("Video labels     :", batch["video_label"])
    print("Dataset names    :", batch["dataset_name"])
    print("Video IDs        :", batch["video_id"])
    print("Supervision type :", batch["supervision_type"])

    outputs = model(clips)

    total_loss, loss_dict = criterion(outputs, batch)

    print("\nLoss values:")
    for name, value in loss_dict.items():
        print(f"  {name:20s}: {value.item():.6f}")

    print("\nBackward test:")
    total_loss.backward()
    print("  Backward successful.")

    model.zero_grad(set_to_none=True)
    print()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    model = HeteroVADNet(
        feature_dim=256,
        hidden_dim=256,
        top_k=4,
    ).to(device)

    model.train()

    criterion = AdaptiveHeteroVADLoss(
        lambda_video=1.0,
        lambda_mil=1.0,
        lambda_normality=1.0,
        lambda_temporal=0.1,
        lambda_hard=0.1,
        mil_margin=1.0,
        hard_threshold=0.5,
    )

    weak_batch = get_weak_batch()
    normality_batch = get_normality_batch()

    run_loss_test(
        batch_name="Weak-supervised UCF-Crime batch",
        batch=weak_batch,
        model=model,
        criterion=criterion,
        device=device,
    )

    run_loss_test(
        batch_name="Normality ShanghaiTech batch",
        batch=normality_batch,
        model=model,
        criterion=criterion,
        device=device,
    )

    print("=" * 80)
    print("All loss tests completed successfully.")
    print("=" * 80)


if __name__ == "__main__":
    main()
