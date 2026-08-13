import sys
from pathlib import Path
import time

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Subset

from src.datasets.heterovad_dataset import HeteroVADDataset
from src.models.heterovad_net import HeteroVADNet
from src.losses.adaptive_loss import AdaptiveHeteroVADLoss


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 80)
    print("HeteroVAD-Net UCF-Crime Baseline Smoke Training")
    print("=" * 80)
    print("Device:", device)

    # Small values for first test
    clip_len = 16
    frame_size = 224
    batch_size = 4
    epochs = 1
    max_train_samples = 64
    learning_rate = 1e-4

    dataset = HeteroVADDataset(
        metadata_csv=METADATA_PATH,
        split="train",
        dataset_name="ucfcrime",
        clip_len=clip_len,
        frame_size=frame_size,
        sampling_mode="random",
    )

    print("Full UCF-Crime train samples:", len(dataset))

    # Use only small subset first to check full pipeline
    indices = list(range(min(max_train_samples, len(dataset))))
    train_subset = Subset(dataset, indices)

    loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    model = HeteroVADNet(
        feature_dim=256,
        hidden_dim=256,
        top_k=4,
    ).to(device)

    criterion = AdaptiveHeteroVADLoss(
        lambda_video=1.0,
        lambda_mil=1.0,
        lambda_normality=0.0,
        lambda_temporal=0.1,
        lambda_hard=0.1,
        mil_margin=1.0,
        hard_threshold=0.5,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    print("\nTraining settings:")
    print("  clip_len         :", clip_len)
    print("  frame_size       :", frame_size)
    print("  batch_size       :", batch_size)
    print("  epochs           :", epochs)
    print("  max_train_samples:", max_train_samples)
    print("  learning_rate    :", learning_rate)
    print("  train batches    :", len(loader))
    print()

    model.train()

    global_step = 0

    for epoch in range(epochs):
        epoch_start = time.time()
        running_loss = 0.0

        print("=" * 80)
        print(f"Epoch {epoch + 1}/{epochs}")
        print("=" * 80)

        for batch_idx, batch in enumerate(loader):
            clips = batch["clip"].to(device, non_blocking=True)
            batch["video_label"] = batch["video_label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(clips)
            total_loss, loss_dict = criterion(outputs, batch)

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            global_step += 1

            labels = batch["video_label"].detach().cpu().tolist()
            datasets = batch["dataset_name"]
            video_ids = batch["video_id"]

            print(
                f"Step {global_step:04d} | "
                f"Batch {batch_idx + 1:03d}/{len(loader):03d} | "
                f"Loss {total_loss.item():.4f} | "
                f"Video {loss_dict['video_loss'].item():.4f} | "
                f"MIL {loss_dict['mil_loss'].item():.4f} | "
                f"Temp {loss_dict['temporal_loss'].item():.4f} | "
                f"Hard {loss_dict['hard_normal_loss'].item():.4f} | "
                f"Labels {labels}"
            )

        epoch_time = time.time() - epoch_start
        avg_loss = running_loss / max(1, len(loader))

        print("\nEpoch summary:")
        print(f"  Average loss: {avg_loss:.4f}")
        print(f"  Time        : {epoch_time:.2f} seconds")

    checkpoint_path = CHECKPOINT_DIR / "ucf_baseline_smoketest.pth"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": global_step,
            "clip_len": clip_len,
            "frame_size": frame_size,
            "feature_dim": 256,
            "hidden_dim": 256,
            "top_k": 4,
        },
        checkpoint_path,
    )

    print("\nTraining smoke test completed successfully.")
    print("Checkpoint saved at:")
    print(checkpoint_path)


if __name__ == "__main__":
    main()
