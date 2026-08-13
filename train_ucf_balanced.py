import sys
from pathlib import Path
import time
import random

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Sampler

from src.datasets.heterovad_dataset import HeteroVADDataset
from src.models.heterovad_net import HeteroVADNet
from src.losses.adaptive_loss import AdaptiveHeteroVADLoss


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


class BalancedWeakBatchSampler(Sampler):
    """
    Creates balanced batches for weakly supervised datasets.
    Each batch contains 50% normal and 50% abnormal samples.
    """

    def __init__(self, labels, batch_size=4, num_batches=20):
        if batch_size % 2 != 0:
            raise ValueError("batch_size must be even for balanced sampling.")

        self.labels = labels
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.half_batch = batch_size // 2

        self.normal_indices = [i for i, y in enumerate(labels) if int(y) == 0]
        self.abnormal_indices = [i for i, y in enumerate(labels) if int(y) == 1]

        if len(self.normal_indices) == 0:
            raise ValueError("No normal samples found.")
        if len(self.abnormal_indices) == 0:
            raise ValueError("No abnormal samples found.")

        print("Balanced sampler:")
        print("  Normal samples  :", len(self.normal_indices))
        print("  Abnormal samples:", len(self.abnormal_indices))
        print("  Batch size      :", self.batch_size)
        print("  Batches/epoch   :", self.num_batches)

    def __iter__(self):
        for _ in range(self.num_batches):
            normal_batch = random.sample(self.normal_indices, self.half_batch)
            abnormal_batch = random.sample(self.abnormal_indices, self.half_batch)

            batch = normal_batch + abnormal_batch
            random.shuffle(batch)

            yield batch

    def __len__(self):
        return self.num_batches


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 80)
    print("HeteroVAD-Net Balanced UCF-Crime Training")
    print("=" * 80)
    print("Device:", device)

    clip_len = 16
    frame_size = 224
    batch_size = 4
    epochs = 2
    batches_per_epoch = 20
    learning_rate = 1e-4

    dataset = HeteroVADDataset(
        metadata_csv=METADATA_PATH,
        split="train",
        dataset_name="ucfcrime",
        clip_len=clip_len,
        frame_size=frame_size,
        sampling_mode="random",
    )

    labels = dataset.df["video_label"].tolist()

    sampler = BalancedWeakBatchSampler(
        labels=labels,
        batch_size=batch_size,
        num_batches=batches_per_epoch,
    )

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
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
    print("  batches_per_epoch:", batches_per_epoch)
    print("  learning_rate    :", learning_rate)
    print()

    model.train()

    global_step = 0
    best_loss = float("inf")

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

            labels_cpu = batch["video_label"].detach().cpu().tolist()

            print(
                f"Step {global_step:04d} | "
                f"Batch {batch_idx + 1:03d}/{len(loader):03d} | "
                f"Loss {total_loss.item():.4f} | "
                f"Video {loss_dict['video_loss'].item():.4f} | "
                f"MIL {loss_dict['mil_loss'].item():.4f} | "
                f"Temp {loss_dict['temporal_loss'].item():.4f} | "
                f"Hard {loss_dict['hard_normal_loss'].item():.4f} | "
                f"Labels {labels_cpu}"
            )

        epoch_time = time.time() - epoch_start
        avg_loss = running_loss / max(1, len(loader))

        print("\nEpoch summary:")
        print(f"  Average loss: {avg_loss:.4f}")
        print(f"  Time        : {epoch_time:.2f} seconds")

        checkpoint_path = CHECKPOINT_DIR / "ucf_balanced_latest.pth"

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
                "epoch": epoch + 1,
                "avg_loss": avg_loss,
                "clip_len": clip_len,
                "frame_size": frame_size,
                "feature_dim": 256,
                "hidden_dim": 256,
                "top_k": 4,
            },
            checkpoint_path,
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = CHECKPOINT_DIR / "ucf_balanced_best.pth"

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "global_step": global_step,
                    "epoch": epoch + 1,
                    "avg_loss": avg_loss,
                    "clip_len": clip_len,
                    "frame_size": frame_size,
                    "feature_dim": 256,
                    "hidden_dim": 256,
                    "top_k": 4,
                },
                best_path,
            )

            print("  Best checkpoint updated:", best_path)

    print("\nBalanced UCF-Crime training completed successfully.")
    print("Latest checkpoint:")
    print(CHECKPOINT_DIR / "ucf_balanced_latest.pth")
    print("Best checkpoint:")
    print(CHECKPOINT_DIR / "ucf_balanced_best.pth")


if __name__ == "__main__":
    main()
