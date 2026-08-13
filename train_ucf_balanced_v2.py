import sys
from pathlib import Path
import time
import random
import csv

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Sampler

from src.datasets.heterovad_dataset import HeteroVADDataset
from src.models.heterovad_net import HeteroVADNet
from src.losses.adaptive_loss import AdaptiveHeteroVADLoss


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR = PROJECT_ROOT / "results" / "logs"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


class BalancedWeakBatchSampler(Sampler):
    def __init__(self, labels, batch_size=8, num_batches=100):
        if batch_size % 2 != 0:
            raise ValueError("batch_size must be even.")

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


def save_checkpoint(path, model, optimizer, epoch, global_step, avg_loss, settings):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "avg_loss": avg_loss,
            **settings,
        },
        path,
    )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 80)
    print("HeteroVAD-Net Balanced UCF-Crime Training V2")
    print("=" * 80)
    print("Device:", device)

    clip_len = 16
    frame_size = 224
    batch_size = 8
    epochs = 10
    batches_per_epoch = 100
    learning_rate = 1e-4

    feature_dim = 256
    hidden_dim = 256
    top_k = 4

    settings = {
        "clip_len": clip_len,
        "frame_size": frame_size,
        "feature_dim": feature_dim,
        "hidden_dim": hidden_dim,
        "top_k": top_k,
    }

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
        num_workers=4,
        pin_memory=True,
    )

    model = HeteroVADNet(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        top_k=top_k,
    ).to(device)

    criterion = AdaptiveHeteroVADLoss(
        lambda_video=1.0,
        lambda_mil=1.0,
        lambda_normality=0.1,
        lambda_temporal=0.1,
        lambda_hard=0.5,
        mil_margin=1.0,
        hard_threshold=0.5,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    print("\nTraining settings:")
    print("  clip_len          :", clip_len)
    print("  frame_size        :", frame_size)
    print("  batch_size        :", batch_size)
    print("  epochs            :", epochs)
    print("  batches_per_epoch :", batches_per_epoch)
    print("  learning_rate     :", learning_rate)
    print("  lambda_hard       : 0.5")
    print("  lambda_normality  : 0.1")
    print()

    log_path = LOG_DIR / "ucf_balanced_v2_training_log.csv"

    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "step",
            "total_loss",
            "video_loss",
            "mil_loss",
            "normality_loss",
            "temporal_loss",
            "hard_normal_loss",
        ])

    model.train()

    global_step = 0
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        running_loss = 0.0

        print("=" * 80)
        print(f"Epoch {epoch}/{epochs}")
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

            if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
                labels_cpu = batch["video_label"].detach().cpu().tolist()

                print(
                    f"Step {global_step:05d} | "
                    f"Batch {batch_idx + 1:03d}/{len(loader):03d} | "
                    f"Loss {total_loss.item():.4f} | "
                    f"Video {loss_dict['video_loss'].item():.4f} | "
                    f"MIL {loss_dict['mil_loss'].item():.4f} | "
                    f"Norm {loss_dict['normality_loss'].item():.4f} | "
                    f"Temp {loss_dict['temporal_loss'].item():.4f} | "
                    f"Hard {loss_dict['hard_normal_loss'].item():.4f} | "
                    f"Labels {labels_cpu}"
                )

            with open(log_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    epoch,
                    global_step,
                    total_loss.item(),
                    loss_dict["video_loss"].item(),
                    loss_dict["mil_loss"].item(),
                    loss_dict["normality_loss"].item(),
                    loss_dict["temporal_loss"].item(),
                    loss_dict["hard_normal_loss"].item(),
                ])

        epoch_time = time.time() - epoch_start
        avg_loss = running_loss / max(1, len(loader))

        print("\nEpoch summary:")
        print(f"  Average loss: {avg_loss:.4f}")
        print(f"  Time        : {epoch_time:.2f} seconds")

        latest_path = CHECKPOINT_DIR / "ucf_balanced_v2_latest.pth"
        save_checkpoint(
            latest_path,
            model,
            optimizer,
            epoch,
            global_step,
            avg_loss,
            settings,
        )

        if avg_loss < best_loss:
            best_loss = avg_loss

            best_path = CHECKPOINT_DIR / "ucf_balanced_v2_best.pth"
            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                global_step,
                avg_loss,
                settings,
            )

            print("  Best checkpoint updated:", best_path)

    print("\nTraining V2 completed successfully.")
    print("Latest checkpoint:")
    print(CHECKPOINT_DIR / "ucf_balanced_v2_latest.pth")
    print("Best checkpoint:")
    print(CHECKPOINT_DIR / "ucf_balanced_v2_best.pth")
    print("Training log:")
    print(log_path)


if __name__ == "__main__":
    main()
