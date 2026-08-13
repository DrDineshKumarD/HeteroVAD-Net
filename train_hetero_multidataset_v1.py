import sys
from pathlib import Path
import argparse
import time
import random

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from src.datasets.unified_clip_constructor import load_clip, sample_start_index
from src.models.heterovad_net import HeteroVADNet
from src.losses.adaptive_loss import AdaptiveHeteroVADLoss


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
LOG_DIR = PROJECT_ROOT / "results" / "logs"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


class BalancedHeteroTrainDataset(Dataset):
    def __init__(
        self,
        metadata_csv,
        clip_len=16,
        frame_size=224,
        batches_per_epoch=100,
        batch_size=8,
    ):
        self.metadata_csv = Path(metadata_csv)
        self.clip_len = clip_len
        self.frame_size = frame_size
        self.batches_per_epoch = batches_per_epoch
        self.batch_size = batch_size

        df = pd.read_csv(self.metadata_csv)
        df = df[df["split"] == "train"].reset_index(drop=True)

        self.pools = {}

        self.pools["ucf_anomaly"] = df[
            (df["dataset_name"] == "ucfcrime") &
            (df["supervision_type"] == "weak_video") &
            (df["video_label"] == 1)
        ].to_dict("records")

        self.pools["ucf_normal"] = df[
            (df["dataset_name"] == "ucfcrime") &
            (df["supervision_type"] == "weak_video") &
            (df["video_label"] == 0)
        ].to_dict("records")

        self.pools["xd_anomaly"] = df[
            (df["dataset_name"] == "xdviolence") &
            (df["supervision_type"] == "weak_video") &
            (df["video_label"] == 1)
        ].to_dict("records")

        self.pools["xd_normal"] = df[
            (df["dataset_name"] == "xdviolence") &
            (df["supervision_type"] == "weak_video") &
            (df["video_label"] == 0)
        ].to_dict("records")

        self.pools["normal_only"] = df[
            (df["supervision_type"] == "normal_only") &
            (df["video_label"] == 0)
        ].to_dict("records")

        self.pattern = [
            "ucf_anomaly",
            "ucf_normal",
            "xd_anomaly",
            "xd_normal",
            "normal_only",
            "normal_only",
            "ucf_anomaly",
            "xd_anomaly",
        ]

        for pool_name, records in self.pools.items():
            if len(records) == 0:
                raise ValueError(f"Pool is empty: {pool_name}")

    def print_summary(self):
        print("Balanced heterogeneous training pools:")
        for pool_name, records in self.pools.items():
            print(f"  {pool_name:12s}: {len(records)} samples")

        print("\nBatch pattern:")
        print("  " + " -> ".join(self.pattern))

        print("\nApproximate per batch:")
        print("  Weak anomaly samples : 4")
        print("  Weak normal samples  : 2")
        print("  Normal-only samples  : 2")

    def __len__(self):
        return self.batches_per_epoch * self.batch_size

    def __getitem__(self, index):
        bucket_name = self.pattern[index % len(self.pattern)]
        records = self.pools[bucket_name]

        row = records[random.randint(0, len(records) - 1)]

        source_path = row["source_path"]
        input_type = row["input_type"]
        num_frames = int(row["num_frames"])

        start = sample_start_index(
            num_frames=num_frames,
            clip_len=self.clip_len,
            mode="random",
        )

        clip = load_clip(
            source_path=source_path,
            input_type=input_type,
            start=start,
            clip_len=self.clip_len,
            frame_size=self.frame_size,
        )

        clip = torch.from_numpy(clip).permute(0, 3, 1, 2).float()

        annotation_path = row.get("annotation_path", "")
        mask_path = row.get("mask_path", "")

        if pd.isna(annotation_path):
            annotation_path = ""

        if pd.isna(mask_path):
            mask_path = ""

        sample = {
            "clip": clip,
            "dataset_name": row["dataset_name"],
            "video_id": row["video_id"],
            "input_type": row["input_type"],
            "split": row["split"],
            "video_label": torch.tensor(int(row["video_label"]), dtype=torch.long),
            "anomaly_class": row["anomaly_class"],
            "scene_id": row["scene_id"],
            "supervision_type": row["supervision_type"],
            "num_frames": torch.tensor(num_frames, dtype=torch.long),
            "start_index": torch.tensor(start, dtype=torch.long),
            "source_path": row["source_path"],
            "annotation_path": annotation_path,
            "mask_path": mask_path,
            "bucket_name": bucket_name,
        }

        return sample


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    avg_loss,
    clip_len,
    frame_size,
    feature_dim,
    hidden_dim,
    top_k,
):
    checkpoint = {
        "epoch": epoch,
        "avg_loss": avg_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "clip_len": clip_len,
        "frame_size": frame_size,
        "feature_dim": feature_dim,
        "hidden_dim": hidden_dim,
        "top_k": top_k,
    }

    torch.save(checkpoint, path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batches_per_epoch", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--clip_len", type=int, default=16)
    parser.add_argument("--frame_size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument(
        "--pretrained_checkpoint",
        type=str,
        default=str(CHECKPOINT_DIR / "ucf_balanced_best.pth"),
    )

    args = parser.parse_args()

    print("=" * 80)
    print("HeteroVAD-Net Heterogeneous Multi-Dataset Training V1")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    torch.backends.cudnn.benchmark = True

    dataset = BalancedHeteroTrainDataset(
        metadata_csv=METADATA_PATH,
        clip_len=args.clip_len,
        frame_size=args.frame_size,
        batches_per_epoch=args.batches_per_epoch,
        batch_size=args.batch_size,
    )

    dataset.print_summary()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    feature_dim = 256
    hidden_dim = 256
    top_k = 4

    model = HeteroVADNet(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        top_k=top_k,
    ).to(device)

    pretrained_path = Path(args.pretrained_checkpoint)

    if pretrained_path.exists():
        print("\nLoading pretrained checkpoint:")
        print(pretrained_path)

        checkpoint = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

        feature_dim = checkpoint.get("feature_dim", feature_dim)
        hidden_dim = checkpoint.get("hidden_dim", hidden_dim)
        top_k = checkpoint.get("top_k", top_k)

        print("Pretrained checkpoint loaded successfully.")
    else:
        print("\nNo pretrained checkpoint found. Training from scratch.")

    criterion = AdaptiveHeteroVADLoss(
        lambda_video=1.0,
        lambda_mil=1.0,
        lambda_normality=0.2,
        lambda_temporal=0.1,
        lambda_hard=0.3,
        mil_margin=1.0,
        hard_threshold=0.5,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    print("\nTraining settings:")
    print(f"  epochs            : {args.epochs}")
    print(f"  batches_per_epoch : {args.batches_per_epoch}")
    print(f"  batch_size        : {args.batch_size}")
    print(f"  clip_len          : {args.clip_len}")
    print(f"  frame_size        : {args.frame_size}")
    print(f"  learning_rate     : {args.lr}")
    print(f"  weight_decay      : {args.weight_decay}")
    print(f"  num_workers       : {args.num_workers}")

    print("\nLoss weights:")
    print("  lambda_video      : 1.0")
    print("  lambda_mil        : 1.0")
    print("  lambda_normality  : 0.2")
    print("  lambda_temporal   : 0.1")
    print("  lambda_hard       : 0.3")

    best_loss = float("inf")
    log_rows = []

    latest_ckpt = CHECKPOINT_DIR / "hetero_multidataset_v1_latest.pth"
    best_ckpt = CHECKPOINT_DIR / "hetero_multidataset_v1_best.pth"
    log_csv = LOG_DIR / "hetero_multidataset_v1_training_log.csv"

    for epoch in range(1, args.epochs + 1):
        print("\n" + "=" * 80)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 80)

        model.train()

        epoch_loss = 0.0
        epoch_video_loss = 0.0
        epoch_mil_loss = 0.0
        epoch_normality_loss = 0.0
        epoch_temporal_loss = 0.0
        epoch_hard_loss = 0.0

        start_time = time.time()

        for batch_idx, batch in enumerate(loader, start=1):
            clips = batch["clip"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(clips)
            total_loss, loss_dict = criterion(outputs, batch)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += float(loss_dict["total_loss"])
            epoch_video_loss += float(loss_dict["video_loss"])
            epoch_mil_loss += float(loss_dict["mil_loss"])
            epoch_normality_loss += float(loss_dict["normality_loss"])
            epoch_temporal_loss += float(loss_dict["temporal_loss"])
            epoch_hard_loss += float(loss_dict["hard_normal_loss"])

            if batch_idx == 1:
                print("First batch:")
                print("  dataset_name     :", list(batch["dataset_name"]))
                print("  bucket_name      :", list(batch["bucket_name"]))
                print("  video_label      :", batch["video_label"].tolist())
                print("  supervision_type :", list(batch["supervision_type"]))

            if batch_idx % 10 == 0 or batch_idx == 1:
                print(
                    f"Batch [{batch_idx:03d}/{len(loader):03d}] "
                    f"loss={float(loss_dict['total_loss']):.4f} "
                    f"video={float(loss_dict['video_loss']):.4f} "
                    f"mil={float(loss_dict['mil_loss']):.4f} "
                    f"norm={float(loss_dict['normality_loss']):.4f} "
                    f"temp={float(loss_dict['temporal_loss']):.4f} "
                    f"hard={float(loss_dict['hard_normal_loss']):.4f}"
                )

        num_batches = len(loader)
        avg_loss = epoch_loss / num_batches
        avg_video_loss = epoch_video_loss / num_batches
        avg_mil_loss = epoch_mil_loss / num_batches
        avg_normality_loss = epoch_normality_loss / num_batches
        avg_temporal_loss = epoch_temporal_loss / num_batches
        avg_hard_loss = epoch_hard_loss / num_batches

        elapsed = time.time() - start_time

        print("\nEpoch summary:")
        print(f"  avg_loss           : {avg_loss:.4f}")
        print(f"  avg_video_loss     : {avg_video_loss:.4f}")
        print(f"  avg_mil_loss       : {avg_mil_loss:.4f}")
        print(f"  avg_normality_loss : {avg_normality_loss:.4f}")
        print(f"  avg_temporal_loss  : {avg_temporal_loss:.4f}")
        print(f"  avg_hard_loss      : {avg_hard_loss:.4f}")
        print(f"  time_seconds       : {elapsed:.2f}")

        log_rows.append({
            "epoch": epoch,
            "avg_loss": avg_loss,
            "avg_video_loss": avg_video_loss,
            "avg_mil_loss": avg_mil_loss,
            "avg_normality_loss": avg_normality_loss,
            "avg_temporal_loss": avg_temporal_loss,
            "avg_hard_loss": avg_hard_loss,
            "time_seconds": elapsed,
        })

        pd.DataFrame(log_rows).to_csv(log_csv, index=False)

        save_checkpoint(
            path=latest_ckpt,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            avg_loss=avg_loss,
            clip_len=args.clip_len,
            frame_size=args.frame_size,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            top_k=top_k,
        )

        if avg_loss < best_loss:
            best_loss = avg_loss

            save_checkpoint(
                path=best_ckpt,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                avg_loss=avg_loss,
                clip_len=args.clip_len,
                frame_size=args.frame_size,
                feature_dim=feature_dim,
                hidden_dim=hidden_dim,
                top_k=top_k,
            )

            print("  Best checkpoint updated.")

    print("\n" + "=" * 80)
    print("Heterogeneous multi-dataset training completed.")
    print("=" * 80)
    print("Latest checkpoint:")
    print(latest_ckpt)
    print("Best checkpoint:")
    print(best_ckpt)
    print("Training log:")
    print(log_csv)


if __name__ == "__main__":
    main()
