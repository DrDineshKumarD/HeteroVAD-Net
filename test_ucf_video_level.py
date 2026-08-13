import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

from src.datasets.heterovad_dataset import HeteroVADDataset
from src.models.heterovad_net import HeteroVADNet


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "ucf_balanced_best.pth"
RESULT_DIR = PROJECT_ROOT / "results" / "within_dataset"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 80)
    print("UCF-Crime Video-Level Evaluation")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)

    clip_len = checkpoint.get("clip_len", 16)
    frame_size = checkpoint.get("frame_size", 224)
    feature_dim = checkpoint.get("feature_dim", 256)
    hidden_dim = checkpoint.get("hidden_dim", 256)
    top_k = checkpoint.get("top_k", 4)

    print("Checkpoint:", CHECKPOINT_PATH)
    print("clip_len  :", clip_len)
    print("frame_size:", frame_size)

    test_dataset = HeteroVADDataset(
        metadata_csv=METADATA_PATH,
        split="test",
        dataset_name="ucfcrime",
        clip_len=clip_len,
        frame_size=frame_size,
        sampling_mode="middle",
    )

    print("UCF-Crime test samples:", len(test_dataset))

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = HeteroVADNet(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        top_k=top_k,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_labels = []
    all_scores = []
    all_video_ids = []
    all_anomaly_classes = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            clips = batch["clip"].to(device, non_blocking=True)
            labels = batch["video_label"].cpu().numpy()

            outputs = model(clips)

            # Use top-k video-level score
            scores = outputs["video_topk_scores"].detach().cpu().numpy()

            all_labels.extend(labels.tolist())
            all_scores.extend(scores.tolist())
            all_video_ids.extend(batch["video_id"])
            all_anomaly_classes.extend(batch["anomaly_class"])

            print(
                f"Processed batch {batch_idx + 1:03d}/{len(test_loader):03d}"
            )

    all_labels = np.array(all_labels)
    all_scores = np.array(all_scores)

    roc_auc = roc_auc_score(all_labels, all_scores)
    pr_auc = average_precision_score(all_labels, all_scores)

    # Simple threshold at 0.5 for checking only
    pred_labels = (all_scores >= 0.5).astype(int)
    f1 = f1_score(all_labels, pred_labels)

    result_df = pd.DataFrame({
        "video_id": all_video_ids,
        "anomaly_class": all_anomaly_classes,
        "label": all_labels,
        "score": all_scores,
        "pred_label_0_5": pred_labels,
    })

    output_csv = RESULT_DIR / "ucf_video_level_middleclip_results.csv"
    result_df.to_csv(output_csv, index=False)

    print("\nEvaluation completed.")
    print("=" * 80)
    print(f"ROC-AUC : {roc_auc:.4f}")
    print(f"PR-AUC  : {pr_auc:.4f}")
    print(f"F1@0.5  : {f1:.4f}")
    print("=" * 80)

    print("\nScore summary:")
    print(result_df.groupby("label")["score"].describe())

    print("\nResults saved to:")
    print(output_csv)


if __name__ == "__main__":
    main()
