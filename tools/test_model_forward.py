import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader

from src.datasets.heterovad_dataset import HeteroVADDataset
from src.models.heterovad_net import HeteroVADNet


METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "metadata_all.csv"


def test_forward(dataset_name, split):
    print("=" * 80)
    print(f"Testing model forward: dataset={dataset_name}, split={split}")
    print("=" * 80)

    dataset = HeteroVADDataset(
        metadata_csv=METADATA_PATH,
        split=split,
        dataset_name=dataset_name,
        clip_len=16,
        frame_size=224,
        sampling_mode="middle",
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))

    clips = batch["clip"]

    print("Input clip shape:", clips.shape)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    model = HeteroVADNet(
        feature_dim=256,
        hidden_dim=256,
        top_k=4,
    ).to(device)

    clips = clips.to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(clips)

    print("frame_features shape       :", outputs["frame_features"].shape)
    print("temporal_features shape    :", outputs["temporal_features"].shape)
    print("clip_features shape        :", outputs["clip_features"].shape)
    print("video_features shape       :", outputs["video_features"].shape)
    print("clip_logits shape          :", outputs["clip_logits"].shape)
    print("clip_scores shape          :", outputs["clip_scores"].shape)
    print("video_topk_logits shape    :", outputs["video_topk_logits"].shape)
    print("video_topk_scores shape    :", outputs["video_topk_scores"].shape)
    print("video_direct_logits shape  :", outputs["video_direct_logits"].shape)
    print("video_direct_scores shape  :", outputs["video_direct_scores"].shape)

    print("\nSample output values:")
    print("clip_scores[0]       :", outputs["clip_scores"][0].detach().cpu())
    print("video_topk_scores    :", outputs["video_topk_scores"].detach().cpu())
    print("video_direct_scores  :", outputs["video_direct_scores"].detach().cpu())

    print("\nForward pass successful.")


def main():
    test_forward("ucfcrime", "train")
    test_forward("shanghaitech", "test")
    test_forward("ucsd", "train")

    print("=" * 80)
    print("All model forward tests completed.")
    print("=" * 80)


if __name__ == "__main__":
    main()
