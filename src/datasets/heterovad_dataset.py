from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.datasets.unified_clip_constructor import load_clip, sample_start_index


class HeteroVADDataset(Dataset):
    def __init__(
        self,
        metadata_csv,
        split="train",
        dataset_name=None,
        clip_len=16,
        frame_size=224,
        sampling_mode="random",
    ):
        self.metadata_csv = Path(metadata_csv)
        self.split = split
        self.dataset_name = dataset_name
        self.clip_len = clip_len
        self.frame_size = frame_size
        self.sampling_mode = sampling_mode

        if not self.metadata_csv.exists():
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_csv}")

        self.df = pd.read_csv(self.metadata_csv)

        # Filter by split
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        # Optional filter by dataset name
        if dataset_name is not None:
            self.df = self.df[self.df["dataset_name"] == dataset_name].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(
                f"No samples found for split={split}, dataset_name={dataset_name}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        source_path = row["source_path"]
        input_type = row["input_type"]
        num_frames = int(row["num_frames"])

        start = sample_start_index(
            num_frames=num_frames,
            clip_len=self.clip_len,
            mode=self.sampling_mode,
        )

        clip = load_clip(
            source_path=source_path,
            input_type=input_type,
            start=start,
            clip_len=self.clip_len,
            frame_size=self.frame_size,
        )

        # Current clip shape: [T, H, W, C]
        # Convert to PyTorch format: [T, C, H, W]
        clip = torch.from_numpy(clip).permute(0, 3, 1, 2).float()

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
            "annotation_path": "" if pd.isna(row["annotation_path"]) else row["annotation_path"],
            "mask_path": "" if pd.isna(row["mask_path"]) else row["mask_path"],
        }

        return sample
