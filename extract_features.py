"""CLIP features: one vector for every 16 frames, all videos.

Default: ViT-B/16 and the middle frame. The paper's model uses ViT-L/14 and the middle frame
(set by experiments/). FRAMES_PER_SNIPPET=4 averages the features of four frames.
CLIP_DIR selects another CLIP model and FEATURE_ROOT another output folder.
Finished videos are skipped on a restart.
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from transformers import CLIPVisionModelWithProjection

from eval_common import clip_starts
from src.datasets.unified_clip_constructor import get_frame_files, resize_frame

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("CLIP_DIR", ROOT / "models" / "clip-vit-base-patch16"))
FEATURE_ROOT = Path(os.environ.get("FEATURE_ROOT", ROOT / "features"))
# positions inside a 16-frame snippet whose frames are encoded and averaged
OFFSETS = {1: [8], 4: [2, 6, 10, 14]}[int(os.environ.get("FRAMES_PER_SNIPPET", "1"))]
MEAN = [0.48145466, 0.4578275, 0.40821073]
STD = [0.26862954, 0.26130258, 0.27577711]
CHUNK = 128


def feature_path(row):
    return FEATURE_ROOT / row["dataset_name"] / f"{row.get('file_split', row['split'])}__{row['video_id']}.npy"


def middle_frames(row, positions):
    """Yield one 224x224 RGB frame per position; positions must be increasing."""
    blank = np.zeros((224, 224, 3), np.uint8)
    last, failed = blank, 0
    if row["input_type"] == "frame_folder":
        files = get_frame_files(row["source_path"])
        for p in positions:
            image = cv2.imread(str(files[min(p, len(files) - 1)]))
            if image is None:
                failed += 1
            else:
                last = resize_frame(image, 224)
            yield last
    else:
        cap = cv2.VideoCapture(row["source_path"])
        at = 0
        for p in positions:
            while at < p:
                cap.grab()
                at += 1
            ok, image = cap.read()
            at += 1
            if ok:
                last = resize_frame(image, 224)
            else:
                failed += 1
            yield last
        cap.release()
    if failed > 1:
        print(f"WARNING {failed}/{len(positions)} frames unreadable: {row['source_path']}", flush=True)


class Frames(IterableDataset):
    def __init__(self, rows):
        self.rows = rows

    def __iter__(self):
        info = get_worker_info()
        cv2.setNumThreads(0)
        for row in self.rows[info.id::info.num_workers]:
            n = int(row["num_frames"])
            wanted = [[min(n - 1, s + o) for o in OFFSETS] for s in clip_starts(n, 16)]
            positions = sorted({p for group in wanted for p in group})   # the video is read only forwards
            where = {p: i for i, p in enumerate(positions)}
            index = torch.tensor([[where[p] for p in group] for group in wanted])
            buffer = []
            for i, frame in enumerate(middle_frames(row, positions)):
                buffer.append(frame)
                last = i == len(positions) - 1
                if len(buffer) == CHUNK or last:
                    yield str(feature_path(row)), torch.from_numpy(np.stack(buffer)), index if last else None
                    buffer = []


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="trial only: N videos per group")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "data" / "metadata" / "metadata_all.csv")
    if args.limit:
        held = set(pd.read_csv(ROOT / "data" / "metadata" / "val_split.csv")["key"])
        df["held"] = (df.dataset_name + "/" + df.video_id.astype(str)).isin(held)
        df = df.groupby(["dataset_name", "split", "video_label", "held"]).head(args.limit)
    rows = df.to_dict("records")
    paths = [feature_path(r) for r in rows]
    if len(set(paths)) != len(paths):
        raise ValueError("Two videos would share one feature file")
    for p in {p.parent for p in paths}:
        p.mkdir(parents=True, exist_ok=True)
    todo = [r for r, p in zip(rows, paths) if not p.exists()]
    todo.sort(key=lambda r: -int(r["num_frames"]))
    print(f"videos: {len(rows)}, still to do: {len(todo)}", flush=True)
    if not todo:
        return

    model = CLIPVisionModelWithProjection.from_pretrained(MODEL_DIR).cuda().eval()
    mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)
    loader = DataLoader(Frames(todo), batch_size=None, num_workers=min(args.workers, len(todo)),
                        prefetch_factor=2, pin_memory=True)
    parts, done = {}, 0
    for path, frames, index in loader:
        x = frames.cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255).sub_(mean).div_(std)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(pixel_values=x).image_embeds
        parts.setdefault(path, []).append(out.float().cpu().numpy())
        if index is not None:
            temp = Path(path + ".tmp.npy")
            np.save(temp, np.concatenate(parts.pop(path))[index.numpy()].mean(axis=1).astype(np.float16))
            temp.rename(path)
            done += 1
            if done % 200 == 0 or done == len(todo):
                print(f"done {done}/{len(todo)}", flush=True)
    if done != len(todo):
        raise RuntimeError(f"only {done} of {len(todo)} videos finished")


if __name__ == "__main__":
    main()
