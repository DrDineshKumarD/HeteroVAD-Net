"""Second encoder: torchvision R3D-18 (Kinetics-400 weights from the torch cache), 512 values per 16 frames.
    python3 extract_r3d.py orig|c1|c2
orig = the files as released, c1 = all videos re-encoded as MPEG-1, c2 = every frame 224x224 + JPEG quality 50."""
import os, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torchvision
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from eval_common import clip_starts
from extract_features import feature_path
import extract_features as E
from src.datasets.unified_clip_constructor import get_frame_files

P = sys.argv[1]
TMP = Path(os.environ.get("HV_TMP", Path(__file__).resolve().parents[3] / "large_files"))
E.FEATURE_ROOT = TMP / f"r3d_{P}"
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(1, 3, 1, 1, 1)
WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/r3d_18-b3b3357e.pth"


def frames(row):
    if P == "c1":
        row = {**row, "source_path": str(TMP / "sh_c1" / f"{row['video_id']}.avi"), "input_type": "video"}
    if row["input_type"] == "frame_folder":
        for f in get_frame_files(row["source_path"]):
            yield cv2.imread(str(f))
    else:
        c = cv2.VideoCapture(row["source_path"])
        while True:
            ok, im = c.read()
            if not ok:
                return
            yield im


def small(im):
    if P == "c2":
        ok, buf = cv2.imencode(".jpg", cv2.resize(im, (224, 224)), [cv2.IMWRITE_JPEG_QUALITY, 50])
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    im = cv2.resize(im, (171, 128))[8:120, 29:141]
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


class Videos(IterableDataset):
    def __init__(self, rows):
        self.rows = rows

    def __iter__(self):
        info = get_worker_info()
        cv2.setNumThreads(0)
        for row in self.rows[info.id::info.num_workers]:
            n = int(row["num_frames"])
            x = [small(f) for f in frames(row)]
            clips = np.stack([np.stack([x[min(s + k, len(x) - 1)] for k in range(16)]) for s in clip_starts(n, 16)])
            yield str(feature_path(row)), torch.from_numpy(clips)


if __name__ == "__main__":
    df = pd.read_csv("data/metadata/metadata_all.csv")
    rows = df[df.dataset_name == "shanghaitech"].to_dict("records")
    (E.FEATURE_ROOT / "shanghaitech").mkdir(parents=True, exist_ok=True)
    model = torchvision.models.video.r3d_18()
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True))
    model.fc = torch.nn.Identity()
    model.cuda().eval()
    mean, std = MEAN.cuda(), STD.cuda()
    done = 0
    for path, clips in DataLoader(Videos(rows), batch_size=None, num_workers=12, prefetch_factor=2):
        out = []
        with torch.no_grad():
            for i in range(0, len(clips), 32):
                x = clips[i:i + 32].cuda().permute(0, 4, 1, 2, 3).float().div_(255).sub_(mean).div_(std)
                out.append(model(x).cpu().numpy())
        np.save(path, np.concatenate(out).astype(np.float16))
        done += 1
        if done % 100 == 0 or done == len(rows):
            print(f"done {done}/{len(rows)}", flush=True)
