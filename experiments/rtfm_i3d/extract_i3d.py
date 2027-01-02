"""I3D-ResNet50 ten-crop features for ShanghaiTech, released files (orig) and same-format files (c1).
Frames are resized to 340x256, RGB 0-255, (x-114.75)/57.375; ten 224x224 crops; windows of 16 frames.
Usage: python3 extract_i3d.py orig|c1 [max_videos]"""
import os, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TMP = Path(os.environ.get("HV_TMP", REPO / "large_files"))
RT = TMP / "rtfm"
sys.path.insert(0, str(RT / "src/pytorch-resnet3d"))
from models import resnet
from eval_common import clip_starts
from src.datasets.unified_clip_constructor import get_frame_files

PROT = sys.argv[1]; assert PROT in ("orig", "c1")
OUT = RT / "feat" / PROT; OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(REPO / "runs/three/data/metadata/metadata_all.csv")
rows = df[df.dataset_name == "shanghaitech"].to_dict("records")

def decode(r):
    if PROT == "c1":
        src, folder = str(TMP / "sh_c1" / f"{r['video_id']}.avi"), False
    else:
        src, folder = r["source_path"], r["input_type"] == "frame_folder"
    size = (340, 256)
    out = []
    if folder:
        for f in get_frame_files(src):
            im = cv2.imread(str(f)); assert im is not None, f
            out.append(cv2.resize(im, size, interpolation=cv2.INTER_LINEAR)[..., ::-1])
    else:
        c = cv2.VideoCapture(src)
        while True:
            ok, im = c.read()
            if not ok: break
            out.append(cv2.resize(im, size, interpolation=cv2.INTER_LINEAR)[..., ::-1])
        c.release()
    n = int(r["num_frames"])
    assert abs(len(out) - n) <= 1, (r["video_id"], len(out), n)
    while len(out) < max(n, 16): out.append(out[-1])
    return np.stack(out[:max(n, 16)])

class Videos(torch.utils.data.Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        cv2.setNumThreads(1)
        r = self.rows[i]
        return r["video_id"], int(r["num_frames"]), decode(r)

def features(net, x):
    x = net.maxpool1(net.relu(net.bn1(net.conv1(x))))
    x = net.maxpool2(net.layer1(x))
    x = net.layer4(net.layer3(net.layer2(x)))
    return net.avgpool(x).flatten(1)

def ten_crop(x):   # x: B,3,T,256,340
    five = [x[..., t:t + 224, l:l + 224] for t, l in ((0, 0), (0, 116), (32, 0), (32, 116), (16, 58))]
    return torch.stack(five + [c.flip(-1) for c in five], 1)

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.45)
    net = resnet.I3Res50(num_classes=400, use_nl=False)
    res = net.load_state_dict(torch.load(RT / "weights/i3d_r50_kinetics.pth", weights_only=True), strict=False)
    assert not res.unexpected_keys and all(k.endswith("num_batches_tracked") for k in res.missing_keys), res
    net = net.cuda().eval()
    todo = [r for r in rows if not (OUT / f"{r['video_id']}.npy").exists()]
    if len(sys.argv) > 2: todo = todo[:int(sys.argv[2])]
    loader = torch.utils.data.DataLoader(Videos(todo), batch_size=None, num_workers=6, prefetch_factor=1, collate_fn=lambda b: b)
    t0, clips = time.time(), 0
    for i, (vid, n, frames) in enumerate(loader):
        frames = torch.from_numpy(np.asarray(frames))
        starts = clip_starts(n, 16)
        got = []
        for a in range(0, len(starts), 2):
            batch = torch.stack([frames[s:s + 16] for s in starts[a:a + 2]]).cuda()
            x = (batch.permute(0, 4, 1, 2, 3).float() - 114.75) / 57.375
            x = ten_crop(x)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                f = features(net, x.flatten(0, 1))
            got.append(f.float().reshape(x.shape[0], 10, 2048).cpu().numpy())
        got = np.concatenate(got); clips += got.shape[0] * 10
        assert np.isfinite(got).all(), vid
        np.save(OUT / f"{vid}.tmp.npy", got); (OUT / f"{vid}.tmp.npy").rename(OUT / f"{vid}.npy")
        if i % 25 == 0 or i == len(todo) - 1:
            print(f"{PROT} {i + 1}/{len(todo)} videos, {clips / (time.time() - t0):.1f} clips/s, "
                  f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    if len(list(OUT.glob("*.npy"))) == 437: (OUT / "DONE").touch()
    print(PROT, "DONE", flush=True)
