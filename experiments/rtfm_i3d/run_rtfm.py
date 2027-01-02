"""Official RTFM (github.com/tianyu0207/RTFM, commit cf938f4) on I3D ten-crop features of ShanghaiTech.
model.py, train.py, dataset.py, test_10crop.py and utils.py are imported unchanged. Only these differ from main.py:
visdom is replaced by a dummy (no server), np.int is restored for new NumPy, the list files point to our features,
training items are kept in GPU memory (same values), seeds are set, and the model used is the one at the last step.
Usage: python3 run_rtfm.py orig|c1 SEED [--best] [--steps N]   (--best: also test every --every steps after 200; main.py does this every 5 steps)"""
import argparse, contextlib, io, json, os, random, shutil, sys, time, types
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score

dummy = types.ModuleType("visdom")
class _Vis:
    def __init__(self, *a, **k): pass
    def __getattr__(self, name): return lambda *a, **k: None
dummy.Visdom = _Vis
sys.modules["visdom"] = dummy
np.int = int
os.environ["MPLBACKEND"] = "Agg"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SHM = Path(os.environ.get("HV_TMP", REPO / "large_files")) / "rtfm"   # RTFM code, features, checkpoints
sys.path.insert(0, str(SHM / "src/RTFM"))
from eval_common import clip_starts, frame_labels
import option, model as rtfm_model, train as rtfm_train, dataset as rtfm_dataset, test_10crop, utils

ap = argparse.ArgumentParser()
ap.add_argument("prot", choices=["orig", "c1"]); ap.add_argument("seed", type=int)
ap.add_argument("--best", action="store_true"); ap.add_argument("--steps", type=int, default=None); ap.add_argument("--every", type=int, default=100)
a = ap.parse_args()
PROTS = ["orig", "c1"]
device = torch.device("cuda")
torch.cuda.set_per_process_memory_fraction(0.4)

df = pd.read_csv(REPO / "runs/three/data/metadata/metadata_all.csv")
rows = df[df.dataset_name == "shanghaitech"].to_dict("records")
by_id = {r["video_id"]: r for r in rows}
test_rows = [r for r in rows if r["split"] == "test"]
LABELS = [frame_labels("shanghaitech", r, int(r["num_frames"]), None) for r in test_rows]

def official_ids(name):
    lines = (SHM / "src/RTFM/list" / name).read_text().split()
    return [Path(x).name[:-len("_i3d.npy")] for x in lines]

train_ids, test_ids = official_ids("shanghai-i3d-train-10crop.list"), official_ids("shanghai-i3d-test-10crop.list")
assert len(train_ids) == 238 and len(test_ids) == 199 and set(test_ids) == {r["video_id"] for r in test_rows}
assert all(int(by_id[v]["video_label"]) == (i < 63) for i, v in enumerate(train_ids))

def work_dir(p):
    """Folder with the list/ files that the official code reads. Normal test videos are cut to (frames+12)//16 clips
    so that their total length equals the authors' gt-sh.npy (all of those frames are labelled normal)."""
    w = SHM / "work" / p
    if (w / "ready").exists(): return w
    (w / "list").mkdir(parents=True, exist_ok=True); (w / "test_cut").mkdir(exist_ok=True)
    feat = SHM / "feat" / p
    (w / "list/shanghai-i3d-train-10crop.list").write_text("".join(f"{feat / v}.npy\n" for v in train_ids))
    paths, total = [], 0
    for v in test_ids:
        f = np.load(feat / f"{v}.npy")
        if int(by_id[v]["video_label"]) == 0:
            f = f[:(int(by_id[v]["num_frames"]) + 12) // 16]
            out = w / "test_cut" / f"{v}.npy"; np.save(out, f); paths.append(out)
        else:
            paths.append(feat / f"{v}.npy")
        total += len(f)
    gt = SHM / "src/RTFM/list/gt-sh.npy"
    assert total * 16 == len(np.load(gt)), (total * 16, len(np.load(gt)))
    (w / "list/shanghai-i3d-test-10crop.list").write_text("".join(f"{x}\n" for x in paths))
    shutil.copy(gt, w / "list/gt-sh.npy")
    (w / "ready").touch()
    return w

class Cached(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.items = [(torch.from_numpy(x).to(device), y) for x, y in (ds[i] for i in range(len(ds)))]  # same values, kept on the GPU
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
args = option.parser.parse_args([])
if a.steps: args.max_epoch = a.steps
lr = eval(args.lr)

FEAT = {p: {v: np.load(SHM / "feat" / p / f"{v}.npy") for v in test_ids} for p in PROTS
        if (SHM / "feat" / p / "DONE").exists()}
assert a.prot in FEAT, "features not complete"
TEST = {}
for p in FEAT:
    os.chdir(work_dir(p))
    with contextlib.redirect_stdout(io.StringIO()):
        ds = rtfm_dataset.Dataset(args, test_mode=True)
        TEST[p] = [torch.from_numpy(ds[i]) for i in range(len(ds))]
os.chdir(work_dir(a.prot))
with contextlib.redirect_stdout(io.StringIO()):
    nset = Cached(rtfm_dataset.Dataset(args, test_mode=False, is_normal=True))
    aset = Cached(rtfm_dataset.Dataset(args, test_mode=False, is_normal=False))
assert (len(nset), len(aset)) == (175, 63)
nloader = torch.utils.data.DataLoader(nset, batch_size=args.batch_size, shuffle=True, drop_last=True)
aloader = torch.utils.data.DataLoader(aset, batch_size=args.batch_size, shuffle=True, drop_last=True)

net = rtfm_model.Model(args.feature_size, args.batch_size).to(device)
opt = torch.optim.Adam(net.parameters(), lr=lr[0], weight_decay=0.005)
viz = utils.Visualizer()

def official_auc(p):
    with contextlib.redirect_stdout(io.StringIO()):
        return 100 * float(test_10crop.test(TEST[p], net, types.SimpleNamespace(dataset="shanghai"), viz, device))

def test_in(p):
    """official test function; inputs as its DataLoader would give them: (1, T, 10, 2048)"""
    os.chdir(work_dir(p)); v = official_auc(p); os.chdir(work_dir(a.prot)); return v

TEST = {p: [x.unsqueeze(0) for x in TEST[p]] for p in TEST}
best, best_step, t0 = -1.0, 0, time.time()
for step in range(1, args.max_epoch + 1):
    if (step - 1) % len(nloader) == 0: nit = iter(nloader)
    if (step - 1) % len(aloader) == 0: ait = iter(aloader)
    rtfm_train.train(nit, ait, net, args.batch_size, opt, viz, device)
    if a.best and step % a.every == 0 and step > 200:
        auc = official_auc(a.prot)
        if auc > best:
            best, best_step = auc, step
    if step % 500 == 0 or step == args.max_epoch or step == 50:
        print(f"{a.prot} seed {a.seed} step {step} {time.time() - t0:.0f} s, peak GPU "
              f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB" + (f", best {best:.2f} at {best_step}" if a.best else ""), flush=True)

net.eval()

@torch.no_grad()
def clip_scores(f):
    x = torch.from_numpy(f).float().to(device).permute(1, 0, 2).unsqueeze(0)
    return net(x)[6][0, :, 0].cpu().numpy()

def paper_metrics(p):
    """same frame-level protocol as every other method in the paper"""
    frames, videos, within = [], [], []
    for r, y in zip(test_rows, LABELS):
        n, s = int(r["num_frames"]), clip_scores(FEAT[p][r["video_id"]])
        total, count = np.zeros(n), np.zeros(n)
        for start, v in zip(clip_starts(n, 16), s):
            total[start:start + 16] += v
            count[start:start + 16] += 1
        fs = total / count
        frames.append(fs); videos.append(float(np.sort(s)[-5:].mean()))
        if 0 < y.sum() < n:
            within.append(roc_auc_score(y, fs))
    labels = [int(r["video_label"]) for r in test_rows]
    abn = [i for i, lab in enumerate(labels) if lab]
    return {"frame_auc": 100 * roc_auc_score(np.concatenate(LABELS), np.concatenate(frames)),
            "video_auc": 100 * roc_auc_score(labels, videos),
            "abnormal_only_auc": 100 * roc_auc_score(np.concatenate([LABELS[i] for i in abn]), np.concatenate([frames[i] for i in abn])),
            "within_auc": 100 * float(np.mean(within))}

if a.steps:
    t = time.time(); print("one official test:", round(official_auc(a.prot), 2), f"{time.time() - t:.1f} s")
    print(paper_metrics(a.prot))
else:
    res = HERE / "results"; res.mkdir(exist_ok=True)
    (SHM / "ckpt").mkdir(exist_ok=True)
    torch.save(net.state_dict(), SHM / "ckpt" / f"{a.prot}_s{a.seed}_last.pt")
    for p in FEAT:
        line = {"train": a.prot, "seed": a.seed, "test": p, "steps": args.max_epoch, **paper_metrics(p),
                "official_auc_last": test_in(p)}
        if a.best and p == a.prot:
            line.update(official_auc_best=best, best_step=best_step)
        with open(res / "rtfm_runs.jsonl", "a") as fh: fh.write(json.dumps(line) + "\n")
        print(line, flush=True)
    print("DONE", flush=True)
