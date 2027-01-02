"""Step 4. ShanghaiTech only: does the file format also drive other training methods and another encoder?
    python3 methods.py clip|r3d
Methods: ours (the SHT-only model of the three-dataset study), MIL ranking (Sultani et al. 2018) and RTFM (Tian et al. 2021),
both re-implemented here on one feature vector per 16 frames (no ten-crop). MIL and RTFM use a fixed number of
steps and the last model; no held-back or test result selects anything for them."""
import os
import random
import subprocess
import sys
from pathlib import Path

ENC = sys.argv[1]
os.environ["FEATURE_DIM"] = "768" if ENC == "clip" else "512"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from eval_common import clip_starts, frame_labels
from train_features import FeatureHeteroVAD, snippet_scores
from training_plan import key, validation_keys

ROOT = Path(__file__).resolve().parent
R8, R9 = ROOT.parents[1] / "three", ROOT.parent
TMP = Path(os.environ.get("HV_TMP", ROOT.parents[2] / "large_files"))
DIM = int(os.environ["FEATURE_DIM"])
PROT = ["orig", "c1", "c2"]
DIRS = ({"orig": str(TMP / "feat_l14"), "c1": str(TMP / "feat_c1"), "c2": str(TMP / "feat_c2")}
        if ENC == "clip" else {p: str(TMP / f"r3d_{p}") for p in PROT})

df = pd.read_csv(ROOT / "data/metadata/metadata_all.csv")
held = validation_keys(df, ROOT / "data/metadata/val_split.csv")
rows = df[df.dataset_name == "shanghaitech"].to_dict("records")
train_rows = [r for r in rows if r["split"] == "train" and key(r) not in held]
test_rows = [r for r in rows if r["split"] == "test"]
FEAT = {p: {r["video_id"]: np.load(Path(DIRS[p]) / "shanghaitech" / f"{r['file_split']}__{r['video_id']}.npy").astype(np.float32)
            for r in rows} for p in PROT}
LABELS = [frame_labels("shanghaitech", r, int(r["num_frames"]), None) for r in test_rows]


def segments(f, t=32):
    edges = np.linspace(0, len(f), t + 1, dtype=int)
    return np.stack([f[a:b].mean(0) if b > a else f[min(a, len(f) - 1)] for a, b in zip(edges[:-1], edges[1:])])


def l2(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def mil_net():
    return nn.Sequential(nn.Linear(DIM, 512), nn.ReLU(), nn.Dropout(0.6), nn.Linear(512, 32), nn.Dropout(0.6),
                         nn.Linear(32, 1), nn.Sigmoid())


class NonLocal(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.g, self.theta, self.phi = (nn.Conv1d(c, c // 2, 1) for _ in range(3))
        self.w = nn.Sequential(nn.Conv1d(c // 2, c, 1), nn.BatchNorm1d(c))
        nn.init.zeros_(self.w[1].weight)
        nn.init.zeros_(self.w[1].bias)

    def forward(self, x):
        att = self.theta(x).transpose(1, 2) @ self.phi(x) / x.shape[2]
        y = (att @ self.g(x).transpose(1, 2)).transpose(1, 2)
        return self.w(y) + x


class RTFM(nn.Module):
    """Multi-scale temporal network + three-layer scorer, channel widths scaled from 2048 to DIM."""

    def __init__(self):
        super().__init__()
        c = DIM // 4
        self.dil = nn.ModuleList([nn.Sequential(nn.Conv1d(DIM, c, 3, dilation=d, padding=d), nn.ReLU(), nn.BatchNorm1d(c))
                                  for d in (1, 2, 4)])
        self.reduce = nn.Sequential(nn.Conv1d(DIM, c, 1, bias=False), nn.ReLU())
        self.non_local = NonLocal(c)
        self.fuse = nn.Sequential(nn.Conv1d(DIM, DIM, 3, padding=1, bias=False), nn.ReLU(), nn.BatchNorm1d(DIM))
        self.drop = nn.Dropout(0.7)
        self.score = nn.Sequential(nn.Linear(DIM, 512), nn.ReLU(), nn.Dropout(0.7), nn.Linear(512, 128), nn.ReLU(),
                                   nn.Dropout(0.7), nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, x):   # x: batch, time, DIM
        h = x.transpose(1, 2)
        z = torch.cat([b(h) for b in self.dil] + [self.non_local(self.reduce(h))], dim=1)
        feat = self.drop((self.fuse(z) + h).transpose(1, 2))
        return self.score(feat).squeeze(-1), feat


def train_mil(p, seed, steps=5000):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    bags = {lab: torch.from_numpy(np.stack([segments(l2(FEAT[p][r["video_id"]])) for r in train_rows if r["video_label"] == lab])).cuda()
            for lab in (0, 1)}
    model = mil_net().cuda().train()
    opt = torch.optim.Adagrad(model.parameters(), lr=1e-3, weight_decay=1e-3)
    for _ in range(steps):
        a, n = (model(bags[lab][rng.integers(0, len(bags[lab]), 30)]).squeeze(-1) for lab in (1, 0))
        loss = (F.relu(1 - a.max(1).values + n.max(1).values) + 8e-5 * ((a[:, 1:] - a[:, :-1]) ** 2).sum(1)
                + 8e-5 * a.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return lambda f: model(torch.from_numpy(l2(f)).cuda()).squeeze(-1).cpu().numpy()


def train_rtfm(p, seed, steps=1000, k=3, margin=100.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    bags = {lab: torch.from_numpy(np.stack([segments(FEAT[p][r["video_id"]]) for r in train_rows if r["video_label"] == lab])).cuda()
            for lab in (0, 1)}
    model = RTFM().cuda().train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    for _ in range(steps):
        x = torch.cat([bags[lab][rng.integers(0, len(bags[lab]), 32)] for lab in (0, 1)])
        scores, feat = model(x)
        mag = feat.norm(dim=2)
        idx = (mag * F.dropout(torch.ones_like(mag), 0.7, True)).topk(k, dim=1).indices
        top_score = scores.gather(1, idx).mean(1)
        top_feat = feat.gather(1, idx[..., None].expand(-1, -1, DIM)).mean(1).norm(dim=1)
        nor, abn = top_feat[:32], top_feat[32:]
        abn_scores = scores[32:].reshape(-1)
        loss = (F.binary_cross_entropy(top_score, torch.cat([torch.zeros(32), torch.ones(32)]).cuda())
                + 1e-4 * (((margin - abn).abs() + nor) ** 2).mean()
                + 8e-4 * ((abn_scores[1:] - abn_scores[:-1]) ** 2).sum() + 8e-3 * abn_scores.norm())
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return lambda f: model(torch.from_numpy(f)[None].cuda())[0][0].cpu().numpy()


def load_ours(p, seed):
    if ENC == "clip":
        path = (R8 if p == "orig" else R9 / p) / f"checkpoints/clip_shonly_seed{seed}_best.pth"
    else:
        env = {**os.environ, "FEATURE_ROOT": DIRS[p]}
        first, path = (ROOT / f"checkpoints/r3d_{p}_{s}_seed{seed}_best.pth" for s in ("shpre", "shonly"))
        for name, stage, out, extra in (("shpre", "sh_pretrain", first, []), ("shonly", "sh", path, ["--init", str(first)])):
            if not out.exists():
                with open(ROOT / f"results/train_r3d_{p}_{name}_{seed}.txt", "w") as log:
                    subprocess.run([sys.executable, "train_features.py", "--stage", stage, "--seed", str(seed),
                                    "--run_name", f"r3d_{p}_{name}_seed{seed}", *extra], env=env, cwd=ROOT, check=True, stdout=log, stderr=log)
    model = FeatureHeteroVAD(in_dim=DIM).cuda()
    model.load_state_dict(torch.load(path, map_location="cuda")["model_state_dict"])
    model.eval()
    return lambda f: snippet_scores(model, f, "cuda")


@torch.no_grad()
def evaluate(score, p):
    frames, videos, within = [], [], []
    for r, y in zip(test_rows, LABELS):
        n = int(r["num_frames"])
        s = score(FEAT[p][r["video_id"]])
        total, count = np.zeros(n), np.zeros(n)
        for start, v in zip(clip_starts(n, 16), s):
            total[start:start + 16] += v
            count[start:start + 16] += 1
        fs = total / count
        frames.append(fs)
        videos.append(float(np.sort(s)[-5:].mean()))
        if 0 < y.sum() < n:
            within.append(roc_auc_score(y, fs))
    labels = [int(r["video_label"]) for r in test_rows]
    abn = [i for i, lab in enumerate(labels) if lab]
    return {"frame_auc": 100 * roc_auc_score(np.concatenate(LABELS), np.concatenate(frames)),
            "video_auc": 100 * roc_auc_score(labels, videos),
            "abnormal_only_auc": 100 * roc_auc_score(np.concatenate([LABELS[i] for i in abn]), np.concatenate([frames[i] for i in abn])),
            "within_auc": 100 * float(np.mean(within))}


out = []
for p in PROT:
    for seed in (42, 43, 44):
        for name, make in (("ours", load_ours), ("mil", train_mil), ("rtfm", train_rtfm)):
            score = make(p, seed)
            for test in PROT:
                out.append({"encoder": ENC, "method": name, "train": p, "test": test, "seed": seed, **evaluate(score, test)})
            pd.DataFrame(out).to_csv(ROOT / f"results/methods_{ENC}_per_seed.csv", index=False)
            print(p, seed, name, "frame AUC on orig/c1/c2:", [round(o["frame_auc"], 1) for o in out[-3:]], flush=True)
print(pd.DataFrame(out).groupby(["method", "train", "test"], sort=False)[["frame_auc", "video_auc", "abnormal_only_auc", "within_auc"]]
      .mean().round(1).to_string())
