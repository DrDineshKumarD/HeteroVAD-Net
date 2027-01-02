"""Training on CLIP features. All three models start the same way and get the same number of steps.

Stages
  pretrain    : UCF-Crime only. The shared starting point of UCF-only and the joint models.
  ucf         : UCF-only model. Continues on UCF-Crime only.
  xd_pretrain : XD-Violence only.
  xd          : XD-only model. Continues on XD-Violence only.
  sh_pretrain : ShanghaiTech only (weakly supervised split).
  sh          : SHT-only model. Continues on ShanghaiTech only.
  multi       : joint model. Continues on the --datasets (ucf, xd, sh) and normal-only videos together.
                HeteroVAD-Net of the paper: --datasets ucf,xd,sh

The model is a small temporal head (BiGRU and classifier) on frozen CLIP features.
"""
import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from extract_features import feature_path
from src.models.heterovad_net import TemporalEncoder
from training_plan import (HETERO_PATTERN, PRETRAIN_WEIGHTS, STAGE2_WEIGHTS, UCF_PATTERN, key, plan,
                        validation_keys)

ROOT = Path(__file__).resolve().parent
XD_PATTERN = ["xd_abnormal", "xd_normal"] * 4
SH_PATTERN = ["sh_abnormal", "sh_normal"] * 4
NAMES = {"ucf": "ucfcrime", "xd": "xdviolence", "sh": "shanghaitech"}


def multi_pattern(sets):
    """Same rule as the two-dataset model: per dataset 2 abnormal and 1 normal place, plus 1 normal-only place."""
    return ([f"{d}_{k}" for d in sets for k in ("abnormal", "normal")] + ["normal_only"] * len(sets)
            + [f"{d}_abnormal" for d in sets])
LENGTH = 256   # snippets per video in one training or testing window
DIM = int(os.environ.get("FEATURE_DIM", "512"))   # size of one feature vector (768 for ViT-L/14)


class FeatureHeteroVAD(nn.Module):
    def __init__(self, in_dim=DIM, dim=256):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Dropout(0.3))
        self.temporal = TemporalEncoder(feature_dim=dim, hidden_dim=dim)
        self.norm = nn.LayerNorm(dim)
        self.video_proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.LayerNorm(dim))
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(dim, 1))

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.input(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.temporal.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        features = self.norm(self.temporal.proj(out))
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        pooled = (features * mask[..., None]).sum(dim=1) / lengths[:, None]
        return self.head(features).squeeze(-1), mask, self.video_proj(pooled)


@torch.no_grad()
def snippet_scores(model, features, device):
    """Anomaly score of every snippet of one video, in windows of LENGTH."""
    out = []
    for start in range(0, len(features), LENGTH):
        x = torch.from_numpy(features[start:start + LENGTH].astype(np.float32))[None].to(device)
        logits, _, _ = model(x, torch.tensor([x.shape[1]], device=device))
        out.append(logits[0].sigmoid().cpu().numpy())
    return np.concatenate(out)


def video_score(scores):
    return float(np.sort(scores)[-5:].mean())


def losses(logits, mask, video_features, lengths, labels, weak, normal_only, w):
    zero = logits.sum() * 0.0
    top = torch.stack([logits[i, :n].topk(n // 16 + 1).values.mean() for i, n in enumerate(lengths.tolist())])
    video = F.binary_cross_entropy_with_logits(top[weak], labels[weak]) if weak.any() else zero
    peak = logits.masked_fill(~mask, -1e4).max(dim=1).values
    abnormal, normal = peak[weak & (labels == 1)], peak[weak & (labels == 0)]
    mil = F.relu(1.0 - abnormal.mean() + normal.mean()) if len(abnormal) and len(normal) else zero
    own = video_features[normal_only]
    norm = ((own - own.mean(dim=0, keepdim=True).detach()) ** 2).mean() if len(own) > 1 else zero
    scores = logits.sigmoid()
    pairs = mask[:, 1:]
    temp = (((scores[:, 1:] - scores[:, :-1]) ** 2) * pairs).sum() / pairs.sum().clamp(min=1)
    high = scores[mask & (labels == 0)[:, None] & (scores > 0.5)]
    hard = high.mean() if high.numel() else zero
    return (w["lambda_video"] * video + w["lambda_mil"] * mil + w["lambda_normality"] * norm
            + w["lambda_temporal"] * temp + w["lambda_hard"] * hard)


def batch_of(rows, cache, rng, device):
    x = np.zeros((len(rows), LENGTH, DIM), np.float32)
    lengths = []
    for i, row in enumerate(rows):
        f = cache[str(feature_path(row))]
        if len(f) > LENGTH:   # one random snippet from each of LENGTH equal parts
            edges = np.linspace(0, len(f), LENGTH + 1)
            f = f[[min(len(f) - 1, int(a + rng.random() * (b - a))) for a, b in zip(edges[:-1], edges[1:])]]
        x[i, :len(f)] = f
        lengths.append(len(f))
    t = lambda values, kind: torch.tensor(values, dtype=kind, device=device)
    return (torch.from_numpy(x).to(device), t(lengths, torch.long),
            t([r["video_label"] for r in rows], torch.float32),
            t([r["supervision_type"] == "weak_video" for r in rows], torch.bool),
            t([r["supervision_type"] == "normal_only" for r in rows], torch.bool))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pretrain", "ucf", "xd_pretrain", "xd", "sh_pretrain", "sh", "multi"])
    ap.add_argument("--datasets", default=None, help="for stage multi: comma list of ucf, xd, sh")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--val_every", type=int, default=50)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow_missing", action="store_true", help="trial only")
    args = ap.parse_args()
    first_stage = args.stage in ("pretrain", "xd_pretrain", "sh_pretrain")
    if (args.stage == "multi") != bool(args.datasets):
        ap.error("--datasets goes with stage multi")
    if first_stage == bool(args.init):
        ap.error("--init is required for stage ucf, xd, sh or multi, and not used for a pretraining stage")

    checkpoints, logs = ROOT / "checkpoints", ROOT / "results" / "logs"
    checkpoints.mkdir(exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    best_path = checkpoints / f"{args.run_name}_best.pth"
    if best_path.exists():
        raise FileExistsError(f"Run '{args.run_name}' already exists. Choose another --run_name.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"

    df = pd.read_csv(ROOT / "data" / "metadata" / "metadata_all.csv")
    held = validation_keys(df, ROOT / "data" / "metadata" / "val_split.csv")
    rows = df.to_dict("records")
    if args.allow_missing:
        rows = [r for r in rows if feature_path(r).exists()]
    train = [r for r in rows if r["split"] == "train" and key(r) not in held]

    def pool(dataset, label):
        return [r for r in train if r["dataset_name"] == dataset and r["video_label"] == label
                and r["supervision_type"] == "weak_video"]

    pools = {"ucf_abnormal": pool("ucfcrime", 1), "ucf_normal": pool("ucfcrime", 0),
             "xd_abnormal": pool("xdviolence", 1), "xd_normal": pool("xdviolence", 0),
             "sh_abnormal": pool("shanghaitech", 1), "sh_normal": pool("shanghaitech", 0),
             "normal_only": [r for r in train if r["supervision_type"] == "normal_only"]}
    if args.stage == "multi":
        sets = args.datasets.split(",")
        pattern, names = multi_pattern(sets), [NAMES[d] for d in sets]
    else:
        pattern, names = {"xd_pretrain": (XD_PATTERN, ["xdviolence"]), "xd": (XD_PATTERN, ["xdviolence"]),
                          "sh_pretrain": (SH_PATTERN, ["shanghaitech"]),
                          "sh": (SH_PATTERN, ["shanghaitech"])}.get(args.stage, (UCF_PATTERN, ["ucfcrime"]))
    print("batch pattern:", pattern, flush=True)
    val = {n: [r for r in rows if r["dataset_name"] == n and key(r) in held] for n in names}
    print("training videos:", {n: len(p) for n, p in pools.items() if n in pattern},
          "| held-back:", {n: len(p) for n, p in val.items()}, flush=True)

    used = [r for n in set(pattern) for r in pools[n]] + [r for p in val.values() for r in p]
    cache = {str(feature_path(r)): np.load(feature_path(r)) for r in used}
    plan_rows = plan(pools, pattern, args.steps * args.batch, args.seed)

    model = FeatureHeteroVAD().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model_state_dict"])
    weights = PRETRAIN_WEIGHTS if first_stage else STAGE2_WEIGHTS
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    rng = random.Random(args.seed)
    log_path = logs / f"{args.run_name}_validation.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "train_loss", "val_ucf_auc", "val_xd_auc", "val_sh_auc", "saved"])

    best, running = -1.0, []
    model.train()
    for step in range(1, args.steps + 1):
        chunk = plan_rows[(step - 1) * args.batch:step * args.batch]
        x, lengths, labels, weak, normal_only = batch_of(chunk, cache, rng, device)
        logits, mask, video_features = model(x, lengths)
        loss = losses(logits, mask, video_features, lengths, labels, weak, normal_only, weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        running.append(loss.item())

        if step % args.val_every == 0 or step == args.steps:
            model.eval()
            auc = {}
            for name, part in val.items():
                scores = [video_score(snippet_scores(model, cache[str(feature_path(r))], device)) for r in part]
                labels_v = [r["video_label"] for r in part]
                auc[name] = float(roc_auc_score(labels_v, scores))
            model.train()
            ucf, xd = auc.get("ucfcrime", float("nan")), auc.get("xdviolence", float("nan"))
            sh = auc.get("shanghaitech", float("nan"))
            score = sum(auc.values()) / len(auc)
            saved = score > best
            if saved:
                best = score
                torch.save({"model_state_dict": model.state_dict(), "step": step, "val_ucf": ucf,
                            "val_xd": xd, "val_sh": sh, "stage": args.stage, "seed": args.seed}, best_path)
            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([step, float(np.mean(running)), ucf, xd, sh, int(saved)])
            print(f"step {step}/{args.steps} loss {np.mean(running):.4f} val ucf {ucf:.4f} xd {xd:.4f} sh {sh:.4f} "
                  f"saved_as_best={saved}", flush=True)
            running = []
    print("done", flush=True)


if __name__ == "__main__":
    main()
