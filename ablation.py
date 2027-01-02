"""Ablation study: the same code as the full HeteroVAD-Net, with exactly one part removed.

The original scripts are imported and not changed.
    python3 ablation.py VARIANT train    (then the options of train_features.py)
    python3 ablation.py VARIANT test     (then the options of evaluate_features.py)
    python3 ablation.py VARIANT xdframes (XD-Violence frame level, seeds 42-44)
    python3 ablation.py no_pretrain init --seed S   (random start weights)
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

import train_features as tf

ROOT = Path(__file__).resolve().parent
LOSS_KEY = {"no_mil": "lambda_mil", "no_normality": "lambda_normality",
            "no_temporal_loss": "lambda_temporal", "no_hard_normal": "lambda_hard"}
VARIANTS = list(LOSS_KEY) + ["no_normal_only", "no_bigru", "no_pretrain", "no_balance"]


class NoBiGRU(tf.FeatureHeteroVAD):
    """Each snippet is scored alone: the BiGRU and its projection become one layer per snippet."""

    def __init__(self, in_dim=tf.DIM, dim=256):
        super().__init__(in_dim, dim)
        del self.temporal
        self.alone = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())

    def forward(self, x, lengths):
        features = self.norm(self.alone(self.input(x)))
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        pooled = (features * mask[..., None]).sum(dim=1) / lengths[:, None]
        return self.head(features).squeeze(-1), mask, self.video_proj(pooled)


def remove_part(variant):
    if variant in LOSS_KEY:   # the loss is off in both training stages
        tf.PRETRAIN_WEIGHTS = {**tf.PRETRAIN_WEIGHTS, LOSS_KEY[variant]: 0.0}
        tf.STAGE2_WEIGHTS = {**tf.STAGE2_WEIGHTS, LOSS_KEY[variant]: 0.0}
    elif variant == "no_normal_only":   # same batch size; the two normal-only places get weakly labelled normals
        base = tf.multi_pattern
        def without(sets):
            swap = iter([f"{d}_normal" for d in sets])
            return [next(swap) if name == "normal_only" else name for name in base(sets)]
        tf.multi_pattern = without
    elif variant == "no_bigru":
        tf.FeatureHeteroVAD = NoBiGRU
    elif variant == "no_balance":   # no fixed batch mix: batches are drawn from all training sequences together
        balanced = tf.plan
        tf.plan = lambda pools, pattern, samples, seed: balanced(
            {"all": [r for name in sorted(set(pattern)) for r in pools[name]]}, ["all"], samples, seed)
    print("removed part:", variant, "| stage-2 weights:", tf.STAGE2_WEIGHTS, "| three-dataset pattern:", tf.multi_pattern(["ucf", "xd", "sh"]),
          "| model:", tf.FeatureHeteroVAD.__name__, flush=True)


def main():
    variant, mode, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    assert variant in VARIANTS, variant
    remove_part(variant)
    if mode == "init":   # no UCF first stage: start from random weights
        ap = argparse.ArgumentParser()
        ap.add_argument("--seed", type=int, required=True)
        seed = ap.parse_args(rest).seed
        path = ROOT / "checkpoints" / f"clip_abl_random_seed{seed}.pth"
        if path.exists():
            raise FileExistsError(path)
        torch.manual_seed(seed)
        torch.save({"model_state_dict": tf.FeatureHeteroVAD().state_dict()}, path)
        print("saved", path)
    elif mode == "train":
        sys.argv = ["train_features.py"] + rest
        tf.main()
    elif mode == "test":
        import evaluate_features
        sys.argv = ["evaluate_features.py"] + rest
        evaluate_features.main()
    elif mode == "xdframes":
        import evaluate_xd_frames
        sys.argv = ["evaluate_xd_frames.py", f"abl_{variant}"]
        evaluate_xd_frames.main()
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
