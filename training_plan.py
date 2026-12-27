"""Settings and video selection shared by all models.

A video label supervises the highest-scoring snippets of a video. About 10% of the labelled training
videos are held back and used only to choose the checkpoint.
"""
import random

import pandas as pd


PRETRAIN_WEIGHTS = dict(lambda_video=1.0, lambda_mil=1.0, lambda_normality=0.1,
                        lambda_temporal=0.1, lambda_hard=0.5)
# the same loss weights for both models in the second stage, so only the data differs
STAGE2_WEIGHTS = dict(lambda_video=1.0, lambda_mil=1.0, lambda_normality=0.2,
                      lambda_temporal=0.1, lambda_hard=0.3)
UCF_PATTERN = ["ucf_abnormal", "ucf_normal"] * 4
HETERO_PATTERN = ["ucf_abnormal", "ucf_normal", "xd_abnormal", "xd_normal",
                  "normal_only", "normal_only", "ucf_abnormal", "xd_abnormal"]


def key(row):
    return f"{row['dataset_name']}/{row['video_id']}"


def validation_keys(df, path, fraction=0.1, seed=0):
    """Hold back about 10% of labelled training videos. XD-Violence clips of one film stay together."""
    if path.exists():
        return set(pd.read_csv(path)["key"])
    rng = random.Random(seed)
    train = df[(df["split"] == "train") & (df["supervision_type"] == "weak_video")]
    held = []
    ucf = train[train["dataset_name"] == "ucfcrime"]
    for _, part in ucf.groupby("video_label"):
        ids = sorted(set(part["video_id"]))
        rng.shuffle(ids)
        held += [f"ucfcrime/{v}" for v in ids[:round(fraction * len(ids))]]
    xd = train[train["dataset_name"] == "xdviolence"]
    films = {}
    for v in xd["video_id"]:
        films.setdefault(str(v).split("__#")[0], []).append(v)
    names = sorted(films)
    rng.shuffle(names)
    count = 0
    for name in names:
        if count >= fraction * len(xd):
            break
        held += [f"xdviolence/{v}" for v in films[name]]
        count += len(films[name])
    pd.DataFrame({"key": held}).to_csv(path, index=False)
    return set(held)


def plan(pools, pattern, samples, seed):
    """Fixed list of videos for all steps; each pool is used completely before it repeats."""
    rng = random.Random(seed)
    queues = {name: [] for name in pools}
    rows = []
    for i in range(samples):
        name = pattern[i % len(pattern)]
        if not queues[name]:
            queues[name] = list(pools[name])
            rng.shuffle(queues[name])
        rows.append(queues[name].pop())
    return rows
