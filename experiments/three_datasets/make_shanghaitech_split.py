"""Metadata for the standard weakly supervised ShanghaiTech split (Zhong et al.), from the public list files."""
import random
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
R7 = REPO / "runs" / "features"               # video list and held-back list of the original split
LISTS = REPO / "data" / "external_splits"     # the two public list files
OUT = Path(__file__).resolve().parent / "data" / "metadata"


def read(name):
    out = []
    for line in (LISTS / name).read_text().split("\n"):
        if line.strip():
            m = re.fullmatch(r".*/(\d{2}_\d{3,4})_i3d\.npy\s*", line)
            assert m, line
            out.append(m.group(1))
    assert len(out) == len(set(out))
    return set(out)


train, test = read("shanghai-i3d-train-10crop.list"), read("shanghai-i3d-test-10crop.list")
assert (len(train), len(test), len(train & test)) == (238, 199, 0)
df = pd.read_csv(R7 / "data" / "metadata" / "metadata_all.csv", dtype={"video_id": str})
df["file_split"] = df["split"]          # feature files keep their old names
sh = df.dataset_name == "shanghaitech"
assert sh.sum() == 437 and set(df[sh].video_id) == train | test and df[sh].video_label.sum() == 107
df.loc[sh, "split"] = df[sh].video_id.map(lambda v: "train" if v in train else "test")
df.loc[sh & (df.split == "train"), "supervision_type"] = "weak_video"
df.loc[sh & (df.split == "test"), "supervision_type"] = "frame_eval"
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "metadata_all.csv", index=False)

# held-back videos: the old list plus 10% of the new ShanghaiTech training videos, per label (same rule as UCF)
held = list(pd.read_csv(R7 / "data" / "metadata" / "val_split.csv")["key"])
rng = random.Random(0)
for _, part in df[sh & (df.split == "train")].groupby("video_label"):
    ids = sorted(part.video_id)
    rng.shuffle(ids)
    held += [f"shanghaitech/{v}" for v in ids[:round(0.1 * len(ids))]]
pd.DataFrame({"key": held}).to_csv(OUT / "val_split.csv", index=False)
print(df[sh].groupby(["split", "video_label", "supervision_type"]).size())
print("held-back keys:", len(held), "| ShanghaiTech:", sum(k.startswith("shanghaitech/") for k in held))
