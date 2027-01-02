"""Choose the feature setting with held-back videos only, and write choice.env.
Rule (fixed before the runs): highest mean held-back video ROC-AUC (UCF-Crime and XD-Violence) of the two-dataset
model over seeds 42-44; another setting replaces ViT-B/16, middle frame, only if higher by more than 0.2 points."""
import csv
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R6, R7 = REPO, REPO / "runs" / "features"
TMP = Path(os.environ.get("HV_TMP", REPO / "large_files"))
SEEDS = (42, 43, 44)


def held_back(path):
    rows = list(csv.DictReader(open(path)))
    assert int(rows[-1]["step"]) == 1000, f"run not complete: {path}"
    saved = [r for r in rows if r["saved"].strip() == "1"][-1]
    return (float(saved["val_ucf_auc"]) + float(saved["val_xd_auc"])) / 2


logs = {"b16": (R6, "clip_hetero_seed{}"), "b16x4": (R7, "clip_b16x4_hetero_seed{}"), "l14": (R7, "clip_l14_hetero_seed{}")}
score = {}
for name, (root, run) in logs.items():
    try:
        score[name] = sum(held_back(root / "results" / "logs" / f"{run.format(s)}_validation.csv") for s in SEEDS) / 3
        print(f"{name}: held-back video ROC-AUC {100 * score[name]:.3f}")
    except (OSError, AssertionError, IndexError) as e:
        print(f"{name}: not complete ({e})")
best = max(score, key=score.get)
if score[best] - score["b16"] <= 0.002:
    best = "b16"
print("chosen:", best)

c6, c7 = R6 / "checkpoints", R7 / "checkpoints"
env = {"SETTING": best}
if best == "b16":
    env.update(FEATURE_ROOT=R6 / "features", FEATURE_DIM=512, FRAMES_PER_SNIPPET=1,
               PRE=c6 / "clip_pretrain_seed", XDPRE=c6 / "clip_xdpretrain_seed",
               UCFONLY=c6 / "clip_baseline_seed", XDONLY=c6 / "clip_xdonly_seed")
else:
    env.update(FEATURE_ROOT=TMP / f"feat_{best}", FEATURE_DIM=768 if best == "l14" else 512,
               FRAMES_PER_SNIPPET=4 if best == "b16x4" else 1,
               PRE=c7 / f"clip_{best}_pretrain_seed", XDPRE=c7 / f"clip_{best}_xdpretrain_seed",
               UCFONLY=c7 / f"clip_{best}_ucfonly_seed", XDONLY=c7 / f"clip_{best}_xdonly_seed")
    if best == "l14":
        env["CLIP_DIR"] = TMP / "clip-vit-large-patch14"
Path(__file__).with_name("choice.env").write_text("".join(f"export {k}='{v}'\n" for k, v in env.items()))
