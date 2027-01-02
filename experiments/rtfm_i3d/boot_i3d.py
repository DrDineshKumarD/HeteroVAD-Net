"""Paired bootstrap over the 199 test videos for the official RTFM runs on I3D features (2,000 draws, as in the paper):
frame-level and video-level ROC-AUC, averaged over the three seeds, difference between two train/test settings."""
import json, multiprocessing, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SHM = Path(os.environ.get("HV_TMP", REPO / "large_files")) / "rtfm"
sys.path.insert(0, str(SHM / "src/RTFM"))
from eval_common import clip_starts, frame_labels
import model as rtfm_model

df = pd.read_csv(REPO / "runs/three/data/metadata/metadata_all.csv")
rows = [r for r in df[df.dataset_name == "shanghaitech"].to_dict("records") if r["split"] == "test"]
Y = [frame_labels("shanghaitech", r, int(r["num_frames"]), None) for r in rows]
VY = np.array([int(r["video_label"]) for r in rows])
SEEDS, SETTINGS = [42, 43, 44], [("orig", "orig"), ("orig", "c1"), ("c1", "c1"), ("c1", "orig")]

def scores():
    feat = {p: {r["video_id"]: np.load(SHM / "feat" / p / f"{r['video_id']}.npy") for r in rows} for p in ("orig", "c1")}
    out = {}
    for seed in SEEDS:
        for train in ("orig", "c1"):
            net = rtfm_model.Model(2048, 32).cuda().eval()
            net.load_state_dict(torch.load(SHM / "ckpt" / f"{train}_s{seed}_last.pt", weights_only=True))
            for test in ("orig", "c1"):
                frames, videos = [], []
                for r in rows:
                    n = int(r["num_frames"])
                    with torch.no_grad():
                        x = torch.from_numpy(feat[test][r["video_id"]]).float().cuda().permute(1, 0, 2).unsqueeze(0)
                        s = net(x)[6][0, :, 0].cpu().numpy()
                    total, count = np.zeros(n), np.zeros(n)
                    for start, v in zip(clip_starts(n, 16), s):
                        total[start:start + 16] += v; count[start:start + 16] += 1
                    frames.append(total / count); videos.append(float(np.sort(s)[-5:].mean()))
                out[train, test, seed] = (np.concatenate(frames), np.array(videos))
    return out

def measure(w):
    """[frame AUC, video AUC] per setting, seed average, for video weights w"""
    fw = np.repeat(w, LENGTHS); keep = fw > 0
    res = []
    for tr, te in SETTINGS:
        res.append([np.mean([roc_auc_score(YF[keep], S[tr, te, s][0][keep], sample_weight=fw[keep]) for s in SEEDS]),
                    np.mean([roc_auc_score(VY[w > 0], S[tr, te, s][1][w > 0], sample_weight=w[w > 0]) for s in SEEDS])])
    return np.array(res)

if __name__ == "__main__":
    S = scores(); YF = np.concatenate(Y); LENGTHS = np.array([len(y) for y in Y]); n = len(rows)
    point = measure(np.ones(n))
    saved = [json.loads(l) for l in open(HERE / "results/rtfm_runs.jsonl")]
    for i, (tr, te) in enumerate(SETTINGS):  # the saved run results must come out again
        got = np.mean([r["frame_auc"] for r in saved if r["train"] == tr and r["test"] == te])
        assert abs(100 * point[i, 0] - got) < 0.05, (tr, te, 100 * point[i, 0], got)
    rng = np.random.default_rng(0)
    draws_w = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(2000)]
    with multiprocessing.get_context("fork").Pool(12) as pool:
        draws = np.array(pool.map(measure, draws_w, chunksize=10))
    out = {}
    for name, a, b in [("orig>orig minus orig>c1", 0, 1), ("orig>orig minus c1>c1", 0, 2), ("c1>c1 minus c1>orig", 2, 3)]:
        for j, level in enumerate(["frame", "video"]):
            lo, hi = np.percentile(100 * (draws[:, a, j] - draws[:, b, j]), [2.5, 97.5])
            out[f"{name} {level}"] = {"diff": round(float(100 * (point[a, j] - point[b, j])), 2), "ci": [round(float(lo), 2), round(float(hi), 2)]}
    (HERE / "results/rtfm_bootstrap.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items(): print(k, v)
