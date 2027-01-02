"""C1: every ShanghaiTech video, both classes, is decoded and encoded again with the same OpenCV MPEG-1 writer."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.datasets.unified_clip_constructor import get_frame_files

R8 = REPO / "runs" / "three"
ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HV_TMP", REPO / "large_files")) / "sh_c1"

def read(r):
    if r["input_type"] == "frame_folder":
        for f in get_frame_files(r["source_path"]):
            im = cv2.imread(str(f)); assert im is not None, f
            yield im
    else:
        c = cv2.VideoCapture(r["source_path"])
        while True:
            ok, im = c.read()
            if not ok: break
            yield im
        c.release()

def one(r):
    cv2.setNumThreads(1)
    target, tmp = OUT / f"{r['video_id']}.avi", OUT / f"{r['video_id']}.part.avi"
    writer, written = None, 0
    for im in read(r):
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mpg1"), 24.0, (im.shape[1], im.shape[0]))
            assert writer.isOpened()
        writer.write(im); written += 1
    writer.release()
    c, back = cv2.VideoCapture(str(tmp)), 0
    while c.grab(): back += 1
    c.release(); tmp.rename(target)
    return {"video_id": r["video_id"], "label": int(r["video_label"]), "split": r["split"], "num_frames": int(r["num_frames"]),
            "read": written, "after": back, "bytes_per_frame": target.stat().st_size / written}

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(R8 / "data/metadata/metadata_all.csv")
    rows = df[df.dataset_name == "shanghaitech"].to_dict("records")
    with Pool(20) as pool:
        t = pd.DataFrame(pool.map(one, rows, chunksize=1))
    t.to_csv(ROOT / "results/convert_c1.csv", index=False)
    bad = t[(t.read - t.after).abs() > 1]
    print("videos", len(t), "| frame count differs from source read by more than 1:", len(bad), "| exact:", int((t.read == t.after).sum()))
    assert len(bad) == 0, bad.head()
    from sklearn.metrics import roc_auc_score
    for split, g in t.groupby("split"):
        print(split, "after conversion: bytes-per-frame video AUC", round(100 * roc_auc_score(g.label, g.bytes_per_frame), 1),
              "| median kB normal", round(g[g.label == 0].bytes_per_frame.median() / 1000, 1),
              "abnormal", round(g[g.label == 1].bytes_per_frame.median() / 1000, 1))
    m = df.copy(); sh = m.dataset_name == "shanghaitech"
    m.loc[sh, "source_path"] = m[sh].video_id.map(lambda v: str(OUT / f"{v}.avi"))
    m.loc[sh, "input_type"] = "video"
    (ROOT / "c1/data/metadata").mkdir(parents=True, exist_ok=True)
    m.to_csv(ROOT / "c1/data/metadata/metadata_all.csv", index=False)
