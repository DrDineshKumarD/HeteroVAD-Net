"""Clip positions, frame labels and metrics. All models are tested with these, so the protocol is the same."""
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


CLIP_LEN, FRAME_SIZE = 16, 224


def clip_starts(n, stride):
    if n <= CLIP_LEN:
        return [0]
    starts = list(range(0, n - CLIP_LEN + 1, stride))
    if starts[-1] != n - CLIP_LEN:
        starts.append(n - CLIP_LEN)
    return starts


def ucf_intervals(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        numbers = []
        for item in parts[1:]:
            try:
                numbers.append(int(float(item)))
            except ValueError:
                pass
        result[Path(parts[0]).stem] = [
            (a, b) for a, b in zip(numbers[::2], numbers[1::2]) if a >= 0 and b > a
        ]
    return result


def frame_labels(dataset, row, n, ucf):
    if dataset == "ucfcrime":
        labels = np.zeros(n, dtype=np.int8)
        if int(row["video_label"]) == 1:
            if not ucf.get(row["video_id"]):
                raise ValueError(f"No temporal annotation for {row['video_id']}")
            for a, b in ucf[row["video_id"]]:
                labels[a:min(n - 1, b) + 1] = 1
        return labels
    if int(row["video_label"]) == 0:   # normal video: no anomalous frame, no mask file needed
        return np.zeros(n, dtype=np.int8)
    raw = (np.asarray(np.load(row["annotation_path"])).reshape(-1) > 0).astype(np.int8)
    if len(raw) != n:
        print(f"  note: {row['video_id']} has {len(raw)} labels for {n} frames")
    labels = np.zeros(n, dtype=np.int8)
    labels[:min(n, len(raw))] = raw[:n]
    return labels


def metrics(y, s):
    share = float(np.mean(y))
    out = {"count": int(len(y)), "positives": int(np.sum(y)), "positive_share": share,
           "f1_if_everything_flagged": 2 * share / (1 + share)}
    if 0 < share < 1:
        out.update(roc_auc=float(roc_auc_score(y, s)), pr_auc=float(average_precision_score(y, s)),
                   f1_at_0_5=float(f1_score(y, s >= 0.5, zero_division=0)))
    return out
