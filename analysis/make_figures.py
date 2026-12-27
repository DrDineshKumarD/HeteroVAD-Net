"""The three result figures: comparison of the models, threshold sensitivity, and score curves of five test videos.

Run analysis/compute_numbers.py first. Figures go to results/summary/figures/. The video frames beside the curves
are read from your own copy of the datasets (paths in data/metadata/metadata_all.csv); they are not in this repository.
"""
import json
import pathlib
import sys

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.unified_clip_constructor import get_frame_files

R, SUMMARY = ROOT / "results", ROOT / "results" / "summary"
OUT = SUMMARY / "figures"
OUT.mkdir(parents=True, exist_ok=True)
META = pd.read_csv(ROOT / "data" / "metadata" / "metadata_all.csv")


def apply_figure_style():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                         "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42,
                         "savefig.bbox": "tight", "savefig.dpi": 400})


def panel_letter(ax, letter, dx=-0.18):
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def frame_image(dataset, video_id, number):
    """One test frame as RGB, or None when the dataset is not on this computer."""
    row = META[(META.dataset_name == dataset) & (META.video_id.astype(str) == video_id) & (META.split == "test")]
    if row.empty:
        return None
    row = row.iloc[0]
    try:
        if row.input_type == "frame_folder":
            image = cv2.imread(str(get_frame_files(row.source_path)[number]))
        else:
            cap = cv2.VideoCapture(row.source_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, number)
            image = cap.read()[1]
            cap.release()
    except (OSError, IndexError):
        return None
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def done(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    print("saved", OUT / f"{name}.pdf")
    plt.close(fig)

N = json.loads((SUMMARY / "numbers.json").read_text())["results"]
C = np.load(SUMMARY / "curves.npz")
MODELS = ["baseline", "xdonly", "hetero"]
NAME = {"baseline": "UCF-only", "xdonly": "XD-only", "hetero": "HeteroVAD-Net"}
COL = {"baseline": "#2F78B7", "xdonly": "#D2720C", "hetero": "#111111"}
MARK = {"baseline": "o", "xdonly": "s", "hetero": "D"}
LS = {"baseline": (0, (4, 2)), "xdonly": (0, (1, 1.2)), "hetero": "-"}

# ---------- 1. comparison of the three models (supplement)
apply_figure_style()
fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.45), layout="constrained")
panels = [("video.auc", "Video ROC-AUC (%)"), ("video.ap", "Video PR-AUC (%)"),
          ("frame.auc", "Frame ROC-AUC (%)"), ("frame.ap", "Frame PR-AUC (%)")]
for ax, (key, title), letter in zip(axes, panels, "abcd"):
    for i, d in enumerate(["ucfcrime", "xdviolence"]):
        for j, m in enumerate(MODELS):
            v = N[m][f"{d}.{key}"]; x = i + (j - 1) * 0.24
            ax.scatter([x] * 3, np.array(v["seeds"]) * 100, s=9, color=COL[m], alpha=0.35, linewidths=0, marker=MARK[m])
            ax.errorbar(x, v["mean"] * 100, yerr=v["sd"] * 100, fmt=MARK[m], ms=4.6, color=COL[m], elinewidth=1, capsize=2.2)
    ax.set_xticks([0, 1], ["UCF", "XD"]); ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel(title); ax.margins(y=0.08)
    ax.yaxis.grid(True, lw=0.4, color="#DDDDDD"); ax.set_axisbelow(True)
    panel_letter(ax, letter, dx=-0.30)
handles = [Line2D([], [], marker=MARK[m], color=COL[m], lw=0, ms=5, label=NAME[m]) for m in MODELS]
fig.legend(handles=handles, loc="outside lower center", ncols=3, title=None)
done(fig, "video_level_comparison")

# ---------- 2. threshold sensitivity (main paper, one column)
apply_figure_style()
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.7), layout="constrained", sharex=True)
grid = np.linspace(0, 1, 101)
for ax, (d, title), letter in zip(axes, [("ucfcrime", "UCF-Crime"), ("xdviolence", "XD-Violence")], "ab"):
    for m in MODELS:
        c = C[f"{m}__{d}"] * 100
        ax.plot(grid, c, color=COL[m], ls=LS[m], lw=1.4, label=NAME[m])
        b = int(np.argmax(c))
        ax.scatter([grid[b]], [c[b]], marker=MARK[m], s=22, color=COL[m], zorder=4)
    ax.axvline(0.5, color="#999999", lw=0.8, ls="-", zorder=0)
    ax.set_title(title); ax.set_ylabel("Frame F1-score (%)")
    ax.set_ylim(0, None); ax.set_xlim(-0.02, 1.02)
    panel_letter(ax, letter, dx=-0.17)
axes[1].set_xlabel("Decision threshold")
handles = [Line2D([], [], color=COL[m], ls=LS[m], marker=MARK[m], ms=4, label=NAME[m]) for m in MODELS]
fig.legend(handles=handles, loc="outside lower center", ncols=3, handlelength=2.6, columnspacing=1.2)
done(fig, "threshold_sensitivity")

# ---------- 3. score curves of five test videos
def load(m, d):
    runs = []
    for s in (42, 43, 44):
        z = np.load(R / f"clip_{m}_seed{s}" / f"{d}_frame_scores.npz")
        L = z["lengths"]; e = np.cumsum(L); Y = z["labels"]; P = z["scores"]
        runs.append({str(i): (Y[a:b], P[a:b]) for i, a, b in zip(z["video_ids"], e - L, e)})
    return runs

VIDEOS = [("ucfcrime", "RoadAccidents001_x264", "UCF-Crime: RoadAccidents001 (typical)", None),
          ("xdviolence", "v=lpkL0Y1MhA8__#1_label_B4-0-0", "XD-Violence: v=lpkL0Y1MhA8 (typical)", None),
          ("ucfcrime", "Arson009_x264", "UCF-Crime: Arson009", (464, 314)),
          ("ucsd", "UCSDped2_Test006", "UCSD Ped2: Test006", (178, 1)),
          ("shanghaitech", "03_0032", "ShanghaiTech: 03_0032", (407, 248))]
apply_figure_style()
fig = plt.figure(figsize=(7.1, 6.0), layout="constrained")
outer = fig.add_gridspec(4, 1, height_ratios=[1.35, 1, 1, 1])
top = outer[0].subgridspec(1, 2)
rows = [outer[i].subgridspec(1, 3, width_ratios=[1.15, 1.15, 4.6]) for i in (1, 2, 3)]
cache = {}
for k, (d, vid, title, frames) in enumerate(VIDEOS):
    for m in MODELS:
        if (m, d) not in cache:
            cache[m, d] = load(m, d)
    ax = fig.add_subplot(top[k]) if frames is None else fig.add_subplot(rows[k - 2][2])
    y = cache["hetero", d][0][vid][0]
    x = np.arange(len(y))
    idx = np.flatnonzero(y)
    cut = np.flatnonzero(np.diff(idx) > 1)
    for a, b in zip(np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]]):
        ax.axvspan(a, b + 1, color="#F5C9C3", lw=0, zorder=0)
    for m in MODELS:
        p = np.mean([r[vid][1] for r in cache[m, d]], axis=0)
        ax.plot(x, p, color=COL[m], ls=LS[m], lw=1.3 if m == "hetero" else 1.2)
    ax.set_xlim(0, len(y)); ax.set_ylim(-0.04, 1.08); ax.set_yticks([0, 0.5, 1])
    ax.set_title(f"({'abcde'[k]}) {title}")
    ax.set_ylabel("Score")
    if k in (0, 1, 4):
        ax.set_xlabel("Frame number")
    peak = max(np.mean([r[vid][1] for r in cache[m, d]], axis=0).max() for m in MODELS)
    if peak < 0.1:
        ax.text(0.5, 0.55, f"all three models stay below {np.ceil(peak * 100) / 100:.2f}", transform=ax.transAxes,
                ha="center", va="center", fontsize=7)
    low = min(np.mean([r[vid][1] for r in cache[m, d]], axis=0).min() for m in ("baseline", "hetero"))
    if low > 0.95:
        ax.text(0.5, 0.86 if k == 0 else 0.55, "UCF-only and HeteroVAD-Net overlap near 1.0", transform=ax.transAxes,
                ha="center", va="center", fontsize=7)
    if frames:
        for col, (number, word) in enumerate(zip(frames, ["normal", "abnormal"])):
            fax = fig.add_subplot(rows[k - 2][col])
            image = frame_image(d, vid, number)
            if image is None:
                fax.text(0.5, 0.5, "frame not available", ha="center", va="center", fontsize=7)
            else:
                fax.imshow(image)
            fax.set_xticks([]); fax.set_yticks([])
            for s in fax.spines.values():
                s.set_visible(False)
            fax.set_title(f"{word}, frame {number}", fontsize=7)
            ax.plot([number], [1.02], marker="v", ms=4, color="#555555", clip_on=False, zorder=5)
handles = [Line2D([], [], color=COL[m], ls=LS[m], lw=1.4, label=NAME[m]) for m in MODELS]
handles.append(Patch(color="#F5C9C3", label="annotated abnormal frames"))
fig.legend(handles=handles, loc="outside lower center", ncols=4, handlelength=2.6)
done(fig, "qualitative_examples_clean")
