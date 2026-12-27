"""Ablation table: HeteroVAD-Net against the same model with one part removed, seeds 42-44.

Needs results/clip_hetero_seed<seed>/ and results/clip_abl_<part>_seed<seed>/ (run run_ablation.sh,
run_ablation_xdframes.sh and, for each part, save_xd_frames_ablation.py <part>).
A difference is marked consistent (*) when the 95% paired bootstrap interval over test videos excludes zero
and all three seeds agree in its direction. Writes results/summary/ablation_*.csv and ablation_table.tex.
"""

import numpy as np
import pandas as pd

from bootstrap import DRAWS, OUT, R, SEEDS, blocks, measure, prepare

PARTS = [("full", "None (full HeteroVAD-Net)"),
         ("no_bigru", "Temporal model (BiGRU)"),
         ("no_normal_only", "Normal-only sequences"),
         ("no_mil", "Multiple-instance ranking loss"),
         ("no_normality", "Normality loss"),
         ("no_temporal_loss", "Temporal consistency loss"),
         ("no_hard_normal", "Hard-normal penalty"),
         ("no_pretrain", "First stage on UCF-Crime")]
VARS = [v for v, _ in PARTS]
TASKS = {"ucf_video": ("ucfcrime", "video", "auc"), "xd_video": ("xdviolence", "video", "auc"),
         "ucf_frame": ("ucfcrime", "frame", "auc"), "xd_ap": ("xdviolence", "frame", "ap")}
COLS = ["ucf_video", "xd_video", "video_mean2", "ucf_frame", "xd_ap"]


def folder(v, s):
    return R / (f"clip_hetero_seed{s}" if v == "full" else f"clip_abl_{v}_seed{s}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {(k, v, s): prepare(blocks(folder(v, s), t[0], t[1])) for k, t in TASKS.items() for v in VARS for s in SEEDS}
    rows = []
    for v in VARS:
        for s in SEEDS:
            row = {"variant": v, "seed": s}
            for k, t in TASKS.items():
                row[k] = measure(data[k, v, s], np.ones(data[k, v, s][-1]), t[2])
            row["video_mean2"] = (row["ucf_video"] + row["xd_video"]) / 2
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "ablation_per_seed.csv", index=False)

    sizes = {name: data[key, "full", 42][-1] for name, key in [("ucfcrime", "ucf_video"), ("xdviolence", "xd_video")]}
    rng = np.random.default_rng(0)
    draws = {(k, v): np.zeros(DRAWS) for k in TASKS for v in VARS}
    for i in range(DRAWS):
        w = {name: np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for name, n in sizes.items()}
        for k, t in TASKS.items():
            for v in VARS:
                draws[k, v][i] = np.mean([measure(data[k, v, s], w[t[0]], t[2]) for s in SEEDS])
    for v in VARS:
        draws["video_mean2", v] = (draws["ucf_video", v] + draws["xd_video", v]) / 2

    seedwise = d.set_index(["variant", "seed"]) * 100
    checks = []
    for v in VARS[1:]:
        for k in COLS:
            x = (seedwise.loc["full", k] - seedwise.loc[v, k]).values
            low, high = np.percentile(draws[k, "full"] - draws[k, v], [2.5, 97.5]) * 100
            same = bool((x > 0).all() or (x < 0).all())
            checks.append(dict(removed=v, measure=k, full_minus_removed=x.mean(), low95=low, high95=high,
                               same_sign_all_seeds=same, solid=bool((low > 0 or high < 0) and same)))
    checks = pd.DataFrame(checks)
    checks.to_csv(OUT / "ablation_differences.csv", index=False)
    print(checks.round(2).to_string(index=False))

    lines = []
    for v, name in PARTS:
        cells = []
        for k in COLS:
            x = d[d.variant == v][k] * 100
            text = f"{x.mean():.1f} $\\pm$ {x.std(ddof=1):.1f}"
            if v != "full" and checks[(checks.removed == v) & (checks.measure == k)].iloc[0].solid:
                text += "$^{\\ast}$"
            cells.append(text)
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines.insert(1, r"\midrule")
    header = (r"\textbf{Removed Part} & \textbf{UCF Video} & \textbf{XD Video} & \textbf{Video Average}"
              r" & \textbf{UCF Frame} & \textbf{XD Frame AP} \\")
    table = "\n".join([r"\begin{tabular}{lccccc}", r"\toprule", header, r"\midrule"] + lines
                      + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    (OUT / "ablation_table.tex").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
