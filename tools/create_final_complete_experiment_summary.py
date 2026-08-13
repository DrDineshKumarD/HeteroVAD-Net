from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

VIDEO_SUMMARY_PATH = PROJECT_ROOT / "results" / "master_results_summary.csv"
FRAME_SUMMARY_PATH = PROJECT_ROOT / "results" / "frame_level" / "frame_level_results_summary.csv"

OUT_DIR = PROJECT_ROOT / "results" / "final_summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_MD = OUT_DIR / "final_complete_experiment_summary.md"
OUT_CSV = OUT_DIR / "final_key_results.csv"


def load_table(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)


video_df = load_table(VIDEO_SUMMARY_PATH)
frame_df = load_table(FRAME_SUMMARY_PATH)

key_rows = [
    {
        "category": "Best video-level within-dataset result",
        "dataset": "UCF-Crime",
        "model": "UCF-only V2",
        "roc_auc": 0.8619,
        "pr_auc": 0.8543,
        "f1_at_0_5": 0.7581,
        "conclusion": "Strongest within-dataset video-level baseline.",
    },
    {
        "category": "Heterogeneous video-level within-dataset result",
        "dataset": "UCF-Crime",
        "model": "Hetero V1",
        "roc_auc": 0.8537,
        "pr_auc": 0.8087,
        "f1_at_0_5": 0.7688,
        "conclusion": "Comparable UCF-Crime video-level performance after heterogeneous training.",
    },
    {
        "category": "Best cross-dataset improvement",
        "dataset": "XD-Violence",
        "model": "Hetero V1",
        "roc_auc": 0.6295,
        "pr_auc": 0.7557,
        "f1_at_0_5": 0.7230,
        "conclusion": "Heterogeneous training improved ROC-AUC from 0.5101 to 0.6295 and PR-AUC from 0.6420 to 0.7557.",
    },
    {
        "category": "Moderate cross-dataset result",
        "dataset": "UCSD",
        "model": "Hetero V1",
        "roc_auc": 0.7185,
        "pr_auc": 0.7847,
        "f1_at_0_5": 0.6286,
        "conclusion": "Heterogeneous training improved UCSD video-level ROC-AUC and PR-AUC slightly.",
    },
    {
        "category": "Best UCF frame-level ROC/PR",
        "dataset": "UCF-Crime",
        "model": "Hetero V1",
        "roc_auc": 0.7536,
        "pr_auc": 0.1650,
        "f1_at_0_5": 0.2239,
        "conclusion": "Hetero V1 improved UCF frame-level ROC-AUC and PR-AUC over UCF-only V2.",
    },
    {
        "category": "Moderate frame-level cross-dataset result",
        "dataset": "UCSD",
        "model": "Hetero V1",
        "roc_auc": 0.6057,
        "pr_auc": 0.4259,
        "f1_at_0_5": 0.3752,
        "conclusion": "UCSD frame-level evaluation is valid and moderately successful.",
    },
    {
        "category": "Weak frame-level cross-dataset result",
        "dataset": "ShanghaiTech",
        "model": "Hetero V1",
        "roc_auc": 0.4165,
        "pr_auc": 0.3671,
        "f1_at_0_5": 0.0373,
        "conclusion": "ShanghaiTech frame-level evaluation is valid but weak because ROC-AUC is below 0.5.",
    },
    {
        "category": "Invalid frame-level evaluation",
        "dataset": "Avenue",
        "model": "Hetero V1",
        "roc_auc": "N/A",
        "pr_auc": "N/A",
        "f1_at_0_5": "N/A",
        "conclusion": "Avenue true ground-truth annotation masks are missing; testing_vol contains raw video volume data.",
    },
]

key_df = pd.DataFrame(key_rows)
key_df.to_csv(OUT_CSV, index=False)

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("# HeteroVAD-Net Final Complete Experiment Summary\n\n")

    f.write("## 1. Overall Experimental Status\n\n")
    f.write("| Stage | Status | Remarks |\n")
    f.write("|---|---|---|\n")
    f.write("| Dataset metadata creation | Completed | Metadata created for UCF-Crime, XD-Violence, UCSD, ShanghaiTech, and Avenue |\n")
    f.write("| UCF-only training | Completed | UCF-only V2 model trained and evaluated |\n")
    f.write("| Heterogeneous multi-dataset training | Completed | Hetero V1 trained using UCF-Crime, XD-Violence, and normal-only datasets |\n")
    f.write("| Video-level evaluation | Completed | Valid for UCF-Crime, XD-Violence, and UCSD |\n")
    f.write("| Frame-level evaluation | Completed | Valid for UCF-Crime, UCSD, and ShanghaiTech |\n")
    f.write("| Avenue frame-level evaluation | Not reportable | True ground-truth masks are missing |\n\n")

    f.write("## 2. Video-Level Results\n\n")
    f.write(video_df.to_markdown(index=False))
    f.write("\n\n")

    f.write("## 3. Frame-Level Results\n\n")
    f.write(frame_df.to_markdown(index=False))
    f.write("\n\n")

    f.write("## 4. Key Results\n\n")
    f.write(key_df.to_markdown(index=False))
    f.write("\n\n")

    f.write("## 5. Main Findings\n\n")
    f.write("1. The UCF-only V2 model achieved the best video-level UCF-Crime ROC-AUC of 0.8619.\n")
    f.write("2. Hetero V1 maintained comparable UCF-Crime video-level performance with ROC-AUC 0.8537 and improved F1 from 0.7581 to 0.7688.\n")
    f.write("3. Heterogeneous training improved XD-Violence video-level ROC-AUC from 0.5101 to 0.6295.\n")
    f.write("4. Heterogeneous training improved XD-Violence video-level PR-AUC from 0.6420 to 0.7557.\n")
    f.write("5. Heterogeneous training improved UCSD video-level ROC-AUC from 0.6941 to 0.7185.\n")
    f.write("6. Hetero V1 improved UCF-Crime frame-level ROC-AUC from 0.7301 to 0.7536.\n")
    f.write("7. Hetero V1 improved UCF-Crime frame-level PR-AUC from 0.1407 to 0.1650.\n")
    f.write("8. UCSD frame-level evaluation produced a valid moderate result with ROC-AUC 0.6057 and PR-AUC 0.4259.\n")
    f.write("9. ShanghaiTech frame-level evaluation was valid but weak, with ROC-AUC 0.4165.\n")
    f.write("10. Avenue frame-level results should not be reported because true ground-truth masks are not available in the current dataset folder.\n\n")

    f.write("## 6. Final Research Conclusion\n\n")
    f.write(
        "The experiments show that heterogeneous multi-dataset training improves cross-dataset "
        "generalization compared with UCF-only training, especially on XD-Violence and UCSD. "
        "At the same time, Hetero V1 maintains comparable within-dataset performance on UCF-Crime. "
        "Frame-level results further show that Hetero V1 improves UCF-Crime ROC-AUC and PR-AUC, "
        "but cross-dataset frame-level performance remains challenging, especially on ShanghaiTech. "
        "These findings support the need for stronger domain adaptation, temporal localization, "
        "and dataset-specific annotation handling in future versions of HeteroVAD-Net."
    )
    f.write("\n\n")

    f.write("## 7. Recommended Reporting Decision\n\n")
    f.write("| Dataset | Report video-level? | Report frame-level? | Reason |\n")
    f.write("|---|---|---|---|\n")
    f.write("| UCF-Crime | Yes | Yes | Both video-level and frame-level results are valid |\n")
    f.write("| XD-Violence | Yes | No | Current evaluation is video-level only |\n")
    f.write("| UCSD | Yes | Yes | Both video-level and frame-level evaluations are valid |\n")
    f.write("| ShanghaiTech | No for video ROC/PR | Yes, but discuss weak result | Current video metadata has only anomaly videos; frame labels are valid |\n")
    f.write("| Avenue | No | No | True GT masks are missing in current dataset copy |\n")

print("Final complete experiment summary created successfully.")
print("Markdown report:")
print(OUT_MD)
print("Key result CSV:")
print(OUT_CSV)

print("\nKey results:")
print(key_df)
