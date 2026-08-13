from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

rows = [
    {
        "testing_dataset": "xdviolence",
        "ucf_only_roc_auc": 0.5101,
        "hetero_v1_roc_auc": 0.6295,
        "roc_auc_improvement": 0.6295 - 0.5101,
        "ucf_only_pr_auc": 0.6420,
        "hetero_v1_pr_auc": 0.7557,
        "pr_auc_improvement": 0.7557 - 0.6420,
        "ucf_only_f1_at_0_5": 0.7248,
        "hetero_v1_f1_at_0_5": 0.7230,
        "ucf_only_normal_mean": 0.7287,
        "ucf_only_anomaly_mean": 0.7375,
        "hetero_v1_normal_mean": 0.6763,
        "hetero_v1_anomaly_mean": 0.7635,
        "status": "Improved cross-dataset ROC-AUC and PR-AUC",
    },
    {
        "testing_dataset": "ucsd",
        "ucf_only_roc_auc": 0.6941,
        "hetero_v1_roc_auc": 0.7185,
        "roc_auc_improvement": 0.7185 - 0.6941,
        "ucf_only_pr_auc": 0.7750,
        "hetero_v1_pr_auc": 0.7847,
        "pr_auc_improvement": 0.7847 - 0.7750,
        "ucf_only_f1_at_0_5": 0.6286,
        "hetero_v1_f1_at_0_5": 0.6286,
        "ucf_only_normal_mean": 0.8777,
        "ucf_only_anomaly_mean": 0.9006,
        "hetero_v1_normal_mean": 0.6369,
        "hetero_v1_anomaly_mean": 0.7461,
        "status": "Small ROC-AUC and PR-AUC improvement; better score separation",
    },
    {
        "testing_dataset": "shanghaitech",
        "ucf_only_roc_auc": "N/A",
        "hetero_v1_roc_auc": "N/A",
        "roc_auc_improvement": "N/A",
        "ucf_only_pr_auc": "N/A",
        "hetero_v1_pr_auc": "N/A",
        "pr_auc_improvement": "N/A",
        "ucf_only_f1_at_0_5": "N/A",
        "hetero_v1_f1_at_0_5": "N/A",
        "ucf_only_normal_mean": "N/A",
        "ucf_only_anomaly_mean": 0.5141,
        "hetero_v1_normal_mean": "N/A",
        "hetero_v1_anomaly_mean": 0.2883,
        "status": "Only anomaly videos in current video-level metadata; frame-level evaluation required",
    },
    {
        "testing_dataset": "avenue",
        "ucf_only_roc_auc": "N/A",
        "hetero_v1_roc_auc": "N/A",
        "roc_auc_improvement": "N/A",
        "ucf_only_pr_auc": "N/A",
        "hetero_v1_pr_auc": "N/A",
        "pr_auc_improvement": "N/A",
        "ucf_only_f1_at_0_5": "N/A",
        "hetero_v1_f1_at_0_5": "N/A",
        "ucf_only_normal_mean": "N/A",
        "ucf_only_anomaly_mean": 0.4574,
        "hetero_v1_normal_mean": "N/A",
        "hetero_v1_anomaly_mean": 0.3532,
        "status": "Only anomaly videos in current video-level metadata; frame-level evaluation required",
    },
]

df = pd.DataFrame(rows)

out_csv = OUT_DIR / "ucf_only_vs_hetero_v1_comparison_summary.csv"
out_md = OUT_DIR / "ucf_only_vs_hetero_v1_comparison_summary.md"

df.to_csv(out_csv, index=False)

with open(out_md, "w", encoding="utf-8") as f:
    f.write("# UCF-only vs Heterogeneous V1 Cross-Dataset Comparison\n\n")
    f.write(df.to_markdown(index=False))
    f.write("\n\n")
    f.write("## Key Observation\n\n")
    f.write(
        "Heterogeneous multi-dataset training improved cross-dataset generalization "
        "on XD-Violence and UCSD. The largest improvement was observed on XD-Violence, "
        "where ROC-AUC increased from 0.5101 to 0.6295 and PR-AUC increased from "
        "0.6420 to 0.7557.\n"
    )

print("Comparison summary created successfully.")
print("CSV:")
print(out_csv)
print("Markdown:")
print(out_md)
print("\nSummary:")
print(df)
