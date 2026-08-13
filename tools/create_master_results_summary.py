from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

rows = [
    {
        "setting": "Within-dataset",
        "training_model": "UCF-only V2",
        "testing_dataset": "UCF-Crime",
        "roc_auc": 0.8619,
        "pr_auc": 0.8543,
        "f1_at_0_5": 0.7581,
        "normal_mean_score": 0.2897,
        "anomaly_mean_score": 0.6966,
        "remarks": "Best UCF-only baseline",
    },
    {
        "setting": "Within-dataset",
        "training_model": "Hetero V1",
        "testing_dataset": "UCF-Crime",
        "roc_auc": 0.8537,
        "pr_auc": 0.8087,
        "f1_at_0_5": 0.7688,
        "normal_mean_score": 0.4532,
        "anomaly_mean_score": 0.8195,
        "remarks": "Comparable UCF performance after heterogeneous training",
    },
    {
        "setting": "Cross-dataset",
        "training_model": "UCF-only V2",
        "testing_dataset": "XD-Violence",
        "roc_auc": 0.5101,
        "pr_auc": 0.6420,
        "f1_at_0_5": 0.7248,
        "normal_mean_score": 0.7287,
        "anomaly_mean_score": 0.7375,
        "remarks": "Weak cross-dataset separation",
    },
    {
        "setting": "Cross-dataset",
        "training_model": "Hetero V1",
        "testing_dataset": "XD-Violence",
        "roc_auc": 0.6295,
        "pr_auc": 0.7557,
        "f1_at_0_5": 0.7230,
        "normal_mean_score": 0.6763,
        "anomaly_mean_score": 0.7635,
        "remarks": "Improved cross-dataset generalization",
    },
    {
        "setting": "Cross-dataset",
        "training_model": "UCF-only V2",
        "testing_dataset": "UCSD",
        "roc_auc": 0.6941,
        "pr_auc": 0.7750,
        "f1_at_0_5": 0.6286,
        "normal_mean_score": 0.8777,
        "anomaly_mean_score": 0.9006,
        "remarks": "Moderate cross-dataset result",
    },
    {
        "setting": "Cross-dataset",
        "training_model": "Hetero V1",
        "testing_dataset": "UCSD",
        "roc_auc": 0.7185,
        "pr_auc": 0.7847,
        "f1_at_0_5": 0.6286,
        "normal_mean_score": 0.6369,
        "anomaly_mean_score": 0.7461,
        "remarks": "Improved ROC-AUC and score separation",
    },
    {
        "setting": "Cross-dataset",
        "training_model": "UCF-only V2",
        "testing_dataset": "ShanghaiTech",
        "roc_auc": "N/A",
        "pr_auc": "N/A",
        "f1_at_0_5": "N/A",
        "normal_mean_score": "N/A",
        "anomaly_mean_score": 0.5141,
        "remarks": "Only anomaly videos in current video-level metadata",
    },
    {
        "setting": "Cross-dataset",
        "training_model": "Hetero V1",
        "testing_dataset": "ShanghaiTech",
        "roc_auc": "N/A",
        "pr_auc": "N/A",
        "f1_at_0_5": "N/A",
        "normal_mean_score": "N/A",
        "anomaly_mean_score": 0.2883,
        "remarks": "Frame-level/pixel-level evaluation required",
    },
    {
        "setting": "Cross-dataset",
        "training_model": "UCF-only V2",
        "testing_dataset": "Avenue",
        "roc_auc": "N/A",
        "pr_auc": "N/A",
        "f1_at_0_5": "N/A",
        "normal_mean_score": "N/A",
        "anomaly_mean_score": 0.4574,
        "remarks": "Only anomaly videos in current video-level metadata",
    },
    {
        "setting": "Cross-dataset",
        "training_model": "Hetero V1",
        "testing_dataset": "Avenue",
        "roc_auc": "N/A",
        "pr_auc": "N/A",
        "f1_at_0_5": "N/A",
        "normal_mean_score": "N/A",
        "anomaly_mean_score": 0.3532,
        "remarks": "Frame-level evaluation required",
    },
]

df = pd.DataFrame(rows)

csv_path = OUT_DIR / "master_results_summary.csv"
md_path = OUT_DIR / "master_results_summary.md"

df.to_csv(csv_path, index=False)

with open(md_path, "w", encoding="utf-8") as f:
    f.write("# HeteroVAD-Net Master Results Summary\n\n")
    f.write(df.to_markdown(index=False))
    f.write("\n\n")
    f.write("## Key Findings\n\n")
    f.write("1. Heterogeneous training improved cross-dataset ROC-AUC on XD-Violence from 0.5101 to 0.6295.\n")
    f.write("2. Heterogeneous training improved cross-dataset ROC-AUC on UCSD from 0.6941 to 0.7185.\n")
    f.write("3. UCF-Crime within-dataset ROC-AUC remained comparable after heterogeneous training: 0.8619 to 0.8537.\n")
    f.write("4. UCF-Crime F1 improved slightly after heterogeneous training: 0.7581 to 0.7688.\n")
    f.write("5. ShanghaiTech and Avenue require frame-level evaluation because the current video-level metadata contains only anomaly test videos.\n")

print("Master results summary created successfully.")
print("CSV:")
print(csv_path)
print("Markdown:")
print(md_path)
print("\nSummary:")
print(df)
