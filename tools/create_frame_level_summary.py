from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "results" / "frame_level"
OUT_DIR.mkdir(parents=True, exist_ok=True)

rows = [
    {
        "dataset": "UCF-Crime",
        "model": "UCF-only V2",
        "evaluation_level": "Frame-level",
        "total_frames": 1111808,
        "normal_frames": 1027477,
        "anomaly_frames": 84331,
        "roc_auc": 0.7301,
        "pr_auc": 0.1407,
        "f1_at_0_5": 0.2385,
        "precision_at_0_5": 0.1418,
        "recall_at_0_5": 0.7506,
        "best_f1": 0.2811,
        "best_threshold": 0.72,
        "best_precision": 0.1830,
        "best_recall": 0.6060,
        "status": "Valid",
        "remarks": "UCF-only baseline frame-level result",
    },
    {
        "dataset": "UCF-Crime",
        "model": "Hetero V1",
        "evaluation_level": "Frame-level",
        "total_frames": 1111808,
        "normal_frames": 1027477,
        "anomaly_frames": 84331,
        "roc_auc": 0.7536,
        "pr_auc": 0.1650,
        "f1_at_0_5": 0.2239,
        "precision_at_0_5": 0.1280,
        "recall_at_0_5": 0.8946,
        "best_f1": 0.2643,
        "best_threshold": 0.73,
        "best_precision": 0.1632,
        "best_recall": 0.6945,
        "status": "Valid",
        "remarks": "Improved ROC-AUC and PR-AUC compared with UCF-only V2",
    },
    {
        "dataset": "UCSD",
        "model": "Hetero V1",
        "evaluation_level": "Frame-level",
        "total_frames": 9210,
        "normal_frames": 6327,
        "anomaly_frames": 2883,
        "roc_auc": 0.6057,
        "pr_auc": 0.4259,
        "f1_at_0_5": 0.3752,
        "precision_at_0_5": 0.4207,
        "recall_at_0_5": 0.3385,
        "best_f1": 0.4861,
        "best_threshold": 0.35,
        "best_precision": 0.3495,
        "best_recall": 0.7978,
        "status": "Valid",
        "remarks": "Moderate frame-level cross-dataset result",
    },
    {
        "dataset": "ShanghaiTech",
        "model": "Hetero V1",
        "evaluation_level": "Frame-level",
        "total_frames": 40791,
        "normal_frames": 23465,
        "anomaly_frames": 17326,
        "roc_auc": 0.4165,
        "pr_auc": 0.3671,
        "f1_at_0_5": 0.0373,
        "precision_at_0_5": 0.3285,
        "recall_at_0_5": 0.0198,
        "best_f1": 0.5962,
        "best_threshold": 0.01,
        "best_precision": 0.4248,
        "best_recall": 1.0000,
        "status": "Valid but weak",
        "remarks": "ROC-AUC below 0.5; poor frame-level cross-dataset generalization",
    },
    {
        "dataset": "Avenue",
        "model": "Hetero V1",
        "evaluation_level": "Frame-level",
        "total_frames": 15324,
        "normal_frames": 0,
        "anomaly_frames": 15324,
        "roc_auc": "N/A",
        "pr_auc": "N/A",
        "f1_at_0_5": "N/A",
        "precision_at_0_5": "N/A",
        "recall_at_0_5": "N/A",
        "best_f1": "N/A",
        "best_threshold": "N/A",
        "best_precision": "N/A",
        "best_recall": "N/A",
        "status": "Invalid",
        "remarks": "Ground-truth annotation masks are missing; testing_vol contains raw video volume, not binary GT",
    },
]

df = pd.DataFrame(rows)

csv_path = OUT_DIR / "frame_level_results_summary.csv"
md_path = OUT_DIR / "frame_level_results_summary.md"

df.to_csv(csv_path, index=False)

with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Frame-Level Results Summary\n\n")
    f.write(df.to_markdown(index=False))
    f.write("\n\n")
    f.write("## Key Findings\n\n")
    f.write("1. Hetero V1 improved UCF-Crime frame-level ROC-AUC from 0.7301 to 0.7536.\n")
    f.write("2. Hetero V1 improved UCF-Crime frame-level PR-AUC from 0.1407 to 0.1650.\n")
    f.write("3. UCF-only V2 achieved slightly better F1@0.5 and best F1 on UCF-Crime.\n")
    f.write("4. UCSD produced a valid moderate frame-level cross-dataset result with ROC-AUC 0.6057 and PR-AUC 0.4259.\n")
    f.write("5. ShanghaiTech frame-level evaluation was valid but weak, with ROC-AUC below 0.5.\n")
    f.write("6. Avenue frame-level evaluation cannot be reported because true ground-truth annotation masks are missing.\n")

print("Updated frame-level results summary created successfully.")
print("CSV:")
print(csv_path)
print("Markdown:")
print(md_path)
print("\nSummary:")
print(df)
