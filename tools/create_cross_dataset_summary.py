from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    rows = [
        {
            "training_dataset": "ucfcrime",
            "testing_dataset": "ucfcrime",
            "evaluation_type": "within_dataset_video_level",
            "num_videos": 290,
            "normal_videos": 150,
            "anomaly_videos": 140,
            "roc_auc": 0.8619,
            "pr_auc": 0.8543,
            "f1_at_0_5": 0.7581,
            "normal_mean_score": 0.2897,
            "anomaly_mean_score": 0.6966,
            "notes": "Best UCF within-dataset video-level result using V2 checkpoint.",
        },
        {
            "training_dataset": "ucfcrime",
            "testing_dataset": "xdviolence",
            "evaluation_type": "cross_dataset_video_level",
            "num_videos": 800,
            "normal_videos": 300,
            "anomaly_videos": 500,
            "roc_auc": 0.5101,
            "pr_auc": 0.6420,
            "f1_at_0_5": 0.7248,
            "normal_mean_score": 0.7287,
            "anomaly_mean_score": 0.7375,
            "notes": "Poor cross-dataset separation; normal and anomaly scores are very close.",
        },
        {
            "training_dataset": "ucfcrime",
            "testing_dataset": "ucsd",
            "evaluation_type": "cross_dataset_video_level",
            "num_videos": 48,
            "normal_videos": 26,
            "anomaly_videos": 22,
            "roc_auc": 0.6941,
            "pr_auc": 0.7750,
            "f1_at_0_5": 0.6286,
            "normal_mean_score": 0.8777,
            "anomaly_mean_score": 0.9006,
            "notes": "Moderate transfer, but scores are high for both normal and anomaly videos.",
        },
        {
            "training_dataset": "ucfcrime",
            "testing_dataset": "shanghaitech",
            "evaluation_type": "cross_dataset_video_level",
            "num_videos": 107,
            "normal_videos": 0,
            "anomaly_videos": 107,
            "roc_auc": "N/A",
            "pr_auc": "N/A",
            "f1_at_0_5": "N/A",
            "normal_mean_score": "N/A",
            "anomaly_mean_score": 0.5141,
            "notes": "ROC-AUC not computed because only anomaly videos are present in current test metadata.",
        },
        {
            "training_dataset": "ucfcrime",
            "testing_dataset": "avenue",
            "evaluation_type": "cross_dataset_video_level",
            "num_videos": 21,
            "normal_videos": 0,
            "anomaly_videos": 21,
            "roc_auc": "N/A",
            "pr_auc": "N/A",
            "f1_at_0_5": "N/A",
            "normal_mean_score": "N/A",
            "anomaly_mean_score": 0.4574,
            "notes": "ROC-AUC not computed because only anomaly videos are present in current test metadata.",
        },
    ]

    df = pd.DataFrame(rows)

    output_csv = OUTPUT_DIR / "cross_dataset_summary.csv"
    output_md = OUTPUT_DIR / "cross_dataset_summary.md"

    df.to_csv(output_csv, index=False)

    with open(output_md, "w") as f:
        f.write("# Cross-Dataset Evaluation Summary\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")

    print("Cross-dataset summary created successfully.")
    print("CSV:")
    print(output_csv)
    print("Markdown:")
    print(output_md)

    print("\nSummary:")
    print(df)


if __name__ == "__main__":
    main()
