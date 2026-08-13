from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "within_dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    rows = [
        {
            "experiment": "UCF 2-epoch baseline",
            "checkpoint": "ucf_balanced_best_old_2epoch.pth",
            "evaluation_type": "video_level_multiclip",
            "roc_auc": 0.7054,
            "pr_auc": 0.6772,
            "f1_at_0_5": 0.6604,
            "best_f1": "",
            "best_threshold": "",
            "notes": "Initial balanced smoke-level training with 2 epochs and 20 batches per epoch.",
        },
        {
            "experiment": "UCF 2-epoch baseline",
            "checkpoint": "ucf_balanced_best_old_2epoch.pth",
            "evaluation_type": "frame_level_v1",
            "roc_auc": 0.6019,
            "pr_auc": 0.1007,
            "f1_at_0_5": 0.1431,
            "best_f1": 0.1696,
            "best_threshold": 0.69,
            "notes": "Frame-level evaluation using clip-level top-k scores.",
        },
        {
            "experiment": "UCF V2 improved training",
            "checkpoint": "ucf_balanced_v2_best.pth",
            "evaluation_type": "video_level_multiclip",
            "roc_auc": 0.8619,
            "pr_auc": 0.8543,
            "f1_at_0_5": 0.7581,
            "best_f1": "",
            "best_threshold": "",
            "notes": "10 epochs, 100 batches per epoch, batch size 8, stronger hard-normal loss.",
        },
        {
            "experiment": "UCF V2 improved training",
            "checkpoint": "ucf_balanced_v2_best.pth",
            "evaluation_type": "frame_level_v1_raw",
            "roc_auc": 0.7301,
            "pr_auc": 0.1407,
            "f1_at_0_5": 0.2385,
            "best_f1": 0.2811,
            "best_threshold": 0.72,
            "notes": "Best frame result so far. Use raw/global scores; avoid per-video min-max normalization.",
        },
        {
            "experiment": "UCF V2 improved training",
            "checkpoint": "ucf_balanced_v2_best.pth",
            "evaluation_type": "frame_level_v1_global_minmax",
            "roc_auc": 0.7301,
            "pr_auc": 0.1407,
            "f1_at_0_5": 0.2394,
            "best_f1": 0.2813,
            "best_threshold": 0.73,
            "notes": "Almost same ROC/PR as raw scores. Slightly better F1@0.5.",
        },
    ]

    df = pd.DataFrame(rows)

    output_csv = OUTPUT_DIR / "ucf_experiment_summary.csv"
    output_md = OUTPUT_DIR / "ucf_experiment_summary.md"

    df.to_csv(output_csv, index=False)

    with open(output_md, "w") as f:
        f.write("# UCF-Crime Experiment Summary\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")

    print("UCF experiment summary created successfully.")
    print("CSV:")
    print(output_csv)
    print("Markdown:")
    print(output_md)

    print("\nSummary:")
    print(df)


if __name__ == "__main__":
    main()
