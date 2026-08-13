# HeteroVAD-Net Master Results Summary

| setting        | training_model   | testing_dataset   | roc_auc   | pr_auc   | f1_at_0_5   | normal_mean_score   |   anomaly_mean_score | remarks                                                 |
|:---------------|:-----------------|:------------------|:----------|:---------|:------------|:--------------------|---------------------:|:--------------------------------------------------------|
| Within-dataset | UCF-only V2      | UCF-Crime         | 0.8619    | 0.8543   | 0.7581      | 0.2897              |               0.6966 | Best UCF-only baseline                                  |
| Within-dataset | Hetero V1        | UCF-Crime         | 0.8537    | 0.8087   | 0.7688      | 0.4532              |               0.8195 | Comparable UCF performance after heterogeneous training |
| Cross-dataset  | UCF-only V2      | XD-Violence       | 0.5101    | 0.642    | 0.7248      | 0.7287              |               0.7375 | Weak cross-dataset separation                           |
| Cross-dataset  | Hetero V1        | XD-Violence       | 0.6295    | 0.7557   | 0.723       | 0.6763              |               0.7635 | Improved cross-dataset generalization                   |
| Cross-dataset  | UCF-only V2      | UCSD              | 0.6941    | 0.775    | 0.6286      | 0.8777              |               0.9006 | Moderate cross-dataset result                           |
| Cross-dataset  | Hetero V1        | UCSD              | 0.7185    | 0.7847   | 0.6286      | 0.6369              |               0.7461 | Improved ROC-AUC and score separation                   |
| Cross-dataset  | UCF-only V2      | ShanghaiTech      | N/A       | N/A      | N/A         | N/A                 |               0.5141 | Only anomaly videos in current video-level metadata     |
| Cross-dataset  | Hetero V1        | ShanghaiTech      | N/A       | N/A      | N/A         | N/A                 |               0.2883 | Frame-level/pixel-level evaluation required             |
| Cross-dataset  | UCF-only V2      | Avenue            | N/A       | N/A      | N/A         | N/A                 |               0.4574 | Only anomaly videos in current video-level metadata     |
| Cross-dataset  | Hetero V1        | Avenue            | N/A       | N/A      | N/A         | N/A                 |               0.3532 | Frame-level evaluation required                         |

## Key Findings

1. Heterogeneous training improved cross-dataset ROC-AUC on XD-Violence from 0.5101 to 0.6295.
2. Heterogeneous training improved cross-dataset ROC-AUC on UCSD from 0.6941 to 0.7185.
3. UCF-Crime within-dataset ROC-AUC remained comparable after heterogeneous training: 0.8619 to 0.8537.
4. UCF-Crime F1 improved slightly after heterogeneous training: 0.7581 to 0.7688.
5. ShanghaiTech and Avenue require frame-level evaluation because the current video-level metadata contains only anomaly test videos.
