# HeteroVAD-Net Final Complete Experiment Summary

## 1. Overall Experimental Status

| Stage | Status | Remarks |
|---|---|---|
| Dataset metadata creation | Completed | Metadata created for UCF-Crime, XD-Violence, UCSD, ShanghaiTech, and Avenue |
| UCF-only training | Completed | UCF-only V2 model trained and evaluated |
| Heterogeneous multi-dataset training | Completed | Hetero V1 trained using UCF-Crime, XD-Violence, and normal-only datasets |
| Video-level evaluation | Completed | Valid for UCF-Crime, XD-Violence, and UCSD |
| Frame-level evaluation | Completed | Valid for UCF-Crime, UCSD, and ShanghaiTech |
| Avenue frame-level evaluation | Not reportable | True ground-truth masks are missing |

## 2. Video-Level Results

| setting        | training_model   | testing_dataset   |   roc_auc |   pr_auc |   f1_at_0_5 |   normal_mean_score |   anomaly_mean_score | remarks                                                 |
|:---------------|:-----------------|:------------------|----------:|---------:|------------:|--------------------:|---------------------:|:--------------------------------------------------------|
| Within-dataset | UCF-only V2      | UCF-Crime         |    0.8619 |   0.8543 |      0.7581 |              0.2897 |               0.6966 | Best UCF-only baseline                                  |
| Within-dataset | Hetero V1        | UCF-Crime         |    0.8537 |   0.8087 |      0.7688 |              0.4532 |               0.8195 | Comparable UCF performance after heterogeneous training |
| Cross-dataset  | UCF-only V2      | XD-Violence       |    0.5101 |   0.642  |      0.7248 |              0.7287 |               0.7375 | Weak cross-dataset separation                           |
| Cross-dataset  | Hetero V1        | XD-Violence       |    0.6295 |   0.7557 |      0.723  |              0.6763 |               0.7635 | Improved cross-dataset generalization                   |
| Cross-dataset  | UCF-only V2      | UCSD              |    0.6941 |   0.775  |      0.6286 |              0.8777 |               0.9006 | Moderate cross-dataset result                           |
| Cross-dataset  | Hetero V1        | UCSD              |    0.7185 |   0.7847 |      0.6286 |              0.6369 |               0.7461 | Improved ROC-AUC and score separation                   |
| Cross-dataset  | UCF-only V2      | ShanghaiTech      |  N/A      | N/A      |    N/A      |            N/A      |               0.5141 | Only anomaly videos in current video-level metadata     |
| Cross-dataset  | Hetero V1        | ShanghaiTech      |  N/A      | N/A      |    N/A      |            N/A      |               0.2883 | Frame-level/pixel-level evaluation required             |
| Cross-dataset  | UCF-only V2      | Avenue            |  N/A      | N/A      |    N/A      |            N/A      |               0.4574 | Only anomaly videos in current video-level metadata     |
| Cross-dataset  | Hetero V1        | Avenue            |  N/A      | N/A      |    N/A      |            N/A      |               0.3532 | Frame-level evaluation required                         |

## 3. Frame-Level Results

| dataset      | model       | evaluation_level   |   total_frames |   normal_frames |   anomaly_frames |   roc_auc |   pr_auc |   f1_at_0_5 |   precision_at_0_5 |   recall_at_0_5 |   best_f1 |   best_threshold |   best_precision |   best_recall | status         | remarks                                                                                         |
|:-------------|:------------|:-------------------|---------------:|----------------:|-----------------:|----------:|---------:|------------:|-------------------:|----------------:|----------:|-----------------:|-----------------:|--------------:|:---------------|:------------------------------------------------------------------------------------------------|
| UCF-Crime    | UCF-only V2 | Frame-level        |        1111808 |         1027477 |            84331 |    0.7301 |   0.1407 |      0.2385 |             0.1418 |          0.7506 |    0.2811 |             0.72 |           0.183  |        0.606  | Valid          | UCF-only baseline frame-level result                                                            |
| UCF-Crime    | Hetero V1   | Frame-level        |        1111808 |         1027477 |            84331 |    0.7536 |   0.165  |      0.2239 |             0.128  |          0.8946 |    0.2643 |             0.73 |           0.1632 |        0.6945 | Valid          | Improved ROC-AUC and PR-AUC compared with UCF-only V2                                           |
| UCSD         | Hetero V1   | Frame-level        |           9210 |            6327 |             2883 |    0.6057 |   0.4259 |      0.3752 |             0.4207 |          0.3385 |    0.4861 |             0.35 |           0.3495 |        0.7978 | Valid          | Moderate frame-level cross-dataset result                                                       |
| ShanghaiTech | Hetero V1   | Frame-level        |          40791 |           23465 |            17326 |    0.4165 |   0.3671 |      0.0373 |             0.3285 |          0.0198 |    0.5962 |             0.01 |           0.4248 |        1      | Valid but weak | ROC-AUC below 0.5; poor frame-level cross-dataset generalization                                |
| Avenue       | Hetero V1   | Frame-level        |          15324 |               0 |            15324 |  N/A      | N/A      |    N/A      |           N/A      |        N/A      |  N/A      |           N/A    |         N/A      |      N/A      | Invalid        | Ground-truth annotation masks are missing; testing_vol contains raw video volume, not binary GT |

## 4. Key Results

| category                                        | dataset      | model       | roc_auc   | pr_auc   | f1_at_0_5   | conclusion                                                                                         |
|:------------------------------------------------|:-------------|:------------|:----------|:---------|:------------|:---------------------------------------------------------------------------------------------------|
| Best video-level within-dataset result          | UCF-Crime    | UCF-only V2 | 0.8619    | 0.8543   | 0.7581      | Strongest within-dataset video-level baseline.                                                     |
| Heterogeneous video-level within-dataset result | UCF-Crime    | Hetero V1   | 0.8537    | 0.8087   | 0.7688      | Comparable UCF-Crime video-level performance after heterogeneous training.                         |
| Best cross-dataset improvement                  | XD-Violence  | Hetero V1   | 0.6295    | 0.7557   | 0.723       | Heterogeneous training improved ROC-AUC from 0.5101 to 0.6295 and PR-AUC from 0.6420 to 0.7557.    |
| Moderate cross-dataset result                   | UCSD         | Hetero V1   | 0.7185    | 0.7847   | 0.6286      | Heterogeneous training improved UCSD video-level ROC-AUC and PR-AUC slightly.                      |
| Best UCF frame-level ROC/PR                     | UCF-Crime    | Hetero V1   | 0.7536    | 0.165    | 0.2239      | Hetero V1 improved UCF frame-level ROC-AUC and PR-AUC over UCF-only V2.                            |
| Moderate frame-level cross-dataset result       | UCSD         | Hetero V1   | 0.6057    | 0.4259   | 0.3752      | UCSD frame-level evaluation is valid and moderately successful.                                    |
| Weak frame-level cross-dataset result           | ShanghaiTech | Hetero V1   | 0.4165    | 0.3671   | 0.0373      | ShanghaiTech frame-level evaluation is valid but weak because ROC-AUC is below 0.5.                |
| Invalid frame-level evaluation                  | Avenue       | Hetero V1   | N/A       | N/A      | N/A         | Avenue true ground-truth annotation masks are missing; testing_vol contains raw video volume data. |

## 5. Main Findings

1. The UCF-only V2 model achieved the best video-level UCF-Crime ROC-AUC of 0.8619.
2. Hetero V1 maintained comparable UCF-Crime video-level performance with ROC-AUC 0.8537 and improved F1 from 0.7581 to 0.7688.
3. Heterogeneous training improved XD-Violence video-level ROC-AUC from 0.5101 to 0.6295.
4. Heterogeneous training improved XD-Violence video-level PR-AUC from 0.6420 to 0.7557.
5. Heterogeneous training improved UCSD video-level ROC-AUC from 0.6941 to 0.7185.
6. Hetero V1 improved UCF-Crime frame-level ROC-AUC from 0.7301 to 0.7536.
7. Hetero V1 improved UCF-Crime frame-level PR-AUC from 0.1407 to 0.1650.
8. UCSD frame-level evaluation produced a valid moderate result with ROC-AUC 0.6057 and PR-AUC 0.4259.
9. ShanghaiTech frame-level evaluation was valid but weak, with ROC-AUC 0.4165.
10. Avenue frame-level results should not be reported because true ground-truth masks are not available in the current dataset folder.

## 6. Final Research Conclusion

The experiments show that heterogeneous multi-dataset training improves cross-dataset generalization compared with UCF-only training, especially on XD-Violence and UCSD. At the same time, Hetero V1 maintains comparable within-dataset performance on UCF-Crime. Frame-level results further show that Hetero V1 improves UCF-Crime ROC-AUC and PR-AUC, but cross-dataset frame-level performance remains challenging, especially on ShanghaiTech. These findings support the need for stronger domain adaptation, temporal localization, and dataset-specific annotation handling in future versions of HeteroVAD-Net.

## 7. Recommended Reporting Decision

| Dataset | Report video-level? | Report frame-level? | Reason |
|---|---|---|---|
| UCF-Crime | Yes | Yes | Both video-level and frame-level results are valid |
| XD-Violence | Yes | No | Current evaluation is video-level only |
| UCSD | Yes | Yes | Both video-level and frame-level evaluations are valid |
| ShanghaiTech | No for video ROC/PR | Yes, but discuss weak result | Current video metadata has only anomaly videos; frame labels are valid |
| Avenue | No | No | True GT masks are missing in current dataset copy |
