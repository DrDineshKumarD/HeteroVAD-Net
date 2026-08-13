# Frame-Level Results Summary

| dataset      | model       | evaluation_level   |   total_frames |   normal_frames |   anomaly_frames | roc_auc   | pr_auc   | f1_at_0_5   | precision_at_0_5   | recall_at_0_5   | best_f1   | best_threshold   | best_precision   | best_recall   | status         | remarks                                                                                         |
|:-------------|:------------|:-------------------|---------------:|----------------:|-----------------:|:----------|:---------|:------------|:-------------------|:----------------|:----------|:-----------------|:-----------------|:--------------|:---------------|:------------------------------------------------------------------------------------------------|
| UCF-Crime    | UCF-only V2 | Frame-level        |        1111808 |         1027477 |            84331 | 0.7301    | 0.1407   | 0.2385      | 0.1418             | 0.7506          | 0.2811    | 0.72             | 0.183            | 0.606         | Valid          | UCF-only baseline frame-level result                                                            |
| UCF-Crime    | Hetero V1   | Frame-level        |        1111808 |         1027477 |            84331 | 0.7536    | 0.165    | 0.2239      | 0.128              | 0.8946          | 0.2643    | 0.73             | 0.1632           | 0.6945        | Valid          | Improved ROC-AUC and PR-AUC compared with UCF-only V2                                           |
| UCSD         | Hetero V1   | Frame-level        |           9210 |            6327 |             2883 | 0.6057    | 0.4259   | 0.3752      | 0.4207             | 0.3385          | 0.4861    | 0.35             | 0.3495           | 0.7978        | Valid          | Moderate frame-level cross-dataset result                                                       |
| ShanghaiTech | Hetero V1   | Frame-level        |          40791 |           23465 |            17326 | 0.4165    | 0.3671   | 0.0373      | 0.3285             | 0.0198          | 0.5962    | 0.01             | 0.4248           | 1.0           | Valid but weak | ROC-AUC below 0.5; poor frame-level cross-dataset generalization                                |
| Avenue       | Hetero V1   | Frame-level        |          15324 |               0 |            15324 | N/A       | N/A      | N/A         | N/A                | N/A             | N/A       | N/A              | N/A              | N/A           | Invalid        | Ground-truth annotation masks are missing; testing_vol contains raw video volume, not binary GT |

## Key Findings

1. Hetero V1 improved UCF-Crime frame-level ROC-AUC from 0.7301 to 0.7536.
2. Hetero V1 improved UCF-Crime frame-level PR-AUC from 0.1407 to 0.1650.
3. UCF-only V2 achieved slightly better F1@0.5 and best F1 on UCF-Crime.
4. UCSD produced a valid moderate frame-level cross-dataset result with ROC-AUC 0.6057 and PR-AUC 0.4259.
5. ShanghaiTech frame-level evaluation was valid but weak, with ROC-AUC below 0.5.
6. Avenue frame-level evaluation cannot be reported because true ground-truth annotation masks are missing.
