# Model cards

## Champion: XGBoost (`xgb-synthetic-v1`)

| | |
| --- | --- |
| Type | Gradient-boosted trees, 20 features, 180 rounds, depth 4 |
| Training data | 60,000 simulated transactions, seed 7, chronological split |
| Tuning | Optuna, 20 trials on a period inside the training data |
| Class imbalance | Fraud weighted by the square root of the class ratio, then Platt calibration on later data |
| Artifact | `artifacts/champion/`, about 300 KB, SHA-256 in `registry.json` |
| Intended use | Demonstration and research on simulated payments |
| Not intended for | Real payments, credit decisions, or judgements about people |

All candidates on the final test period (simulated):

<!-- table:candidates -->
| Model | PR-AUC | ROC-AUC | Recall at 1% FPR | Precision | Recall | MCC | Simulated cost | Latency P50 / P95, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost (defaults) | 0.704 | 0.988 | 0.859 | 0.373 | 0.918 | 0.575 | $4,188 | 0.20 / 0.24 |
| XGBoost (tuned) (selected) | 0.703 | 0.988 | 0.864 | 0.419 | 0.923 | 0.612 | $3,783 | 0.20 / 0.24 |
| Random Forest | 0.702 | 0.982 | 0.836 | 0.377 | 0.904 | 0.573 | $4,447 | 6.72 / 7.53 |
| Random Forest + undersampling | 0.697 | 0.984 | 0.850 | 0.417 | 0.909 | 0.607 | $3,859 | 11.11 / 11.84 |
| XGBoost (unweighted) | 0.681 | 0.987 | 0.855 | 0.408 | 0.923 | 0.604 | $3,672 | 0.20 / 0.24 |
| Logistic Regression | 0.673 | 0.984 | 0.804 | 0.418 | 0.868 | 0.593 | $4,527 | 0.19 / 0.23 |
| Random Forest + SMOTE (train only) | 0.667 | 0.984 | 0.850 | 0.418 | 0.900 | 0.604 | $4,629 | 6.58 / 7.09 |
| Dummy (prior) | 0.018 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | $27,161 | 0.01 / 0.02 |
<!-- /table -->

The model was selected on an earlier period by PR-AUC. That is why another candidate can lead a single column here.

**Most important features** (mean absolute SHAP value): amount relative to the customer's average, amount, distance from the usual location, unusual amount (z-score), high-value category.

## Online models

| | Adaptive Random Forest | Logistic regression |
| --- | --- | --- |
| Library | River | River |
| Learning | One verified label at a time | One verified label at a time |
| Imbalance | Legitimate examples are undersampled; scores are corrected for it | Same |
| Drift | Replaces trees whose error drifts | Forgets gradually through its learning rate |
| State | Checkpointed with checksum | Checkpointed with checksum |

## SentiNel hybrid

A weighted blend of the three, described in [architecture](architecture.md#the-hybrid-model). Results are in the [technical report](technical_report.md).

## Real-data check

Chronological 70/30 split of ULB, 107 frauds in the test period:

<!-- table:ulb -->
| Model | PR-AUC | ROC-AUC | Recall at 0.1% FPR | Seconds |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.744 | 0.979 | 0.804 | 0.3 |
| Random Forest (undersampled training) | 0.815 | 0.979 | 0.822 | 4.2 |
| XGBoost | 0.811 | 0.981 | 0.813 | 3.7 |
| Online Logistic Regression | 0.782 | 0.955 | 0.776 | 0.9 |
| Adaptive Random Forest | 0.757 | 0.962 | 0.804 | 2.5 |
<!-- /table -->

## Ethical considerations

- A false alarm blocks a legitimate customer. Location, time and device features can affect travellers, shift workers and people who change phones more than others.
- The simulated data has no demographic attributes, so fairness has **not** been evaluated.
- A real deployment would need human review, appeals, monitoring by customer group and a legal assessment.
