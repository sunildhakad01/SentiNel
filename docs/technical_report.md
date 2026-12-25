# SentiNel: adapting fraud detection to concept drift under delayed labels

*Technical report, December 2026. All drift results use simulated payments. All amounts are simulated estimates.*

## Abstract

Fraudsters change tactics, and a model trained on old fraud quietly stops working. SentiNel combines a batch-trained champion, two online learners, drift detection on delayed labels, and a champion-challenger process that must approve every new batch model. We compare it with seven alternatives on simulated payment streams with known drift, over five seeds that were not used during development. After a sudden change in tactics, a frozen XGBoost model falls to a PR-AUC of 0.09, while SentiNel reaches 0.43 and costs 19% less in simulated money. The advantage is not universal. A plain online logistic regression ranks better under incremental drift, and under recurring drift SentiNel costs 7% *more* than the frozen model. An ablation shows that online learning brings most of the benefit, while drift-triggered retraining is no better than retraining on a schedule. The system runs at no cost: models execute in the visitor's browser through WebAssembly.

## 1. Introduction

Card fraud detection is a moving target with three difficulties: fraud is rare, its patterns change, and the truth about a payment arrives hours or days later. We ask:

> Can concept drift-aware online learning and controlled automated retraining reduce predictive performance degradation and expected financial losses under changing fraudulent transaction patterns?

Contributions:

1. A generator that produces genuine concept drift, by using legitimate lookalikes of every fraud pattern.
2. A hybrid of batch and online models, with confirmed drift events and guarded promotion.
3. An open benchmark with negative results included, reproducible in about 12 minutes on four CPU cores.
4. A free deployment in which the evaluated Python code itself runs in the browser.

## 2. Related work

Gama et al. (2014) survey concept drift and the prequential evaluation used here. ADWIN (Bifet and Gavaldà, 2007) keeps a window whose length adapts to change; the Page-Hinkley test goes back to Page (1954); KSWIN (Raab et al., 2020) compares windows with a Kolmogorov-Smirnov test. Hoeffding trees (Domingos and Hulten, 2000) learn from streams, and Adaptive Random Forests (Gomes et al., 2017) replace trees that drift.

For card fraud, Dal Pozzolo et al. (2018) argue for realistic evaluation with limited investigation capacity and delayed supervised samples. Dal Pozzolo et al. (2015) show how undersampling biases probabilities. Le Borgne et al. (2022) provide a reproducible handbook with a transaction simulator that inspired ours. XGBoost (Chen and Guestrin, 2016) and TreeSHAP (Lundberg et al., 2020) provide the batch model and its explanations, and River (Montiel et al., 2021) the online algorithms.

## 3. Problem formulation

At time *t* a transaction with features *x* arrives. The system returns a probability *p* and a decision: approve, review or block. The label *y* arrives after a random delay. The joint distribution P(x, y) may change at unknown times. We care about change in P(y given x), which makes a correct model wrong.

Simulated cost of a decision:

| Outcome | Cost |
| --- | --- |
| Fraud approved | 80% of the amount + $15 |
| Fraud reviewed | $4, and 10% of the approval cost, because analysts miss some |
| Legitimate payment reviewed | $4 |
| Legitimate payment blocked | $12 + 3% of the amount |

At most 3% of payments can be reviewed.

## 4. Methodology

**Features.** Twenty features describe amount, time, velocity, distance, device and merchant history, using earlier events only. A merchant's fraud rate uses labels that have arrived.

**Models.** The champion is XGBoost, tuned with 20 Optuna trials and calibrated on later data. An Adaptive Random Forest and a logistic regression learn from every label. They undersample legitimate payments and correct their scores for it. The three are blended in log-odds with weights from recent class-balanced loss, then calibrated.

**Drift.** Errors on frauds and on legitimate payments are monitored separately. A detector's alarm becomes an event only after a separate statistical test. See [drift detection](drift_detection.md).

**Retraining.** Confirmed drift starts up to four challengers as labels accumulate. Each must beat the champion on held-out data. See [retraining strategy](retraining_strategy.md).

**Thresholds** are re-optimised for cost every 1,000 labels, using past data only.

## 5. Architecture and deployment

One Python package runs in the browser (Pyodide), in a FastAPI service and in GitHub Actions. GitHub Pages serves the site. The optional API needs 262 MB of memory when idle and fits a free 512 MB instance. In a local test, the browser engine showed its first results after about 10 seconds with files served locally, and processed about 1,300 transactions per second. Details: [architecture](architecture.md), [free hosting](free_hosting_analysis.md).

## 6. Data and experimental design

Each run has 40,000 simulated payments with about 2% fraud. The first 30% is history; drift starts at 55%. Labels take 6 hours on average. Eight systems, seven scenarios and five held-out seeds give 280 runs, plus those for label delay, ablation and detectors. The complete protocol is in [experimental methodology](experimental_methodology.md), the data in the [dataset card](dataset_card.md).

## 7. Results

### 7.1 Ranking quality after drift

PR-AUC after the onset, mean ± standard deviation over five seeds:

<!-- table:pr_auc_all -->
| System | Sudden | Gradual | Incremental | Recurring |
| --- | ---: | ---: | ---: | ---: |
| E1 Static Logistic Regression | 0.088 ± 0.020 | 0.223 ± 0.029 | 0.142 ± 0.034 | 0.227 ± 0.048 |
| E2 Static Random Forest | 0.098 ± 0.015 | 0.237 ± 0.019 | 0.136 ± 0.015 | 0.250 ± 0.055 |
| E3 Static XGBoost | 0.093 ± 0.013 | 0.229 ± 0.023 | 0.127 ± 0.019 | 0.244 ± 0.051 |
| E4 Periodically retrained XGBoost | 0.305 ± 0.049 | 0.379 ± 0.025 | 0.252 ± 0.031 | 0.347 ± 0.032 |
| E5 Online Logistic Regression | 0.421 ± 0.041 | 0.435 ± 0.027 | 0.446 ± 0.031 | 0.401 ± 0.029 |
| E6 Hoeffding Tree | 0.153 ± 0.104 | 0.237 ± 0.025 | 0.157 ± 0.031 | 0.204 ± 0.068 |
| E7 Adaptive Random Forest | 0.342 ± 0.066 | 0.333 ± 0.058 | 0.339 ± 0.053 | 0.308 ± 0.041 |
| E8 Drift-aware hybrid SentiNel | 0.434 ± 0.038 | 0.444 ± 0.021 | 0.413 ± 0.042 | 0.402 ± 0.018 |
<!-- /table -->

![Rolling PR-AUC in four drift scenarios, seed 101](../reports/figures/recovery.png)

*Rolling PR-AUC, seed 101. The dotted line marks the hidden onset.*

All frozen models collapse. Those that keep learning recover, except for the Hoeffding tree. SentiNel leads under sudden and gradual drift, ties with online logistic regression under recurring drift and loses to it under incremental drift. The differences between these two are mostly within one standard deviation.

Recall at 1% false positives, over the whole evaluated stream:

<!-- table:recall_all -->
| System | Sudden | Gradual | Incremental | Recurring |
| --- | ---: | ---: | ---: | ---: |
| E1 Static Logistic Regression | 0.349 ± 0.050 | 0.461 ± 0.040 | 0.351 ± 0.019 | 0.463 ± 0.052 |
| E2 Static Random Forest | 0.382 ± 0.040 | 0.503 ± 0.021 | 0.371 ± 0.018 | 0.513 ± 0.038 |
| E3 Static XGBoost | 0.378 ± 0.043 | 0.490 ± 0.023 | 0.372 ± 0.013 | 0.498 ± 0.038 |
| E4 Periodically retrained XGBoost | 0.537 ± 0.042 | 0.590 ± 0.019 | 0.445 ± 0.025 | 0.582 ± 0.028 |
| E5 Online Logistic Regression | 0.540 ± 0.048 | 0.556 ± 0.015 | 0.516 ± 0.012 | 0.525 ± 0.024 |
| E6 Hoeffding Tree | 0.338 ± 0.073 | 0.419 ± 0.055 | 0.277 ± 0.080 | 0.380 ± 0.068 |
| E7 Adaptive Random Forest | 0.550 ± 0.044 | 0.521 ± 0.049 | 0.514 ± 0.036 | 0.522 ± 0.050 |
| E8 Drift-aware hybrid SentiNel | 0.642 ± 0.032 | 0.653 ± 0.029 | 0.589 ± 0.020 | 0.615 ± 0.027 |
<!-- /table -->

Here SentiNel leads in all four, because it also keeps the champion's quality before the change.

### 7.2 Simulated financial impact

<!-- table:cost -->
| Scenario | E3 Static XGBoost | E4 Periodically retrained XGBoost | E5 Online Logistic Regression | E7 Adaptive Random Forest | E8 Drift-aware hybrid SentiNel |
| --- | ---: | ---: | ---: | ---: | ---: |
| No drift | $10,960 | $10,802 | $13,836 | $12,047 | **$10,194** |
| Sudden | $15,370 | $13,010 | $16,161 | $14,796 | **$12,434** |
| Gradual | $14,214 | $12,542 | $16,230 | $14,504 | **$12,367** |
| Incremental | $19,057 | $16,607 | $17,576 | $16,382 | **$14,825** |
| Recurring | $13,889 | **$12,938** | $18,191 | $17,965 | $14,798 |
| Changing fraud rate | $31,927 | $20,212 | $24,624 | $23,400 | **$18,116** |
| Covariate only | $16,915 | $17,030 | $20,873 | $17,472 | **$14,716** |
<!-- /table -->

![Simulated cost by scenario](../reports/figures/cost.png)

Compared with the frozen XGBoost, SentiNel costs 19% less after sudden drift, 13% less with gradual and 22% less with incremental drift. **With recurring drift it costs 7% more**, and periodic retraining is the cheapest. Adapted thresholds and models are a disadvantage when the old pattern returns.

Online logistic regression is an instructive case: it ranks as well as SentiNel after drift, but costs more in every scenario. Good ranking without good probabilities and thresholds does not save money.

The largest reduction occurs when the fraud rate rises while patterns stay the same. The gain there comes from thresholds, not from ranking.

### 7.3 Detection and recovery of SentiNel

<!-- table:recovery -->
| Scenario | Onsets detected | Mean delay | False alarms / 10,000 | Runs recovered | Mean recovery | Challengers | Promoted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sudden | 5 of 5 | 2,012 | 0.50 | 5 of 5 | 5,752 | 10.8 | 2.4 |
| Gradual | 5 of 5 | 4,760 | 0.64 | 4 of 5 | 11,428 | 10.4 | 4.6 |
| Incremental | 5 of 5 | 4,106 | 0.50 | 4 of 5 | 10,835 | 11.0 | 5.0 |
| Recurring | 8 of 15 | 2,038 | 0.21 | 5 of 5 | 10,832 | 9.8 | 2.4 |
<!-- /table -->

Delays and recovery are in transactions; 4,000 is one day. Recovery means that rolling PR-AUC returns to 80% of its earlier mean. The gap between detection and recovery is the time needed to collect labels of the new pattern.

In runs without drift, rolling PR-AUC also dips below 80% at times, since each window holds only about 50 frauds. The recovery figures therefore include noise.

### 7.4 Label delay

PR-AUC after sudden drift:

<!-- table:delay -->
| Mean label delay | Static XGBoost | Periodically retrained XGBoost | Online Logistic Regression | Adaptive Random Forest | Drift-aware hybrid SentiNel |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 h | 0.094 | 0.363 | 0.467 | 0.351 | **0.488** |
| 24 h | 0.088 | 0.225 | **0.384** | 0.179 | 0.374 |
| 48 h | 0.086 | 0.143 | **0.340** | 0.143 | 0.300 |
<!-- /table -->

Late labels hurt every adaptive system. At two days, SentiNel keeps a clear lead over retraining, but plain online logistic regression is better. Faster investigation may be worth more than a better algorithm.

### 7.5 Detectors

<!-- table:detectors -->
| Detector | Sudden | Gradual | Incremental | Recurring | False alarms / 10,000 without drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| ADWIN | 5/5, 2,096 | 4/5, 6,626 | 5/5, 5,967 | 14/15, 2,697 | 0.00 |
| ADWIN + confirmation | 5/5, 2,096 | 3/5, 6,460 | 5/5, 6,042 | 6/15, 2,358 | 0.00 |
| Page-Hinkley | 5/5, 1,585 | 5/5, 4,008 | 5/5, 1,588 | 15/15, 1,139 | 1.00 |
| Page-Hinkley + confirmation | 5/5, 1,972 | 4/5, 5,635 | 5/5, 5,960 | 5/15, 1,916 | 0.00 |
| KSWIN | 5/5, 2,025 | 2/5, 5,916 | 0/5 | 14/15, 1,490 | 0.00 |
| KSWIN + confirmation | 5/5, 2,025 | 2/5, 5,916 | 0/5 | 5/15, 2,062 | 0.00 |
| SentiNel (all labelled signals) | 5/5, 1,978 | 5/5, 3,965 | 5/5, 4,483 | 11/15, 1,928 | 0.50 |
<!-- /table -->

Cells show onsets found and mean delay in transactions.

### 7.6 Real transactions

On the ULB dataset (chronological split, 107 test frauds):

<!-- table:ulb -->
| Model | PR-AUC | ROC-AUC | Recall at 0.1% FPR | Seconds |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.744 | 0.979 | 0.804 | 0.3 |
| Random Forest (undersampled training) | 0.815 | 0.979 | 0.822 | 4.2 |
| XGBoost | 0.811 | 0.981 | 0.813 | 3.7 |
| Online Logistic Regression | 0.782 | 0.955 | 0.776 | 0.9 |
| Adaptive Random Forest | 0.757 | 0.962 | 0.804 | 2.5 |
<!-- /table -->

This confirms that the implementations work on real data. It says nothing about adaptation, since ULB covers two days.

## 8. Ablation study

PR-AUC after drift / simulated cost:

<!-- table:ablation -->
| PR-AUC after drift / simulated cost | Sudden | Incremental | Recurring | No drift |
| --- | ---: | ---: | ---: | ---: |
| Complete system | 0.434 / $12,434 | 0.413 / $14,825 | 0.402 / $14,798 | 0.680 / $10,194 |
| No online learning | 0.300 / $13,483 | 0.260 / $17,075 | 0.268 / $15,513 | 0.664 / $11,087 |
| No drift detection (schedule only) | 0.423 / $12,340 | 0.421 / $14,452 | 0.413 / $14,386 | 0.677 / $9,974 |
| No retraining | 0.412 / $13,302 | 0.418 / $14,569 | 0.392 / $14,890 | 0.676 / $10,082 |
| No imbalance handling | 0.432 / $12,950 | 0.461 / $14,175 | 0.394 / $15,048 | 0.684 / $10,273 |
| Fixed thresholds | 0.434 / $13,345 | 0.413 / $15,353 | 0.402 / $14,130 | 0.680 / $9,751 |
| No calibration | 0.427 / $13,334 | 0.440 / $15,198 | 0.408 / $15,603 | 0.672 / $10,645 |
<!-- /table -->

![Ablation study](../reports/figures/ablation.png)

- **Online learning is essential.** Without it, PR-AUC after drift falls by about a third in all three drift scenarios.
- **Drift detection does not improve accuracy** over retraining on a schedule. Its value is explanation and earlier attention, not better numbers.
- **Retraining adds little** once online learners are present. It helps slightly after sudden drift.
- **Imbalance handling hurts** under incremental drift.
- **Adaptive thresholds are mixed**: they save money after sudden and incremental drift and lose it in recurring and stable streams.
- **Calibration** barely affects ranking and lowers cost in all four scenarios.

A simpler system, with a champion, an online logistic regression and calibrated thresholds, might be nearly as good. We keep the complete system because it makes the comparison possible.

## 9. Answer to the research question

**Partly yes.** Online learning clearly reduces degradation after concept drift, and expected cost falls under sudden, gradual and incremental drift. The controlled retraining process is safe, since it rejects most challengers, but contributes little by itself. Under recurring drift, adaptation increased cost.

## 10. Limitations

Simulated data, assumed unit costs, five seeds and no adversary who reacts. Small differences should not be interpreted. The complete list is in [limitations](limitations.md).

## 11. Reproducibility

Code, seeds, results and figures are in the repository. Tables in this report are generated from `reports/` by `experiments/report_tables.py`, and CI fails if they differ. Two complete runs of the main experiment gave identical metrics.

## References

1. Bifet, A., & Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. *SIAM International Conference on Data Mining*, 443–448. https://doi.org/10.1137/1.9781611972771.42
2. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*. https://doi.org/10.1145/2939672.2939785
3. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating probability with undersampling for unbalanced classification. *IEEE SSCI*, 159–166. https://doi.org/10.1109/SSCI.2015.33
4. Dal Pozzolo, A., et al. (2018). Credit card fraud detection: A realistic modeling and a novel learning strategy. *IEEE Transactions on Neural Networks and Learning Systems*. https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf
5. Domingos, P., & Hulten, G. (2000). Mining high-speed data streams. *KDD*, 71–80. https://doi.org/10.1145/347090.347107
6. Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., & Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 44. https://doi.org/10.1145/2523813
7. Gomes, H. M., et al. (2017). Adaptive random forests for evolving data stream classification. *Machine Learning*, 106(9–10), 1469–1495. https://doi.org/10.1007/s10994-017-5642-8
8. Le Borgne, Y.-A., Siblini, W., Lebichot, B., & Bontempi, G. (2022). *Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook*. Université Libre de Bruxelles. https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook
9. Lundberg, S. M., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9
10. Montiel, J., et al. (2021). River: Machine learning for streaming data in Python. *Journal of Machine Learning Research*, 22(110), 1–8. https://jmlr.org/papers/v22/20-1380.html
11. Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1–2), 100–115. https://doi.org/10.1093/biomet/41.1-2.100
12. Raab, C., Heusinger, M., & Schleif, F.-M. (2020). Reactive soft prototype computing for concept drift streams. *Neurocomputing*. https://arxiv.org/abs/2007.05432
