# Research and technical analysis

What was compared, what was chosen, and why.

## Background

- **Concept drift.** Gama et al. (2014) distinguish changes in the inputs from changes in the relation between inputs and target, and describe sudden, gradual, incremental and recurring drift. SentiNel uses these categories.
- **Fraud detection in practice.** Dal Pozzolo et al. (2018) stress that alerts are limited by investigators' capacity and that most labels arrive late. SentiNel models both.
- **Undersampling** distorts probabilities (Dal Pozzolo et al., 2015), so scores are corrected before use.

Full references are in the [technical report](technical_report.md#references).

## Online learning

| Option | Strength | Weakness | Decision |
| --- | --- | --- | --- |
| Hoeffding tree | Small and fast | Weak with rare classes; no response to drift | Benchmark only |
| Adaptive Random Forest | Replaces trees when they drift | Slowest learner | Used in the blend |
| Online logistic regression | Fastest recovery | Linear boundary; poor calibration by itself | Used in the blend |
| Batch model only | Best in stable periods | Collapses after drift | Champion in the blend |

River was chosen for its maintained implementations of both learners and detectors, and because its wheel runs in Pyodide.

## Drift detectors

| Detector | Principle | Strength | Weakness | Decision |
| --- | --- | --- | --- | --- |
| ADWIN | Adaptive window with statistical bounds | Few false alarms | Slower with few samples | Used |
| Page-Hinkley | Cumulative deviation from the mean | Fast | Most false alarms | Used with confirmation |
| KSWIN | Kolmogorov-Smirnov test on windows | Sees changes in shape | Costly; useless on 0/1 signals with few samples | Score only |
| DDM, EDDM | Overall error rate | Simple | Dominated by the majority class at 2% fraud | Not used |

Measurements are in [drift detection](drift_detection.md).

## Batch model

XGBoost, random forest and logistic regression are close on simulated data (see [model cards](model_cards.md)). XGBoost was selected for its ranking on the selection period, a 300 KB file, predictions in 0.2 ms and exact TreeSHAP. Deep learning was not tried: too heavy for the free targets, with 20 tabular features.

## Class imbalance

Class weighting, undersampling and SMOTE were compared. None beat a tuned, weighted XGBoost on PR-AUC, and SMOTE lowered the random forest's score. In the ablation, removing imbalance handling even helped under incremental drift.

## Application stack

| Part | Choice | Alternatives and reason |
| --- | --- | --- |
| API | FastAPI | Typed validation and OpenAPI included |
| Database | PostgreSQL through SQLAlchemy | SQLite for development; same models and migrations |
| Frontend | React, TypeScript, Vite, Tailwind | Static output for GitHub Pages |
| Charts | ECharts | Handles streams of points; loaded only when needed |
| Browser Python | Pyodide | The only way to run the real models without a server |
| Live updates | Polling | WebSockets add reconnect logic and do not survive a sleeping host |
| Experiment tracking | MLflow in local files | A hosted tracking server is not free |
| Data reports | Evidently in CI | Too heavy for a 512 MB API |
| Tuning | Optuna, bounded | 20 trials take seconds |

## Findings that changed the design

1. Hugging Face no longer offers free Docker Spaces. The engine moved into the browser.
2. Overall error is a poor drift signal at 2% fraud. Errors on frauds and on legitimate payments are watched separately.
3. Windows shorter than a day report the daily rhythm as drift.
4. A plain log loss favours overconfident online models. The blend uses a class-balanced loss.
5. Right after drift, there is too little new data for a good challenger. Attempts are repeated as labels arrive.
