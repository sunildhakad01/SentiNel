# Experimental methodology

## Research question

> Can concept drift-aware online learning and controlled automated retraining reduce predictive performance degradation and expected financial losses under changing fraudulent transaction patterns?

## Systems

| | System | Learns after deployment? |
| --- | --- | --- |
| E1 | Static logistic regression | No |
| E2 | Static random forest | No |
| E3 | Static XGBoost | No |
| E4 | XGBoost, retrained every 4,000 labels | On a schedule, without comparison |
| E5 | Online logistic regression | Every label |
| E6 | Hoeffding tree | Every label |
| E7 | Adaptive Random Forest | Every label |
| E8 | SentiNel hybrid | Every label, plus champion and challenger |

## Protocol

1. Each run is a stream of 40,000 simulated transactions with about 2% fraud. Five seeds (101 to 105) are used for the benchmark only; development used others.
2. The first 30% is historical data: every system starts from it, including tuning of thresholds. Drift starts at 55%.
3. The rest is scored in order. Labels arrive after a random delay (6 hours on average).
4. All systems get identical features, labels and arrival times. They differ only in how they learn.
5. Drift onsets are used for scoring detection and recovery afterwards. No system can read them.

`experiments/benchmark.py` implements this. The `quick` profile takes about a minute and a half on four cores and is meant for checking changes. The `research` profile produced the published numbers.

## Scenarios

| Scenario | What happens |
| --- | --- |
| None | Control |
| Sudden | Fraud switches from cloned cards to account testing |
| Gradual | Both patterns coexist while the new one takes over |
| Incremental | One pattern morphs into the other |
| Recurring | The patterns alternate |
| Changing fraud rate | More fraud, same pattern |
| Covariate only | Legitimate behaviour changes, fraud does not |

Legitimate *lookalikes* of every fraud pattern occur at a constant rate. When fraud moves to a new pattern, the same kind of transaction turns from mostly legitimate to mostly fraudulent. That makes it genuine concept drift, not added noise.

## Metrics

- **Ranking:** PR-AUC (main metric), ROC-AUC, recall at 1% false positives, precision at 2% capacity.
- **Decisions:** precision, recall, F1, MCC, balanced accuracy.
- **Probabilities:** Brier score, expected calibration error.
- **Drift:** detected and missed onsets, delay, false alarms per 10,000 transactions.
- **Recovery:** transactions until rolling PR-AUC is back at 80% of its earlier mean.
- **Money (simulated):** 80% of a missed fraud plus a $15 fee; $12 plus 3% of the amount per wrong decline; $4 per review; analysts catch 90% of reviewed fraud and can review 3% of traffic.
- **Operations:** scoring time, training time, memory.

## Safeguards against misleading results

- Features use earlier events only. Tests confirm that later transactions and undelivered labels cannot change them.
- Resampling, scaling and calibration are fitted on training data only.
- The batch champion is chosen on one period and reported on a later one.
- Results that contradict the expected outcome are published, including those where SentiNel loses.

## Reproduce

```bash
pip install -e ".[research]"
```

```bash
python -m experiments.benchmark --profile quick
```

```bash
python -m experiments.benchmark --profile research
```

Metrics are deterministic: a second complete run of the main experiment gave identical values, apart from timings.
