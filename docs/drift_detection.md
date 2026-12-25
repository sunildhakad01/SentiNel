# Drift detection

## Four things that are often confused

| Kind | What changes | Needs labels? | Does it prove the model is worse? |
| --- | --- | --- | --- |
| Covariate drift | Inputs, P(x) | No | No |
| Prediction drift | Distribution of scores | No | No |
| Prior probability drift | Share of fraud, P(y) | Yes | No, but thresholds and calibration may need adjusting |
| Concept drift | Meaning of the inputs, P(y given x) | Yes | Usually the cause when it is |

SentiNel also reports *verified performance degradation* as its own category, because it is a measured effect rather than an explanation.

## Two pipelines

**Unlabelled**: available at once. Watches the score and five features. Raises covariate or prediction drift, which are recorded for people and never start retraining.

**Labelled**: available after investigation. Watches four signals:

| Signal | Meaning | Reference / current window |
| --- | --- | --- |
| `fraud_miss` | Verified frauds that were not flagged | 80 / 25 frauds |
| `false_alarm` | Legitimate payments that were flagged | 4,000 / 2,000 |
| `fraud_rate` | Share of verified fraud | 6,000 / 4,000 |
| `pr_auc` | Rolling PR-AUC over 2,500 labels | value at model start |

Monitoring the error on frauds separately matters. With 2% fraud, overall error hardly moves even if every new fraud is missed.

## From alarm to event

1. **Detectors** watch each signal: ADWIN and Page-Hinkley everywhere, and KSWIN on the score.
2. **Confirmation.** An alarm stays pending for one window. It becomes an event only if a Welch z-test between reference and current window passes (z of at least 4 at default sensitivity) and the change exceeds a minimum size.
3. **Degradation** follows a separate rule: a relative drop of at least 20% in rolling PR-AUC, supported by a bootstrap bound.
4. **Severity** follows the z-score (5 medium, 7 high, 10 critical).
5. Only suspected concept drift and verified degradation can request retraining.

Windows over all traffic cover about a day. During development, shorter ones mistook the daily cycle for drift.

## Measured behaviour

Onsets found within 8,000 transactions and mean delay in transactions, over five held-out seeds, watching the frozen model:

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

What this shows:

- Sudden drift is found every time by every detector.
- Page-Hinkley reacts fastest and raises the most false alarms. Confirmation removes most of them.
- **Confirmation has a price.** With recurring drift, phases are too short to collect enough verified frauds, and the confirmed detectors miss most onsets. Combining all labelled signals finds more, but still not all.

## No information leaks to the detectors

Onsets are stored in `GroundTruth`, which only the evaluation code reads. The live session shows onsets in its final summary, after the last transaction.

## Evidently

`experiments/drift_report.py` produces Evidently reports on data drift, prediction drift, data quality and performance. It runs in the benchmark workflow, not in the API, whose memory is too small. In the example run with sudden concept drift, 7 of 19 monitored columns shifted. That is below Evidently's default share of one half, so it reports no dataset drift, while recall in the same window is only 25%. Input monitoring alone would have missed the problem.
