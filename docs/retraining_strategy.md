# Retraining strategy

Retraining is a contest. A new model replaces the champion only if it is better on data that neither has seen.

## Inside a running stream

| Step | Rule | Default |
| --- | --- | --- |
| Trigger | Confirmed concept drift or verified degradation. Further attempts follow as labels accumulate. | after 0, 1,000, 2,500 and 5,000 labels |
| Guards | Minimum labels and frauds; cooldown between attempts | 1,500 labels, 40 frauds, 800 labels |
| Data | Newest labelled transactions, recent ones weighted more after drift | 12,000; half-life 1,500 |
| Holdout | Newest part containing 30 frauds, never trained on | 10 to 30% of the window |
| Comparison | All criteria must pass | see below |
| Result | Promote and reset the monitors, or reject and keep the champion | |

A challenger is promoted only if

1. the holdout contains at least 12 frauds,
2. its PR-AUC is at least 0.02 higher, and
3. its simulated cost is at most 1.05 times the champion's.

Most challengers fail. In the sudden-drift benchmark, 10.8 were trained per run on average and 2.4 promoted.

## Shared champion

The published model is retrained by `retrain.yml` in GitHub Actions, never by the API process and never by visitors.

```mermaid
flowchart TD
  a["Administrator: POST /models/retrain<br/>or manual workflow start"] --> b{"Cooldown passed?<br/>Enough labels?"}
  b -- no --> x["Refused, reasons stored"]
  b -- yes --> c["GitHub Actions: tune, train, calibrate"]
  c --> d{"Beats champion on<br/>the test period?"}
  d -- no --> y["Rejected; report kept as artifact"]
  d -- yes --> e["Branch model/&lt;version&gt;"]
  e --> f["A person reviews and merges"]
  f --> g["Site and API deploy"]
```

The final step is manual on purpose: an automated workflow should not be able to change the production model by itself. Previous versions stay in the registry, and an administrator can roll back with one request.

**Limitation.** The workflow trains on newly simulated data, not on labels in the API's database. Exporting transactions from a public service into CI would need a privacy review that a prototype cannot offer.

## Does drift-triggered retraining help?

Less than expected. See the [ablation study](technical_report.md#8-ablation-study): removing online learning costs far more than removing retraining, and retraining on a schedule was about as good as retraining on drift.
