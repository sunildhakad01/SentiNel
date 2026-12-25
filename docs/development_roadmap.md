# Development roadmap

## Implementation tracker

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Hosting and technology research | Done |
| 2 | Generator, features, exploratory analysis | Done |
| 3 | Batch models, calibration, thresholds, cost | Done |
| 4 | Online learning, drift detection, delayed labels | Done |
| 5 | Champion and challenger, registry, rollback | Done |
| 6 | Benchmark, ablations, real-data check | Done |
| 7 | API, database, checkpoints, security | Done |
| 8 | Dashboard with in-browser engine | Done |
| 9 | CI, security scans, deployment workflows | Done |
| 10 | Documentation and technical report | Done |
| 11 | Public website | Needs repository settings, see [deployment guide](deployment_guide.md) |
| 12 | Public API and database | Needs the owner's Render and database accounts |

## Next

1. **Cheaper recovery for recurring drift.** Keep former champions and bring one back when its old pattern returns.
2. **Better threshold control.** Adaptive thresholds helped after sudden and incremental drift but cost money in stable and recurring streams.
3. **Fewer labels.** Choose which transactions analysts should verify, to shorten detection delay.
4. **More real data.** An adapter for IEEE-CIS for users who accept its terms.
5. **Stronger statistics.** More seeds and paired tests for systems that are close.
6. **Adversarial behaviour.** Fraudsters who react to being blocked.
