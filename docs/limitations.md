# Limitations

SentiNel is a research and portfolio prototype. It is not a certified banking transaction processor and must not make decisions about real people or money.

**Data**
- Drift results come from simulated payments. The generator's assumptions, such as unusually large amounts in early fraud, make detection easier than in reality.
- The real ULB dataset covers two days, has anonymised features and no known drift. It checks the models, not adaptation.
- IEEE-CIS and Sparkov were not used: they need a Kaggle account, and their terms limit redistribution.

**Results**
- Five seeds are enough to see large effects, not to separate systems that are close. No significance is claimed for small differences.
- SentiNel is not best everywhere. Online logistic regression ranks better under incremental drift. Under recurring drift, SentiNel costs more than a frozen model.
- Drift-triggered retraining was not clearly better than scheduled retraining.
- All amounts are simulated estimates based on assumed unit costs. No real loss has been prevented.

**Method**
- Drift can only be confirmed after enough verified frauds arrive. Short recurring phases are often missed.
- With labels two days late, adaptation loses much of its benefit.
- Analysts' reviews do not add extra labels in the benchmark, and fraudsters do not react to SentiNel.
- Explanations describe the model, not the cause of fraud. TreeSHAP covers the champion; the blend is explained by occlusion.

**Operation**
- The API is one process with one writer. It is not highly available.
- On a free plan the server sleeps when idle, and the first request takes about a minute.
- Rate limits are kept in memory and reset on restart.
- The in-browser engine needs WebAssembly and a download of about 30 MB.
- Retraining in CI uses simulated data, not labels from the API.
