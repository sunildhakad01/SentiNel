<div align="center">

# SentiNel

**Fraud evolves. Intelligence adapts.**

A self-adaptive financial fraud intelligence platform with online machine learning, concept drift detection, controlled retraining and explainable risk scores.

[![CI](https://github.com/sunildhakad01/SentiNel/actions/workflows/ci.yml/badge.svg)](https://github.com/sunildhakad01/SentiNel/actions/workflows/ci.yml)
[![Security](https://github.com/sunildhakad01/SentiNel/actions/workflows/security.yml/badge.svg)](https://github.com/sunildhakad01/SentiNel/actions/workflows/security.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-14B8A6.svg)](LICENSE)

[Live demo](https://sunildhakad01.github.io/SentiNel/) · [Technical report](docs/technical_report.md) ([PDF](reports/SentiNel_technical_report.pdf)) · [Architecture](docs/architecture.md) · [API reference](docs/api_reference.md)

![SentiNel detects a change in fraud tactics and partly recovers while a frozen model degrades](docs/media/demo.gif)

</div>

*Recorded from the running application at twice its normal speed: fraud tactics change, both models degrade, SentiNel confirms the drift, tests new models and wins back part of the lost quality. The frozen model does not. ([MP4](docs/media/demo.mp4))*

> **Status:** the live demo address works once GitHub Pages is switched on for this repository ([one setting](docs/deployment_guide.md#1-website)). The hosted API is optional and not deployed yet.

> SentiNel is a research and portfolio prototype, not a certified banking transaction processor. Drift results use simulated payments, and all amounts are simulated estimates.

## The question

> Can concept drift-aware online learning and controlled automated retraining reduce predictive performance degradation and expected financial losses under changing fraudulent transaction patterns?

**Partly yes.** Learning from verified labels as they arrive recovers most of the lost quality and usually lowers simulated cost. Retraining alone does less than expected, and one kind of drift makes adaptation *more* expensive.

PR-AUC after the change, mean of five held-out seeds:

<!-- table:pr_auc_post -->
| Scenario | E3 Static XGBoost | E4 Periodically retrained XGBoost | E5 Online Logistic Regression | E7 Adaptive Random Forest | E8 Drift-aware hybrid SentiNel |
| --- | ---: | ---: | ---: | ---: | ---: |
| No drift | 0.669 | 0.671 | 0.650 | 0.642 | **0.680** |
| Sudden | 0.093 | 0.305 | 0.421 | 0.342 | **0.434** |
| Gradual | 0.229 | 0.379 | 0.435 | 0.333 | **0.444** |
| Incremental | 0.127 | 0.252 | **0.446** | 0.339 | 0.413 |
| Recurring | 0.244 | 0.347 | 0.401 | 0.308 | **0.402** |
| Changing fraud rate | **0.857** | 0.848 | 0.854 | 0.827 | 0.856 |
| Covariate only | 0.662 | 0.676 | 0.645 | 0.660 | **0.679** |
<!-- /table -->

Simulated cost:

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

![Rolling PR-AUC in four drift scenarios](reports/figures/recovery.png)

What the numbers say, including the inconvenient parts:

- After sudden drift, the frozen model falls to 0.09. SentiNel reaches 0.43 at 19% lower simulated cost.
- Plain online logistic regression ranks better under incremental drift, but it is more expensive in every scenario.
- With recurring drift, SentiNel costs 7% more than the frozen model.
- Online learning brings most of the benefit. Retraining on a schedule did as well as retraining on detected drift.

The [technical report](docs/technical_report.md) has standard deviations, ablations, label delays and detector comparisons.

## What it does

- **Runs real models in your browser.** Python, XGBoost and River run through WebAssembly. No server is needed, and no simulation data leaves the device.
- **Compares two systems live.** A frozen model and SentiNel score the same payments.
- **Keeps drift types apart.** Changed inputs, changed fraud rate, changed fraud behaviour and measured degradation are different events, each confirmed by a second test.
- **Respects time.** Every payment is scored before its label exists, and labels arrive hours late.
- **Makes models compete.** A challenger must beat the champion on unseen data, or it is rejected with reasons.
- **Explains decisions** with TreeSHAP and prices them with a transparent cost model.

| | |
| --- | --- |
| ![Command Centre](docs/media/command-centre.png) | ![Explanation of one payment](docs/media/explanation.png) |
| **Command Centre**: quality, cost and drift as they happen | **Explanation**: why one payment was blocked |
| ![Drift Observatory](docs/media/drift-observatory.png) | ![Retraining Centre](docs/media/retraining-centre.png) |
| **Drift Observatory**: detectors, events and distributions | **Retraining Centre**: every contest and its outcome |
| ![Simulation Lab](docs/media/simulation-lab.png) | ![Experiment Analytics](docs/media/experiment-analytics.png) |
| **Simulation Lab**: design your own attack | **Experiment Analytics**: the recorded benchmark |

## How it works

```mermaid
flowchart LR
  tx["Payment"] --> f["Point-in-time<br/>features"]
  f --> c["Champion<br/>XGBoost"]
  f --> o["Online forest and<br/>logistic regression"]
  c --> b["Weighted blend,<br/>calibration"]
  o --> b
  b --> d["Approve, review<br/>or block"]
  d -. "hours later" .-> l["Verified label"]
  l --> o
  l --> m["Drift detectors +<br/>confirmation"]
  m --> r["Train challenger"]
  r --> j{"Better on<br/>unseen data?"}
  j -- yes --> c
  j -- no --> x["Rejected"]
```

| Layer | Technology |
| --- | --- |
| Machine learning | Python 3.13, XGBoost, River, scikit-learn, Optuna, SHAP, Evidently, MLflow |
| Browser engine | Pyodide (WebAssembly) in a Web Worker |
| Frontend | React, TypeScript, Vite, Tailwind CSS, ECharts |
| API | FastAPI, SQLAlchemy, Alembic, PostgreSQL |
| Operations | GitHub Actions, GitHub Pages, Docker, Render (optional) |

Data: a [simulator with controlled drift](docs/dataset_card.md), and the real, anonymised ULB credit card dataset as a check on the models.

## Run it

You need Python 3.13 and Node.js 22.

```bash
git clone https://github.com/sunildhakad01/SentiNel.git && cd SentiNel
```

```bash
python scripts/build_frontend_assets.py && cd frontend && npm ci && npm run dev
```

That is the complete demo. For the API:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[backend,research,dev]"
```

```bash
uvicorn backend.app.main:app --reload
```

API documentation is then at http://localhost:8000/docs. Hosting: [deployment guide](docs/deployment_guide.md).

## Reproduce the results

```bash
python -m experiments.benchmark --profile quick
```

```bash
python -m experiments.benchmark --profile research
```

The first takes about a minute and a half on four cores, the second about 12 minutes. Metrics are deterministic. The tables above are generated from [`reports/benchmark/research.json`](reports/benchmark/research.json), and CI fails if they differ.

## Tests

```bash
pytest
```

```bash
cd frontend && npm test && npm run build
```

CI also runs the API tests on PostgreSQL, end-to-end tests in a real browser with accessibility checks, and the container within 512 MB of memory.

## Structure

```text
sentinel/      models, features, drift, retraining, simulation: the core package
backend/       FastAPI service and database models
frontend/      site, dashboard and browser engine
experiments/   benchmark, real-data check, exploratory analysis, figures
artifacts/     published champion with checksum
reports/       recorded results and figures
notebooks/     exploratory analysis
docs/          documentation and technical report
```

## Documentation

| | |
| --- | --- |
| Research | [Technical report](docs/technical_report.md) · [Method](docs/experimental_methodology.md) · [Technical analysis](docs/research_and_technical_analysis.md) · [Limitations](docs/limitations.md) |
| Models and data | [Model cards](docs/model_cards.md) · [Dataset card](docs/dataset_card.md) · [Drift detection](docs/drift_detection.md) · [Retraining](docs/retraining_strategy.md) · [Notebook](notebooks/01_eda.ipynb) |
| Engineering | [Architecture](docs/architecture.md) · [API](docs/api_reference.md) · [Database](docs/database_schema.md) · [Security and privacy](docs/security_and_privacy.md) |
| Operations | [Deployment](docs/deployment_guide.md) · [Free hosting](docs/free_hosting_analysis.md) · [Roadmap](docs/development_roadmap.md) |

## Security

Visitors cannot change shared models, delete records or start training. There are no fields for card numbers. Please report vulnerabilities [privately](SECURITY.md).

## Contributing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md). Released under the [MIT licence](LICENSE). The ULB dataset is not included and has its own licence.
