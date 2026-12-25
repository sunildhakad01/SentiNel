# Architecture

SentiNel is one Python package, `sentinel`, that runs unchanged in three places: in the visitor's browser, in the API server, and in GitHub Actions.

```mermaid
flowchart LR
  subgraph browser["Visitor's browser"]
    ui["React dashboard"] <--> worker["Web Worker<br/>Pyodide + sentinel"]
  end
  subgraph pages["GitHub Pages"]
    site["Static site, engine bundle,<br/>benchmark results"]
  end
  subgraph render["Render free web service (optional)"]
    api["FastAPI<br/>one worker"] --> svc["sentinel"]
  end
  subgraph gha["GitHub Actions"]
    ci["CI"]
    train["Training, benchmark,<br/>champion vs. challenger"]
  end
  db[("PostgreSQL<br/>Supabase or Neon")]
  site --> ui
  ui -. "if VITE_API_URL is set" .-> api
  api <--> db
  api -. "administrator asks for retraining" .-> train
  train -- "approved model on a review branch" --> repo[("Repository<br/>artifacts/champion")]
  repo --> api
  repo --> site
```

## Why the engine runs in the browser

The public demo has to keep working at no cost. No free host found during research offers an always-on Python process (see [free hosting](free_hosting_analysis.md)). Running the real models in WebAssembly avoids that:

- No server to sleep, overload or pay for. Each visitor uses their own device.
- Sessions are private by construction. One visitor cannot affect another.
- It is the same code that the tests and benchmark exercise, not a JavaScript imitation.

The price is a first download of about 30 MB from a CDN, and a start-up time of several seconds. The API is optional and adds persistence, the shared model stream and administration.

## Life of a transaction

```mermaid
sequenceDiagram
  participant S as Stream
  participant F as Feature engine
  participant M as Champion + online models
  participant P as Decision policy
  participant D as Drift monitor
  participant L as Label scheduler
  participant R as Retraining
  S->>F: transaction (no label)
  F->>M: 20 point-in-time features
  M->>P: blended, calibrated probability
  P-->>S: approve, review or block
  M->>D: score and features (no label)
  Note over L: hours later
  L->>M: verified label: online models learn
  L->>D: label: error signals
  D->>R: confirmed concept drift or degradation
  R->>R: train challenger, compare on held-out labels
  R-->>M: promote only if all criteria pass
```

The order is strict: a transaction is scored before its label can be seen by anything. This is *prequential* (test-then-train) evaluation.

## Modules

| Path | Responsibility |
| --- | --- |
| `sentinel/simulation` | Payment generator with controlled drift; live session used by browser and API |
| `sentinel/features` | Streaming features from past events only, in bounded memory |
| `sentinel/models` | XGBoost, baselines, River models, calibration |
| `sentinel/inference` | Learning strategies, including the SentiNel hybrid |
| `sentinel/drift` | Detectors, confirmation, event classification |
| `sentinel/feedback` | Delayed, corrected and duplicate labels |
| `sentinel/retraining`, `sentinel/registry` | Challengers, promotion rules, versions, rollback |
| `sentinel/risk` | Risk score, thresholds, simulated cost |
| `sentinel/evaluation` | Metrics; the only code that may read hidden drift onsets |
| `sentinel/explainability` | TreeSHAP for the champion, occlusion for the blend |
| `backend/app` | API, database, administration |
| `frontend` | Site, dashboard, browser engine |
| `experiments` | Benchmark, real-data check, exploratory analysis, figures |

## The hybrid model

Three members score every transaction: the XGBoost champion, an Adaptive Random Forest and an online logistic regression. Their log-odds are averaged with weights from recent class-balanced log loss, so whichever member copes best with the current pattern gains influence. Each keeps at least 3% before normalisation, which lets it recover. Platt scaling then turns the blend into a probability, and two thresholds are re-tuned every 1,000 labels on past data only.

This blend decides in simulations and in the benchmark. In the API's shared stream, **the reviewed champion decides alone** and an online forest runs beside it as a shadow score. Administrators can compare the two, but unreviewed online learning never changes a decision there.

## State and concurrency

- The API runs **one worker on purpose**. The online learner is a single writer in memory, guarded by a lock. More workers would hold diverging models.
- Free hosts discard their disk, so online state is checkpointed to the database every 200 updates and on shutdown, with a SHA-256 checksum that is verified on restore.
- Predictions are written with their model version, features and thresholds. A repeated label never trains a model twice; a unique database constraint enforces this under concurrency.
- Simulations have their own generator, features and models. They never touch the shared model.

## When something fails

| Failure | Behaviour |
| --- | --- |
| API not configured, asleep or down | The site works; System Health says so; simulations use the browser |
| Browser cannot load the engine | An explanation is shown; recorded results and documentation remain available |
| Database unavailable | `/ready` returns 503; `/health` still reports that the process is alive |
| Corrupt model artifact | Checksum mismatch; the model is refused |
| Challenger worse than champion | Rejected, with reasons recorded |

SentiNel never replaces a missing prediction with an invented one.
