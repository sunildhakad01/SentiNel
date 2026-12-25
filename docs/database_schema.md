# Database schema

PostgreSQL in production, SQLite for development. Models: `backend/app/database/models.py`. Migrations: `migrations/`, applied when the container starts. CI checks on both engines that migrations match the models and can be reversed.

```mermaid
erDiagram
  transactions ||--o{ fraud_alerts : "transaction_id"
  transactions ||--o{ fraud_feedback : "transaction_id"
  transactions ||--o{ fraud_predictions : "transaction_id"
  model_versions ||--o{ fraud_predictions : "model_version"
  model_versions ||--o{ model_deployments : "model_version"
  model_versions ||--o{ model_performance : "model_version"
  simulation_sessions ||--o{ simulation_runs : "session_id"
  retraining_jobs ||--o{ training_runs : "job_id"
  model_versions ||--o{ training_runs : "model_version"
  transactions ||--o{ transaction_features : "transaction_id"
  simulation_runs ||--o{ drift_events : "simulation_run_id"
  audit_logs {
    integer id PK
    string actor
    string action
    string target
    json details
    datetime created_at
  }
  drift_metrics {
    integer id PK
    datetime created_at
    string feature
    double psi
    double js
    double wasserstein
    double ks
    string level
  }
  model_checkpoints {
    integer id PK
    string model_version
    integer updates
    string checksum
    largebinary payload
    datetime created_at
  }
  model_versions {
    string version PK
    string kind
    string state
    string artifact_uri
    string checksum
    string trained_at
    string dataset_version
    string feature_version
    json hyperparameters
    json metrics
    json criteria
    json history
  }
  retraining_jobs {
    integer id PK
    string trigger
    string reason
    string status
    json checks
    string requested_by
    datetime created_at
  }
  simulation_sessions {
    string id PK
    string token_hash
    datetime created_at
    datetime expires_at
  }
  transactions {
    string id PK
    datetime occurred_at
    string customer_id
    string merchant_id
    string merchant_category
    double amount
    boolean is_online
    string device_id
    double lat
    double lon
    string source
    datetime created_at
  }
  users {
    integer id PK
    string name
    string role
    string api_key_hash
    datetime created_at
  }
  fraud_alerts {
    integer id PK
    string transaction_id FK
    string severity
    string status
    datetime created_at
  }
  fraud_feedback {
    integer id PK
    string transaction_id FK
    integer revision
    integer label
    string kind
    boolean learned
    datetime created_at
  }
  fraud_predictions {
    string id PK
    string transaction_id FK
    string model_version FK
    double probability
    double online_probability
    string online_version
    double risk_score
    string decision
    double review_threshold
    double block_threshold
    double latency_ms
    datetime created_at
  }
  model_deployments {
    integer id PK
    string model_version FK
    string action
    string reason
    string actor
    datetime created_at
  }
  model_performance {
    integer id PK
    datetime created_at
    string model_version FK
    integer labels
    integer frauds
    double pr_auc
    double recall
    double precision
    double total_cost
  }
  simulation_runs {
    integer id PK
    string session_id FK
    json config
    string status
    json summary
    datetime created_at
    datetime finished_at
  }
  training_runs {
    integer id PK
    integer job_id FK
    string model_version FK
    string dataset_version
    json metrics
    boolean accepted
    string reason
    datetime created_at
  }
  transaction_features {
    string transaction_id PK
    string feature_version
    json values
  }
  drift_events {
    integer id PK
    datetime detected_at
    string detector
    string signal
    string kind
    double magnitude
    string severity
    double reference_mean
    double current_mean
    integer reference_size
    integer current_size
    string model_version
    boolean labelled
    string action
    string status
    json details
    integer simulation_run_id FK
  }
```

## Rules enforced by the database

| Rule | How |
| --- | --- |
| Only one champion | Partial unique index on `model_versions.state` |
| The same feedback revision cannot be stored twice | Unique (`transaction_id`, `revision`) |
| Probabilities lie between 0 and 1; decisions and states are known values | Check constraints |
| Predictions, features, feedback and alerts disappear with their transaction | Cascading foreign keys |

## Retention

| Data | Kept for |
| --- | --- |
| Transactions with predictions, features, feedback and alerts | 30 days (`SENTINEL_RETENTION_DAYS`) |
| Demo transactions and expired simulation sessions | 24 hours |
| Drift metrics | 30 days |
| Drift events, audit log | 180 days |
| Online model checkpoints | Newest 3 |
| Model versions, training runs, deployments | Permanently |

A maintenance task applies this in the running API. With these limits, the prototype is meant to stay inside a 500 MB free database at low traffic; the size of a heavily used instance has not been measured.

## Security

Credentials are not stored: administrator keys and session tokens are kept as SHA-256 hashes. The database is only reached by the API, never by the browser. On Supabase, also disable the Data API or enable row-level security, because Supabase can expose the `public` schema through its own REST interface.
