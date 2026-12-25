# API reference

The running API documents itself at `/docs` (interactive) and `/openapi.json`. This page is an overview. Business endpoints start with `/api/v1`.

## Access

| Who | Header | Can do |
| --- | --- | --- |
| Anyone | – | Read shared results, score isolated transactions, run private simulations |
| Session owner | `X-Session-Id`, `X-Session-Token` | Control their own simulation |
| Administrator | `X-API-Key` | Ingest, label, retrain, promote, roll back |

## Endpoints

| Method and path | Purpose | Access |
| --- | --- | --- |
| `GET /health` | Process is alive | Anyone |
| `GET /ready` | Database and models are usable (503 if not) | Anyone |
| `GET /metrics` | Prometheus metrics | Anyone |
| `POST /transactions` | Ingest and score in the shared stream | Administrator |
| `GET /transactions`, `/transactions/{id}` | List with filters, or one | Anyone |
| `POST /transactions/{id}/feedback` | Record the verified label | Administrator |
| `POST /predict` | Score one transaction without storing it in the shared stream | Anyone |
| `POST /predict/batch` | Up to 100 transactions | Anyone |
| `GET /predictions/{id}`, `/predictions/{id}/explanation` | Prediction and TreeSHAP values | Anyone |
| `GET /drift/status`, `/events`, `/features`, `/metrics` | Drift in the shared stream | Anyone |
| `GET /models`, `/models/champion`, `/models/{version}` | Registry, training runs, deployments | Anyone |
| `POST /models/retrain` | Request retraining in GitHub Actions | Administrator |
| `POST /models/{version}/promote`, `/rollback` | Change the champion | Administrator |
| `POST /simulation/start` | Start a private simulation; returns id and token | Anyone |
| `GET /simulation/status?since=N` | Progress and new results | Session owner |
| `POST /simulation/pause`, `/stop`, `/drift` | Pause or resume, stop, inject drift | Session owner |
| `GET /simulation/features`, `/simulation/explain/{index}` | Feature distributions, explanation | Session owner |
| `GET /analytics/overview`, `/performance`, `/financial-impact` | Aggregates; amounts are simulated estimates | Anyone |

## Example

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"transaction": {"transaction_id": "t-1", "timestamp": "2026-01-05T02:14:00Z", "customer_id": "C1", "merchant_id": "M1", "merchant_category": "electronics", "amount": 940, "device_id": "D9"}}'
```

`history` can hold up to 50 earlier transactions of the customer. Without it, behavioural features fall back to neutral values.

## Errors

Every error has the same shape:

```json
{"error": {"code": "rate_limited", "message": "Too many requests. Retry in 12 s.", "details": null}}
```

| Status | Meaning |
| --- | --- |
| 401, 403 | Missing or invalid credentials |
| 404 | Not found |
| 409 | Conflict, for example a transaction id that already exists |
| 411, 413 | Missing length, or body over 256 KB |
| 422 | Invalid input, listed by field |
| 429 | Rate limit; see `Retry-After` |
| 503 | Not ready, or no free simulation slot |

## Limits

Per address: 240 requests a minute, 60 predictions a minute, 12 simulations an hour. At most 3 simulations run at once, and an abandoned one ends after 15 minutes.
