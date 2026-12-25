# Notes for coding agents

SentiNel detects fraud in payment streams and adapts to concept drift. Write the name as **SentiNel**; the Python package is `sentinel`.

## Commands

| Task | Command |
| --- | --- |
| Python checks | `ruff check . && ruff format --check . && mypy && pytest` |
| API tests on PostgreSQL | `SENTINEL_TEST_DATABASE_URL=postgresql://… pytest tests/test_api.py` |
| Frontend assets (needed first) | `python scripts/build_frontend_assets.py` |
| Frontend checks | `cd frontend && npm test && npm run build` |
| End-to-end | build with `VITE_API_URL=http://localhost:8000`, then `npm run e2e` |
| Quick benchmark | `python -m experiments.benchmark --profile quick` |
| Tables in docs | `python -m experiments.report_tables` |
| Report PDF | `python scripts/build_report.py` |
| Database migration | `alembic revision --autogenerate -m "…"`, then `alembic check` |

## Invariants

- Score first, learn later. Nothing may see a label before its arrival time.
- `GroundTruth` is hidden from models, monitors and running sessions.
- `sentinel/` must run in Pyodide (32-bit integers, one thread, no scikit-learn or pandas in serving code).
- One API worker: the online learner is a single in-memory writer.
- Visitors never change shared state. Administrative endpoints depend on `Admin`.
- Numbers shown in docs or the interface come from data files or live runs, never from literals.
- Data drift is not concept drift. Keep event kinds separate.
- Benchmark seeds 101 to 105 are held out.

## Do not

Add paid services, keep-alive jobs, secrets in the frontend, or raw datasets. Do not skip failing tests.
