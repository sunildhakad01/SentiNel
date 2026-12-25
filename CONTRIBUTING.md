# Contributing

Bug reports, experiment ideas and pull requests are welcome.

## Set up

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[backend,research,dev]"
```

```bash
python scripts/build_frontend_assets.py && cd frontend && npm ci
```

## Before a pull request

```bash
ruff check . && ruff format --check . && mypy && pytest
```

```bash
cd frontend && npm test && npm run build
```

## Rules that protect the results

1. **No future information.** A feature, threshold or model may only use events that have already happened and labels that have already arrived.
2. **No hidden truth.** Only `sentinel/evaluation` and the end-of-run display may read drift onsets.
3. **Seeds 101 to 105 are for the benchmark.** Never tune on them.
4. **No typed-in results.** Commit the report file, then run `python -m experiments.report_tables`.
5. **Publish unfavourable results** as well.
6. **No real payment data or credentials** in code, tests or issues.

If you change `sentinel/`, keep it working in Pyodide: no threads, processes or packages beyond NumPy, SciPy, XGBoost and River in the modules the browser uses.

Commit messages follow `feat: …`, `fix: …`, `test: …`, `docs: …`, `ci: …`.
