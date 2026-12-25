"""API integration tests. Set SENTINEL_TEST_DATABASE_URL to run them against PostgreSQL."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text

from backend.app.config.settings import Settings
from backend.app.database import models as db
from backend.app.database.session import build_engine, purge
from backend.app.main import create_app
from sentinel.registry.registry import ModelRecord
from sentinel.simulation.generator import StreamConfig, generate_stream

KEY = "test-admin-key-0123456789abcdef"
ADMIN = {"X-API-Key": KEY}


@pytest.fixture
def settings(tmp_path):
    url = os.environ.get("SENTINEL_TEST_DATABASE_URL", f"sqlite:///{tmp_path}/t.db")
    if not url.startswith("sqlite"):
        engine = build_engine(Settings(database_url=url).sqlalchemy_url)
        with engine.begin() as c:
            c.execute(text("drop schema public cascade; create schema public"))
        db.Base.metadata.create_all(engine)
        engine.dispose()
    return Settings(database_url=url, admin_api_key=KEY, cors_origins="https://demo.example",
                    simulations_per_hour=100, predictions_per_minute=1000, requests_per_minute=10_000,
                    max_sessions=2, _env_file=None)  # fmt: skip


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def payloads(n=30, seed=1):
    s = generate_stream(StreamConfig(max(n, 200), seed=seed))
    for i in range(n):
        r = s.record(i)
        yield {**r, "timestamp": f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(r['timestamp']))}+00:00"}


def ingest(client, n=30):
    out = []
    for p in payloads(n):
        r = client.post("/api/v1/transactions", json=p, headers=ADMIN)
        assert r.status_code == 201, r.text
        out.append(r.json())
    return out


def test_operational_endpoints(client):
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready")
    assert ready.status_code == 200 and ready.json()["database"] == "ok"
    assert "sentinel_peak_memory_bytes" in client.get("/metrics").text
    paths = client.get("/openapi.json").json()["paths"]
    required = """transactions transactions/{transaction_id} transactions/{transaction_id}/feedback predict
    predict/batch predictions/{prediction_id} predictions/{prediction_id}/explanation drift/status drift/events
    drift/features drift/metrics models models/champion models/{version} models/retrain models/{version}/promote
    models/{version}/rollback simulation/start simulation/pause simulation/stop simulation/drift
    simulation/status analytics/overview analytics/performance analytics/financial-impact""".split()
    assert not [p for p in required if f"/api/v1/{p}" not in paths]


@pytest.mark.parametrize("method,path,body", [
    ("post", "/api/v1/transactions", next(payloads(1))),
    ("post", "/api/v1/transactions/x/feedback", {"label": 1}),
    ("post", "/api/v1/models/retrain", {"reason": "please"}),
    ("post", "/api/v1/models/x/promote", {"reason": "please"}),
    ("post", "/api/v1/models/x/rollback", {"reason": "please"}),
])  # fmt: skip
def test_administrative_operations_are_restricted(client, method, path, body):
    for headers in ({}, {"X-API-Key": "wrong"}):
        r = getattr(client, method)(path, json=body, headers=headers)
        assert r.status_code == 401 and r.json()["error"]["code"]


def test_no_admin_key_means_no_admin_access(settings):
    with TestClient(create_app(settings.model_copy(update={"admin_api_key": None}))) as c:
        r = c.post("/api/v1/models/retrain", json={"reason": "please"}, headers={"X-API-Key": ""})
        assert r.status_code == 401


def test_ingestion_prediction_and_explanation(client):
    first = ingest(client, 12)[0]
    page = client.get("/api/v1/transactions?limit=5&offset=5").json()
    assert page["total"] == 12 and len(page["items"]) == 5
    assert page["items"][0]["feedback"] == "pending"
    assert client.get(f"/api/v1/transactions/{first['transaction_id']}").json()["prediction"] == first
    assert client.get(f"/api/v1/predictions/{first['prediction_id']}").json() == first
    e = client.get(f"/api/v1/predictions/{first['prediction_id']}/explanation").json()
    assert e["champion"]["probability"] == pytest.approx(first["fraud_probability"], abs=1e-4)
    assert e["champion"]["method"] == "treeshap" and e["online"]["method"] == "occlusion"
    duplicate = client.post("/api/v1/transactions", json=next(payloads(1)), headers=ADMIN)
    assert duplicate.status_code == 409
    assert client.get("/api/v1/transactions/none").status_code == 404


def test_anonymous_prediction_is_isolated(client):
    production = client.app.state.production
    history = list(payloads(3))
    body = {"transaction": {**list(payloads(4))[3], "customer_id": "me"}, "history": history}
    before = (
        len(production.features._customers),
        production.online.n_seen,
        production.monitor.signals["score"].n,
    )
    r = client.post("/api/v1/predict", json=body)
    assert r.status_code == 200 and r.json()["transaction_id"].startswith("demo-")
    assert before == (
        len(production.features._customers),
        production.online.n_seen,
        production.monitor.signals["score"].n,
    )
    assert client.get("/api/v1/transactions").json()["total"] == 0
    batch = client.post("/api/v1/predict/batch", json={"items": [body, body]})
    assert [b["fraud_probability"] for b in batch.json()] == [r.json()["fraud_probability"]] * 2
    late = {**body, "history": [{**history[0], "timestamp": "2030-01-01T00:00:00Z"}]}
    assert client.post("/api/v1/predict", json=late).json()["error"]["code"] == "future_history"
    # Demo rows cannot be used to feed the shared model.
    path = f"/api/v1/transactions/{r.json()['transaction_id']}/feedback"
    assert client.post(path, json={"label": 1}, headers=ADMIN).status_code == 404


def test_validation_errors_are_structured(client):
    bad = {**next(payloads(1)), "amount": -1, "merchant_category": "casino", "extra": 1}
    r = client.post("/api/v1/predict", json={"transaction": bad})
    assert r.status_code == 422 and len(r.json()["error"]["details"]) == 3
    card = {**next(payloads(1)), "customer_id": "4242424242424242"}
    assert "payment card" in client.post("/api/v1/predict", json={"transaction": card}).text
    assert client.post("/api/v1/predict", content=b"x" * 300_000).status_code == 413


def test_feedback_is_idempotent_and_corrections_do_not_relearn(client):
    tx = ingest(client, 1)[0]["transaction_id"]
    online = client.app.state.production.online
    n = online.n_seen
    path = f"/api/v1/transactions/{tx}/feedback"
    send = lambda **b: client.post(path, json=b, headers=ADMIN)  # noqa: E731
    assert send(label=1).json()["outcome"] == "new" and online.n_seen == n + 1
    assert send(label=1).json()["outcome"] == "duplicate" and online.n_seen == n + 1
    assert send(label=0).status_code == 409
    corrected = send(label=0, kind="correction").json()
    assert corrected["outcome"] == "corrected" and not corrected["model_updated"] and online.n_seen == n + 1
    assert client.get(f"/api/v1/transactions/{tx}").json()["feedback"] == "legitimate"


def test_concurrent_duplicate_feedback_updates_once(client):
    tx = ingest(client, 1)[0]["transaction_id"]
    online = client.app.state.production.online
    n = online.n_seen
    with ThreadPoolExecutor(6) as ex:
        codes = list(ex.map(
            lambda _: client.post(f"/api/v1/transactions/{tx}/feedback", json={"label": 1}, headers=ADMIN).status_code,
            range(6),
        ))  # fmt: skip
    assert online.n_seen == n + 1, codes
    with client.app.state.factory() as s:
        assert s.scalar(select(func.count()).select_from(db.FraudFeedback)) == 1


def test_state_survives_a_restart(settings):
    with TestClient(create_app(settings)) as c:
        rows = ingest(c, 20)
        for r in rows:
            c.post(f"/api/v1/transactions/{r['transaction_id']}/feedback", json={"label": 0}, headers=ADMIN)
        a = c.app.state.production
        state = (a.online.version, a.online.predict_one([0.5] * 20))
        customer = next(iter(a.features._customers))
        history = (a.features._customers[customer].count, a.features._customers[customer].mean)
    with TestClient(create_app(settings)) as c:
        b = c.app.state.production
        assert b.restored_from.startswith("checkpoint")
        assert (b.online.version, b.online.predict_one([0.5] * 20)) == state
        assert (b.features._customers[customer].count, b.features._customers[customer].mean) == history
        assert c.get("/api/v1/transactions").json()["total"] == 20


def test_damaged_checkpoint_falls_back_to_the_previous_one(settings):
    with TestClient(create_app(settings)) as c, c.app.state.factory() as s, s.begin():
        good = s.scalar(select(db.ModelCheckpoint))
        s.add(db.ModelCheckpoint(model_version="bad", updates=1, checksum="0" * 64, payload=good.payload))
        keep = good.id
    with TestClient(create_app(settings)) as c:
        assert c.app.state.production.restored_from == f"checkpoint {keep}"


def _add_challenger(client):
    production = client.app.state.production
    with client.app.state.factory() as s, s.begin():
        current = s.get(db.ModelVersion, production.champion.version)
        record = ModelRecord("v-next", "xgboost", "challenger", current.artifact_uri, current.checksum,
                             "2027-01-01", current.dataset_version, current.feature_version)  # fmt: skip
        s.add(db.ModelVersion(**record.to_dict()))
        return current.version


def test_promotion_rollback_and_audit(client):
    first = _add_challenger(client)
    body = {"reason": "passed all checks"}
    assert client.post("/api/v1/models/v-next/rollback", json=body, headers=ADMIN).status_code == 409
    assert (
        client.post("/api/v1/models/v-next/promote", json=body, headers=ADMIN).json()["state"] == "champion"
    )
    assert (
        client.post(f"/api/v1/models/{first}/rollback", json=body, headers=ADMIN).json()["state"]
        == "champion"
    )
    assert client.get("/api/v1/models/champion").json()["version"] == first
    assert client.post("/api/v1/models/nope/promote", json=body, headers=ADMIN).status_code == 404
    actions = [d["action"] for d in client.get("/api/v1/models").json()["deployments"]]
    assert actions == ["rollback", "promote", "install"]
    with client.app.state.factory() as s:
        assert set(s.scalars(select(db.AuditLog.action))) == {"models.promote", "models.rollback"}


def test_tampered_artifact_is_never_installed(client):
    first = _add_challenger(client)
    with client.app.state.factory() as s, s.begin():
        s.get(db.ModelVersion, "v-next").checksum = "0" * 64
    r = client.post("/api/v1/models/v-next/promote", json={"reason": "try it"}, headers=ADMIN)
    assert r.status_code == 409
    assert client.get("/api/v1/models/champion").json()["version"] == first


def test_retraining_is_guarded(client):
    ask = lambda **b: client.post("/api/v1/models/retrain", json=b, headers=ADMIN).json()  # noqa: E731
    assert ask(trigger="drift", reason="confirmed drift")["status"] == "refused"
    assert ask(reason="manual check")["status"] == "recorded"
    again = ask(reason="too soon")
    assert again["status"] == "refused" and not again["checks"]["cooldown_passed"]


def _start(client, **kw):
    body = {"n_transactions": 3_000, "speed": 5_000, "seed": 3, **kw}
    r = client.post("/api/v1/simulation/start", json=body)
    assert r.status_code == 201, r.text
    return {"X-Session-Id": r.json()["session_id"], "X-Session-Token": r.json()["token"]}


def _wait(client, h, states=("finished",), timeout=40):
    end = time.time() + timeout
    while time.time() < end:
        r = client.get("/api/v1/simulation/status", headers=h).json()
        if r["state"] in states:
            return r
        time.sleep(0.05)
    raise AssertionError(r["state"])


def test_simulation_lifecycle(client):
    champion = client.app.state.production.champion.to_bytes()
    h = _start(client, scenario="none")
    _wait(client, h, ("running",))
    assert client.post("/api/v1/simulation/pause", headers=h).json()["state"] == "paused"
    at = client.post("/api/v1/simulation/drift", json={"scenario": "sudden"}, headers=h).json()["injected_at"]
    a = client.get("/api/v1/simulation/status", headers=h).json()["snapshot"]
    time.sleep(0.2)
    b = client.get("/api/v1/simulation/status", headers=h).json()
    assert a["processed"] == b["snapshot"]["processed"] == at and "truth" not in b
    client.post("/api/v1/simulation/pause?resume=true", headers=h)
    done = _wait(client, h)
    assert done["truth"]["onsets"] == [at] and done["truth"]["is_concept_drift"]
    index = done["snapshot"]["transactions"][0]["index"]
    assert client.get(f"/api/v1/simulation/explain/{index}", headers=h).json()["champion"]["contributions"]
    assert client.get("/api/v1/simulation/explain/1", headers=h).status_code == 404
    assert client.app.state.production.champion.to_bytes() == champion
    time.sleep(0.5)
    with client.app.state.factory() as s:
        assert s.scalar(select(db.SimulationRun.status)) == "finished"
        assert s.scalar(select(func.count()).select_from(db.Transaction)) == 0


def test_sessions_are_private_and_bounded(client):
    a, b = _start(client, speed=20), _start(client, speed=20)
    assert client.get("/api/v1/simulation/status").status_code == 404
    stolen = {**a, "X-Session-Token": b["X-Session-Token"]}
    assert client.get("/api/v1/simulation/status", headers=stolen).status_code == 404
    assert client.post("/api/v1/simulation/stop", headers=stolen).status_code == 404
    full = client.post("/api/v1/simulation/start", json={"n_transactions": 2_000})
    assert full.status_code == 503 and full.headers["retry-after"]
    assert client.post("/api/v1/simulation/start", json={"n_transactions": 10**7}).status_code == 422
    assert client.post("/api/v1/simulation/stop", headers=a).json()["state"] == "stopped"
    _start(client, speed=20)


def test_rate_limit_and_cors(settings):
    app = create_app(settings.model_copy(update={"predictions_per_minute": 2}))
    with TestClient(app) as c:
        body = {"transaction": next(payloads(1))}
        codes = [c.post("/api/v1/predict", json=body).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        ok = c.get("/health", headers={"Origin": "https://demo.example"})
        assert ok.headers["access-control-allow-origin"] == "https://demo.example"
        assert (
            "access-control-allow-origin"
            not in c.get("/health", headers={"Origin": "https://evil.example"}).headers
        )


def test_analytics_and_drift_endpoints(client):
    for r in ingest(client, 30):
        client.post(f"/api/v1/transactions/{r['transaction_id']}/feedback", json={"label": 0}, headers=ADMIN)
    o = client.get("/api/v1/analytics/overview").json()
    assert o["transactions"] == 30 == sum(o["decisions"].values())
    assert client.get("/api/v1/analytics/performance").json()["labels"] == 30
    assert "Simulated" in client.get("/api/v1/analytics/financial-impact").json()["disclaimer"]
    assert client.get("/api/v1/drift/status").json()["signals"]["false_alarm"]["observations"] == 30
    assert client.get("/api/v1/drift/events").json()["total"] == 0
    assert client.get("/api/v1/drift/features").json() == {"ready": False, "features": []}


def test_retention_policy(client, settings):
    ingest(client, 3)
    client.post("/api/v1/predict", json={"transaction": next(payloads(1))})
    with client.app.state.factory() as s, s.begin():
        s.execute(
            text("update transactions set created_at = '2020-01-01 00:00:00+00:00' where source='demo'")
        )
    with client.app.state.factory() as s, s.begin():
        assert purge(s, settings)["transactions"] == 1
    with client.app.state.factory() as s:
        assert s.scalar(select(func.count()).select_from(db.FraudPrediction)) == 3  # cascades
