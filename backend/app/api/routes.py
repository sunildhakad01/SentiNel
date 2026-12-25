"""HTTP endpoints. Handlers stay thin: rules live in the services and in ``sentinel``."""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Depends, Header, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database import models as db
from backend.app.database.session import SqlStore
from backend.app.schemas import api as s
from backend.app.security.guards import ApiError, authenticate, client_ip
from backend.app.services.production import ProductionService, as_utc
from backend.app.services.retraining import request_retraining
from backend.app.services.simulations import Live, SimulationManager
from sentinel.explainability.explain import explain_batch, explain_by_occlusion
from sentinel.registry.registry import ModelRegistry, RegistryError
from sentinel.simulation.session import SessionConfig


def get_db(request: Request):
    with request.app.state.factory() as session:
        yield session
        session.commit()


def service(request: Request) -> ProductionService:
    return request.app.state.production


def simulations(request: Request) -> SimulationManager:
    return request.app.state.simulations


Db = Annotated[Session, Depends(get_db, scope="function")]  # commit before the response is sent
Service = Annotated[ProductionService, Depends(service)]
Simulations = Annotated[SimulationManager, Depends(simulations)]
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0, le=100_000)]


def admin(session: Db, x_api_key: Annotated[str | None, Header()] = None) -> str:
    return authenticate(session, x_api_key)


Admin = Annotated[str, Depends(admin)]


def limit(bucket: str, setting: str, window: float):
    def check(request: Request) -> None:
        cfg = request.app.state.settings
        request.app.state.limiter.check(
            bucket, client_ip(request, cfg.trust_proxy), getattr(cfg, setting), window
        )

    return Depends(check)


def owned(
    manager: Simulations,
    x_session_id: Annotated[str | None, Header()] = None,
    x_session_token: Annotated[str | None, Header()] = None,
) -> Live:
    return manager.get(x_session_id, x_session_token)


Owned = Annotated[Live, Depends(owned)]
router = APIRouter(prefix="/api/v1", dependencies=[limit("all", "requests_per_minute", 60)])


def audit(session: Session, actor: str, action: str, target: str, **details: Any) -> None:
    session.add(db.AuditLog(actor=actor, action=action, target=target, details=details))


def prediction_out(p: db.FraudPrediction) -> s.PredictionOut:
    return s.PredictionOut(
        prediction_id=p.id, transaction_id=p.transaction_id, fraud_probability=p.probability,
        risk_score=p.risk_score, decision=p.decision, model_version=p.model_version,  # type: ignore[arg-type]
        online_probability=p.online_probability, online_version=p.online_version,
        review_threshold=p.review_threshold, block_threshold=p.block_threshold,
        latency_ms=p.latency_ms, created_at=as_utc(p.created_at),
    )  # fmt: skip


def transactions_out(session: Session, rows) -> list[s.TransactionOut]:
    ids = [t.id for t in rows]
    p, f = db.FraudPrediction, db.FraudFeedback
    predictions = {r.transaction_id: r for r in session.scalars(select(p).where(p.transaction_id.in_(ids)))}
    revisions = select(f.transaction_id, f.label).where(f.transaction_id.in_(ids)).order_by(f.revision)
    labels = {row[0]: row[1] for row in session.execute(revisions)}
    return [
        s.TransactionOut(
            transaction_id=t.id, timestamp=as_utc(t.occurred_at), customer_id=t.customer_id,
            merchant_id=t.merchant_id, merchant_category=t.merchant_category, amount=t.amount,
            is_online=t.is_online, feedback={None: "pending", 0: "legitimate", 1: "fraud"}[labels.get(t.id)],  # type: ignore[arg-type]
            prediction=prediction_out(predictions[t.id]) if t.id in predictions else None,
        )
        for t in rows
    ]  # fmt: skip


# -- transactions --------------------------------------------------------------------------
@router.post("/transactions", status_code=201, tags=["Transactions"])
def ingest(body: s.TransactionIn, session: Db, svc: Service, _: Admin) -> s.PredictionOut:
    """Ingest a transaction into the shared stream and score it (administrators only)."""
    return prediction_out(svc.score(session, body.as_record()))


@router.get("/transactions", tags=["Transactions"])
def list_transactions(
    session: Db, limit: Limit = 50, offset: Offset = 0, decision: str | None = Query(None, pattern="^(approve|review|block)$")
) -> s.Page[s.TransactionOut]:  # fmt: skip
    t, p = db.Transaction, db.FraudPrediction
    q = select(t).where(t.source == "ingest")
    if decision:
        q = q.join(p, p.transaction_id == t.id).where(p.decision == decision)
    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.scalars(q.order_by(t.occurred_at.desc(), t.id).limit(limit).offset(offset)).all()
    return s.Page(items=transactions_out(session, rows), total=total, limit=limit, offset=offset)


@router.get("/transactions/{transaction_id}", tags=["Transactions"])
def get_transaction(transaction_id: str, session: Db) -> s.TransactionOut:
    row = session.get(db.Transaction, transaction_id)
    if row is None:
        raise ApiError(404, "not_found", "No such transaction.")
    return transactions_out(session, [row])[0]


@router.post("/transactions/{transaction_id}/feedback", tags=["Transactions"])
def feedback(
    transaction_id: str, body: s.FeedbackIn, session: Db, svc: Service, actor: Admin
) -> s.FeedbackOut:
    """Record verified ground truth. Repeating a request never updates the model twice."""
    result = svc.feedback(session, transaction_id, body.label, body.kind)
    if result["outcome"] == "corrected":
        audit(session, actor, "feedback.correct", transaction_id, label=body.label)
    return s.FeedbackOut(**result)


# -- predictions ---------------------------------------------------------------------------
predictions_limit = limit("predict", "predictions_per_minute", 60)


@router.post("/predict", tags=["Predictions"], dependencies=[predictions_limit])
def predict(body: s.PredictIn, session: Db, svc: Service) -> s.PredictionOut:
    """Score one transaction in isolation. Shared models and features stay unchanged."""
    return prediction_out(
        svc.score(session, body.transaction.as_record(), [h.as_record() for h in body.history])
    )


@router.post("/predict/batch", tags=["Predictions"], dependencies=[predictions_limit])
def predict_batch(
    body: s.BatchPredictIn, session: Db, svc: Service, request: Request
) -> list[s.PredictionOut]:
    maximum = request.app.state.settings.max_batch
    if len(body.items) > maximum:
        raise ApiError(422, "batch_too_large", f"A batch holds at most {maximum} transactions.")
    return [
        prediction_out(svc.score(session, i.transaction.as_record(), [h.as_record() for h in i.history]))
        for i in body.items
    ]


def _prediction(session: Session, prediction_id: str) -> db.FraudPrediction:
    row = session.get(db.FraudPrediction, prediction_id)
    if row is None:
        raise ApiError(404, "not_found", "No such prediction.")
    return row


@router.get("/predictions/{prediction_id}", tags=["Predictions"])
def get_prediction(prediction_id: str, session: Db) -> s.PredictionOut:
    return prediction_out(_prediction(session, prediction_id))


@router.get(
    "/predictions/{prediction_id}/explanation", tags=["Predictions"], dependencies=[predictions_limit]
)
def explain(prediction_id: str, session: Db, svc: Service, request: Request) -> dict[str, Any]:
    """TreeSHAP contributions for the model that made the prediction."""
    row = _prediction(session, prediction_id)
    cache = request.app.state.explanations
    if (cached := cache.get(prediction_id)) is not None:
        return cached
    stored = session.get(db.TransactionFeatures, row.transaction_id)
    if stored is None:
        raise ApiError(404, "not_found", "The features of this prediction are no longer stored.")
    model = svc.champion
    if model.version != row.model_version:
        model = svc._read(ModelRegistry(SqlStore(session)).get(row.model_version))
    x = np.asarray(stored.values, np.float32)
    with svc.lock:
        online = explain_by_occlusion(svc.online.predict, x, np.zeros_like(x), svc.online.version)
    out = {"prediction_id": prediction_id, "champion": explain_batch(model, x), "online": online}
    if len(cache) >= 500:
        cache.pop(next(iter(cache)))
    cache[prediction_id] = out
    return out


# -- drift ---------------------------------------------------------------------------------
def event_out(e: db.DriftEventRow) -> dict[str, Any]:
    keys = ("id", "detector", "signal", "kind", "magnitude", "severity", "reference_mean", "current_mean",
            "reference_size", "current_size", "model_version", "labelled", "action", "status", "details",
            "simulation_run_id")  # fmt: skip
    return {**{k: getattr(e, k) for k in keys}, "detected_at": as_utc(e.detected_at)}


@router.get("/drift/status", tags=["Drift"])
def drift_status(session: Db, svc: Service) -> dict[str, Any]:
    e = db.DriftEventRow
    open_events = session.execute(
        select(e.kind, func.count()).where(e.status == "open", e.simulation_run_id.is_(None)).group_by(e.kind)
    ).all()
    signals = {
        k: {"observations": m.n, "raw_alarms": m.raw_alarms, "ready": m.ready}
        for k, m in svc.monitor.signals.items()
    }
    return {
        "model_version": svc.monitor.model_version,
        "open_events": dict(open_events),
        "signals": signals,
    }


@router.get("/drift/events", tags=["Drift"])
def drift_events(
    session: Db, limit: Limit = 50, offset: Offset = 0, include_simulations: bool = False
) -> s.Page[dict[str, Any]]:
    e = db.DriftEventRow
    q = select(e) if include_simulations else select(e).where(e.simulation_run_id.is_(None))
    total = session.scalar(select(func.count()).select_from(q.subquery())) or 0
    rows = session.scalars(q.order_by(e.id.desc()).limit(limit).offset(offset))
    return s.Page(items=[event_out(r) for r in rows], total=total, limit=limit, offset=offset)


@router.get("/drift/features", tags=["Drift"])
def drift_features(svc: Service) -> dict[str, Any]:
    """Reference and current distributions of the shared stream (empty until windows fill)."""
    with svc.lock:
        report = svc.monitor.feature_report()
    return {"ready": bool(report), "features": report}


@router.get("/drift/metrics", tags=["Drift"])
def drift_metrics(session: Db, limit: Limit = 200) -> list[dict[str, Any]]:
    m = db.DriftMetric
    rows = session.scalars(select(m).order_by(m.id.desc()).limit(limit))
    return [{"feature": r.feature, "psi": r.psi, "js": r.js, "wasserstein": r.wasserstein, "ks": r.ks,
             "level": r.level, "created_at": as_utc(r.created_at)} for r in rows]  # fmt: skip


# -- models --------------------------------------------------------------------------------
@router.get("/models", tags=["Models"])
def list_models(session: Db) -> dict[str, Any]:
    j, d = db.RetrainingJob, db.ModelDeployment
    return {
        "models": [r.to_dict() for r in ModelRegistry(SqlStore(session)).list()],
        "deployments": [
            {"model_version": r.model_version, "action": r.action, "reason": r.reason, "created_at": as_utc(r.created_at)}
            for r in session.scalars(select(d).order_by(d.id.desc()).limit(50))
        ],
        "retraining_jobs": [
            {"id": r.id, "trigger": r.trigger, "reason": r.reason, "status": r.status, "checks": r.checks, "created_at": as_utc(r.created_at)}
            for r in session.scalars(select(j).order_by(j.id.desc()).limit(50))
        ],
    }  # fmt: skip


@router.get("/models/champion", tags=["Models"])
def champion(session: Db, svc: Service) -> dict[str, Any]:
    record = ModelRegistry(SqlStore(session)).get(svc.champion.version)
    return {**record.to_dict(), "policy": svc.champion.policy.to_dict(), "online_version": svc.online.version}


@router.get("/models/{version}", tags=["Models"])
def get_model(version: str, session: Db) -> dict[str, Any]:
    try:
        return ModelRegistry(SqlStore(session)).get(version).to_dict()
    except RegistryError as exc:
        raise ApiError(404, "not_found", str(exc)) from exc


@router.post("/models/retrain", status_code=202, tags=["Models"])
def retrain(body: s.RetrainIn, session: Db, request: Request, actor: Admin) -> dict[str, Any]:
    """Request batch retraining (administrators only). Training itself runs in GitHub Actions."""
    job = request_retraining(session, request.app.state.settings, body.trigger, body.reason, actor)
    audit(session, actor, "models.retrain", str(job.id), status=job.status)
    return {"job_id": job.id, "status": job.status, "checks": job.checks}


@router.post("/models/{version}/promote", tags=["Models"])
def promote(version: str, body: s.ReasonIn, session: Db, svc: Service, actor: Admin) -> dict[str, Any]:
    record = svc.install(session, version, body.reason, actor, "promote")
    audit(session, actor, "models.promote", version, reason=body.reason)
    return record.to_dict()


@router.post("/models/{version}/rollback", tags=["Models"])
def rollback(version: str, body: s.ReasonIn, session: Db, svc: Service, actor: Admin) -> dict[str, Any]:
    record = svc.install(session, version, body.reason, actor, "rollback")
    audit(session, actor, "models.rollback", version, reason=body.reason)
    return record.to_dict()


# -- simulation ----------------------------------------------------------------------------
@router.post("/simulation/start", status_code=201, tags=["Simulation"],
             dependencies=[limit("simulate", "simulations_per_hour", 3600)])  # fmt: skip
def start(body: s.SimulationIn, manager: Simulations) -> s.SessionOut:
    """Start a private, bounded simulation. It cannot affect the shared model."""
    config = body.model_dump(exclude={"speed"})
    live, token, expires = manager.start(SessionConfig(**config), body.speed)
    return s.SessionOut(session_id=live.id, token=token, expires_at=expires)


@router.post("/simulation/pause", tags=["Simulation"])
def pause(live: Owned, manager: Simulations, resume: bool = False) -> dict[str, str]:
    manager.pause(live, not resume)
    return {"state": live.state}


@router.post("/simulation/stop", tags=["Simulation"])
def stop(live: Owned, manager: Simulations) -> dict[str, str]:
    manager.stop(live)
    return {"state": live.state}


@router.post("/simulation/drift", tags=["Simulation"])
def inject(body: s.DriftIn, live: Owned, manager: Simulations) -> dict[str, Any]:
    """Change the data-generating process for all transactions that have not happened yet."""
    simulation = manager.require(live)
    with live.lock:
        try:
            at = simulation.inject_drift(body.scenario, body.intensity)
        except ValueError as exc:
            raise ApiError(409, "drift_not_possible", str(exc)) from exc
    return {"injected_at": at, "scenario": body.scenario}


@router.get("/simulation/status", tags=["Simulation"])
def status(live: Owned, manager: Simulations, since: Annotated[int, Query(ge=0)] = 0) -> dict[str, Any]:
    return manager.status(live, since)


@router.get("/simulation/features", tags=["Simulation"])
def simulation_features(live: Owned, manager: Simulations) -> list[dict[str, Any]]:
    simulation = manager.require(live)
    with live.lock:
        return simulation.feature_report()


@router.get("/simulation/explain/{index}", tags=["Simulation"], dependencies=[predictions_limit])
def simulation_explain(index: int, live: Owned, manager: Simulations) -> dict[str, Any]:
    simulation = manager.require(live)
    with live.lock:
        try:
            return simulation.explain(index)
        except IndexError as exc:
            raise ApiError(404, "not_found", str(exc)) from exc


# -- analytics -----------------------------------------------------------------------------
@router.get("/analytics/overview", tags=["Analytics"])
def overview(session: Db, svc: Service, manager: Simulations) -> dict[str, Any]:
    t, p = db.Transaction, db.FraudPrediction
    decisions = dict(session.execute(
        select(p.decision, func.count()).join(t, t.id == p.transaction_id).where(t.source == "ingest").group_by(p.decision)
    ).tuples().all())  # fmt: skip
    a, r = db.FraudAlert, db.SimulationRun
    return {
        "transactions": sum(decisions.values()),
        "decisions": decisions,
        "open_alerts": session.scalar(select(func.count()).select_from(a).where(a.status == "open")),
        "confirmed_frauds": session.scalar(select(func.count()).select_from(a).where(a.status == "fraud")),
        "simulation_runs": session.scalar(select(func.count()).select_from(r)),
        "active_simulations": manager.active,
        "champion": svc.champion.version,
        "online_model": svc.online.version,
    }


@router.get("/analytics/performance", tags=["Analytics"])
def performance(session: Db, svc: Service) -> dict[str, Any]:
    return {k: v for k, v in svc.performance(session).items() if not k.startswith("cost")}


@router.get("/analytics/financial-impact", tags=["Analytics"])
def financial_impact(session: Db, svc: Service) -> dict[str, Any]:
    r = svc.performance(session)
    return {
        "labels": r["labels"], "cost": r.get("cost"), "cost_without_system": r.get("cost_without_system"),
        "disclaimer": "Simulated estimates from an illustrative cost model. No real money is involved.",
    }  # fmt: skip
