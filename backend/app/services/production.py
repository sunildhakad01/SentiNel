"""The shared scoring service: champion decides, the online forest learns in shadow.

Only administrators can change this state. Anonymous predictions are computed from the history
supplied in the request and never touch shared features, models or monitors.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.config.settings import Settings
from backend.app.database import models as db
from backend.app.database.session import SqlStore
from backend.app.security.guards import ApiError
from sentinel.drift.monitor import DriftEvent, DriftMonitor
from sentinel.features.engine import FEATURE_VERSION, FeatureEngine
from sentinel.models.batch.xgb import BatchModel
from sentinel.models.online.river_models import OnlineModel
from sentinel.registry.registry import (
    JsonStore,
    ModelRecord,
    ModelRegistry,
    RegistryError,
    load_artifact,
    sha256,
)
from sentinel.risk.decision import DECISIONS, risk_score
from sentinel.simulation.generator import StreamConfig, generate_stream

log = logging.getLogger("sentinel")
_BOOTSTRAP = 4_000


def as_utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def tx_record(t: db.Transaction) -> dict[str, Any]:
    return {
        "transaction_id": t.id, "timestamp": as_utc(t.occurred_at).timestamp(),
        "customer_id": t.customer_id, "merchant_id": t.merchant_id,
        "merchant_category": t.merchant_category, "amount": t.amount, "is_online": t.is_online,
        "device_id": t.device_id, "lat": t.lat, "lon": t.lon,
    }  # fmt: skip


class ProductionService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.RLock()
        self.features = FeatureEngine()
        self.monitor = DriftMonitor()
        self.champion: BatchModel
        self.online: OnlineModel
        self._saved_updates = 0
        self.checkpoint_at: datetime | None = None
        self.restored_from: str = "not loaded"

    # -- startup ---------------------------------------------------------------------------
    def load(self, session: Session) -> None:
        self._sync_bundled_registry(session)
        record = ModelRegistry(SqlStore(session)).champion()
        if record is None:
            raise RuntimeError("the registry contains no champion model")
        self.champion = self._read(record)
        self.monitor = DriftMonitor(model_version=record.version)
        self._restore_online(session)
        self._replay(session)

    def _read(self, record: ModelRecord) -> BatchModel:
        name = Path(record.artifact_uri).name  # artifacts ship with the code; never follow paths
        return BatchModel.from_bytes(load_artifact(self.settings.artifact_dir / name, record.checksum))

    def _sync_bundled_registry(self, session: Session) -> None:
        """Import versions released by CI. A newly released champion replaces the old one."""
        bundled = ModelRegistry(JsonStore(self.settings.artifact_dir / "registry.json"))
        store = SqlStore(session)
        known = store.load()
        new = [r for r in bundled.list() if r.version not in known]
        incoming = next((r for r in new if r.state == "champion"), None)
        for r in sorted(new, key=lambda r: r.trained_at):
            row = r.to_dict()
            if r is incoming:
                row["state"] = "challenger"
            store.save({r.version: row})
            session.add(db.TrainingRun(
                model_version=r.version, dataset_version=r.dataset_version, metrics=r.metrics,
                accepted=r.state in ("champion", "archived"),
                reason=(r.history[-1]["reason"] if r.history else "")[:300],
            ))  # fmt: skip
        if incoming:
            ModelRegistry(store).promote(incoming.version, "released by CI after champion-challenger checks")
            session.add(db.ModelDeployment(
                model_version=incoming.version, action="install", reason="bundled release", actor="system"
            ))  # fmt: skip
        session.flush()

    def _restore_online(self, session: Session) -> None:
        for row in session.scalars(select(db.ModelCheckpoint).order_by(db.ModelCheckpoint.id.desc())):
            try:
                self.online = OnlineModel.from_bytes(row.payload, row.checksum)
            except Exception as exc:  # a damaged checkpoint must not stop the service
                log.warning("checkpoint %s is unusable: %s", row.id, exc)
                continue
            self._saved_updates, self.checkpoint_at = self.online.n_seen, as_utc(row.created_at)
            self.restored_from = f"checkpoint {row.id}"
            return
        self.online = self._bootstrap_online()
        self.restored_from = "bootstrap"
        self.checkpoint(session, force=True)

    @staticmethod
    def _bootstrap_online() -> OnlineModel:
        """First start only: prime the forest on a deterministic simulated stream."""
        stream, features = generate_stream(StreamConfig(_BOOTSTRAP, seed=7)), FeatureEngine()
        model = OnlineModel("arf", seed=7, n_models=10)
        for tx, y in zip(stream.records(), stream.labels, strict=True):
            model.learn_one(features.process(tx), int(y))
            features.observe_label(tx["merchant_id"], int(y))
        return model

    def _replay(self, session: Session, limit: int = 5_000) -> None:
        """Rebuild behavioural features from recent stored transactions, oldest first."""
        t = db.Transaction
        rows = session.scalars(
            select(t).where(t.source == "ingest").order_by(t.occurred_at.desc()).limit(limit)
        ).all()
        for row in reversed(rows):
            self.features.observe(tx_record(row))
        labels = self._latest_labels(session, [r.id for r in rows])
        for row in rows:
            if row.id in labels:
                self.features.observe_label(row.merchant_id, labels[row.id])

    @staticmethod
    def _latest_labels(session: Session, ids: list[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        f = db.FraudFeedback
        for i in range(0, len(ids), 500):
            q = select(f.transaction_id, f.label).where(f.transaction_id.in_(ids[i : i + 500]))
            out.update({row[0]: row[1] for row in session.execute(q.order_by(f.revision))})
        return out

    def checkpoint(self, session: Session, force: bool = False) -> bool:
        with self.lock:
            pending = self.online.n_seen - self._saved_updates
            if not force and pending < self.settings.checkpoint_every:
                return False
            raw = self.online.to_bytes()
            session.add(db.ModelCheckpoint(
                model_version=self.online.version, updates=self.online.n_seen, checksum=sha256(raw), payload=raw
            ))  # fmt: skip
            self._saved_updates, self.checkpoint_at = self.online.n_seen, datetime.now(UTC)
            return True

    # -- scoring ---------------------------------------------------------------------------
    def score(
        self, session: Session, tx: dict[str, Any], history: list[dict] | None = None
    ) -> db.FraudPrediction:
        """Score and store one transaction. ``history`` selects the isolated, anonymous path."""
        shared = history is None
        # Demo ids get a random prefix so that visitors cannot collide with stored transactions.
        tx_id = tx["transaction_id"] if shared else f"demo-{uuid.uuid4().hex[:12]}"
        if shared and session.get(db.Transaction, tx_id) is not None:
            raise ApiError(409, "duplicate_transaction", f"Transaction {tx_id} already exists.")
        session.add(db.Transaction(
            id=tx_id, occurred_at=datetime.fromtimestamp(tx["timestamp"], UTC), source="ingest" if shared else "demo",
            **{k: tx[k] for k in ("customer_id", "merchant_id", "merchant_category", "amount", "is_online", "device_id", "lat", "lon")},
        ))  # fmt: skip
        try:
            session.flush()  # a concurrent duplicate fails here, before any shared state changes
        except IntegrityError as exc:
            raise ApiError(409, "duplicate_transaction", f"Transaction {tx_id} already exists.") from exc
        started = time.perf_counter()
        with self.lock:
            if shared:
                x = self.features.process(tx)
            else:
                local = FeatureEngine()
                for h in sorted(history or [], key=lambda h: h["timestamp"]):
                    if h["timestamp"] > tx["timestamp"]:
                        raise ApiError(422, "future_history", "History must precede the transaction.")
                    local.observe({**h, "customer_id": tx["customer_id"]})
                x = local.compute(tx)
            p = float(self.champion.predict(x)[0])
            q = self.online.predict_one(x)
            policy, version, online_version = self.champion.policy, self.champion.version, self.online.version
            if shared:
                self._persist_events(session, self.monitor.observe_prediction(x, p, tx["timestamp"], 0))
        elapsed = (time.perf_counter() - started) * 1e3
        decision = DECISIONS[int(policy.decide(p))]
        row = db.FraudPrediction(
            id=str(uuid.uuid4()), transaction_id=tx_id, model_version=version, probability=p,
            online_probability=q, online_version=online_version, risk_score=float(risk_score(p)),
            decision=decision, review_threshold=policy.review_threshold, block_threshold=policy.block_threshold,
            latency_ms=round(elapsed, 3), created_at=datetime.now(UTC),
        )  # fmt: skip
        session.add_all([
            row,
            db.TransactionFeatures(transaction_id=tx_id, feature_version=FEATURE_VERSION, values=[round(float(v), 6) for v in x]),
        ])  # fmt: skip
        if shared and decision != "approve":
            session.add(
                db.FraudAlert(transaction_id=tx_id, severity="high" if decision == "block" else "medium")
            )
        session.flush()
        return row

    # -- feedback --------------------------------------------------------------------------
    def feedback(self, session: Session, tx_id: str, label: int, kind: str) -> dict[str, Any]:
        """Idempotent: the unique (transaction, revision) key makes double updates impossible."""
        f = db.FraudFeedback
        tx = session.get(db.Transaction, tx_id)
        prediction = session.scalar(
            select(db.FraudPrediction).where(db.FraudPrediction.transaction_id == tx_id)
        )
        if tx is None or prediction is None or tx.source != "ingest":
            raise ApiError(404, "not_found", f"No scored transaction {tx_id}.")
        with self.lock:
            last = session.scalar(
                select(f).where(f.transaction_id == tx_id).order_by(f.revision.desc()).limit(1)
            )
            events: list[DriftEvent] = []
            if last and last.label == label:
                outcome = "duplicate"
            elif last and kind != "correction":
                raise ApiError(409, "conflicting_label",
                               "A different label is already recorded. Send kind='correction' to change it.")  # fmt: skip
            else:
                outcome = "corrected" if last else "new"
                session.add(f(transaction_id=tx_id, revision=last.revision + 1 if last else 1, label=label,
                              kind=kind, learned=last is None))  # fmt: skip
                session.flush()  # fails here, before any model update, if another request won
                self.features.observe_label(tx.merchant_id, label, last.label if last else None)
                if last is None:
                    stored = session.get_one(db.TransactionFeatures, tx_id)
                    self.online.learn_one(np.asarray(stored.values, np.float32), label)
                    # Drift signals describe the current champion only.
                    if prediction.model_version == self.champion.version:
                        events = self.monitor.observe_label(
                            label, prediction.probability, prediction.review_threshold,
                            as_utc(tx.occurred_at).timestamp(), self.online.n_seen,
                        )  # fmt: skip
                        self._persist_events(session, events)
                alert = session.scalar(select(db.FraudAlert).where(db.FraudAlert.transaction_id == tx_id))
                if alert:
                    alert.status = "fraud" if label else "legitimate"
                self.checkpoint(session)
                session.commit()  # visible to the next request before the lock is released
            return {
                "transaction_id": tx_id, "outcome": outcome, "label": label,
                "model_updated": outcome == "new", "online_version": self.online.version,
                "drift_events": len(events),
            }  # fmt: skip

    def _persist_events(self, session: Session, events: list[DriftEvent], run_id: int | None = None) -> None:
        for e in events:
            d = e.to_dict()
            for k in ("id", "sample", "timestamp"):
                d.pop(k)
            session.add(db.DriftEventRow(
                detected_at=datetime.fromtimestamp(e.timestamp, UTC), simulation_run_id=run_id, **d
            ))  # fmt: skip

    # -- model lifecycle -------------------------------------------------------------------
    def install(self, session: Session, version: str, reason: str, actor: str, action: str) -> ModelRecord:
        """Promote or roll back. The artifact is verified before anything changes."""
        registry = ModelRegistry(SqlStore(session, lock=True))
        try:
            model = self._read(registry.get(version))
            record = (
                registry.promote(version, reason)
                if action == "promote"
                else registry.rollback(version, reason)
            )
        except RegistryError as exc:
            status = 404 if "unknown model" in str(exc) else 409
            raise ApiError(status, "registry_conflict", str(exc)) from exc
        except (OSError, ValueError) as exc:
            raise ApiError(
                409, "artifact_unavailable", f"The artifact of {version} cannot be loaded."
            ) from exc
        session.add(db.ModelDeployment(model_version=version, action=action, reason=reason, actor=actor))
        session.flush()
        with self.lock:
            self.champion = model
            self.monitor.model_changed(version)
        return record

    def performance(self, session: Session) -> dict[str, Any]:
        """Metrics of stored predictions whose labels have arrived."""
        from sentinel.evaluation.metrics import pr_auc, threshold_metrics
        from sentinel.risk.decision import CostModel

        f, p, t = db.FraudFeedback, db.FraudPrediction, db.Transaction
        newest = (
            select(f.transaction_id, func.max(f.revision).label("r")).group_by(f.transaction_id).subquery()
        )
        rows = session.execute(
            select(f.label, p.probability, p.online_probability, p.decision, t.amount, p.latency_ms, p.model_version)
            .join(newest, (newest.c.transaction_id == f.transaction_id) & (newest.c.r == f.revision))
            .join(p, p.transaction_id == f.transaction_id).join(t, t.id == f.transaction_id)
            .order_by(t.occurred_at.desc()).limit(5_000)
        ).all()  # fmt: skip
        if not rows:
            return {"labels": 0, "frauds": 0}
        y = np.array([r[0] for r in rows])
        decision = np.array([DECISIONS.index(r[3]) for r in rows])
        amount, cost = np.array([r[4] for r in rows]), CostModel()
        enough = 5 <= y.sum() < len(y)
        return {
            "labels": len(rows), "frauds": int(y.sum()), "model_version": rows[0][6],
            "champion_pr_auc": round(pr_auc(y, [r[1] for r in rows]), 4) if enough else None,
            "online_pr_auc": round(pr_auc(y, [r[2] for r in rows]), 4) if enough else None,
            **{k: round(v, 4) for k, v in threshold_metrics(y, decision > 0).items()},
            "p50_latency_ms": round(float(np.median([r[5] for r in rows])), 3),
            "p95_latency_ms": round(float(np.quantile([r[5] for r in rows], 0.95)), 3),
            "cost": {k: round(v, 2) for k, v in cost.breakdown(y, amount, decision).items()},
            "cost_without_system": round(cost.do_nothing(y, amount), 2),
        }  # fmt: skip
