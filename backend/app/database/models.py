"""Relational schema. All timestamps are timezone-aware UTC.

No card numbers, CVVs, PINs or other payment credentials exist anywhere in this schema.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    LargeBinary,
    MetaData,
    String,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention={
        "ix": "ix_%(table_name)s_%(column_0_N_name)s", "uq": "uq_%(table_name)s_%(column_0_N_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s", "pk": "pk_%(table_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    })  # fmt: skip
    type_annotation_map: ClassVar = {datetime: DateTime(timezone=True), dict[str, Any]: JSON, list[Any]: JSON}


def _created() -> Mapped[datetime]:
    return mapped_column(default=utcnow, index=True)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    role: Mapped[str] = mapped_column(String(20), default="admin")
    api_key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    __table_args__ = (CheckConstraint("role in ('admin','analyst')", name="role"),)


class Transaction(Base):
    __tablename__ = "transactions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    occurred_at: Mapped[datetime] = mapped_column(index=True)
    customer_id: Mapped[str] = mapped_column(String(64))
    merchant_id: Mapped[str] = mapped_column(String(64))
    merchant_category: Mapped[str] = mapped_column(String(32))
    amount: Mapped[float]
    is_online: Mapped[bool]
    device_id: Mapped[str] = mapped_column(String(64))
    lat: Mapped[float]
    lon: Mapped[float]
    source: Mapped[str] = mapped_column(String(16), default="ingest")
    created_at: Mapped[datetime] = _created()
    __table_args__ = (
        CheckConstraint("amount >= 0", name="amount"),
        CheckConstraint("source in ('ingest','demo')", name="source"),
        Index("ix_transactions_customer_time", "customer_id", "occurred_at"),
    )


class TransactionFeatures(Base):
    __tablename__ = "transaction_features"
    transaction_id: Mapped[str] = mapped_column(
        ForeignKey("transactions.id", ondelete="CASCADE"), primary_key=True
    )
    feature_version: Mapped[str] = mapped_column(String(16))
    values: Mapped[list[Any]]


class ModelVersion(Base):
    __tablename__ = "model_versions"
    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(32))
    state: Mapped[str] = mapped_column(String(16), index=True)
    artifact_uri: Mapped[str] = mapped_column(String(300))
    checksum: Mapped[str] = mapped_column(String(64))
    trained_at: Mapped[str] = mapped_column(String(40))
    dataset_version: Mapped[str] = mapped_column(String(120))
    feature_version: Mapped[str] = mapped_column(String(16))
    hyperparameters: Mapped[dict[str, Any]]
    metrics: Mapped[dict[str, Any]]
    criteria: Mapped[dict[str, Any]]
    history: Mapped[list[Any]]
    __table_args__ = (
        CheckConstraint(
            "state in ('candidate','challenger','champion','rejected','archived')", name="state"
        ),
        # The database itself guarantees that there is never more than one champion.
        Index("uq_model_versions_single_champion", "state", unique=True,
              postgresql_where=text("state = 'champion'"), sqlite_where=text("state = 'champion'")),
    )  # fmt: skip


class FraudPrediction(Base):
    __tablename__ = "fraud_predictions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    transaction_id: Mapped[str] = mapped_column(
        ForeignKey("transactions.id", ondelete="CASCADE"), unique=True
    )
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version"), index=True)
    probability: Mapped[float]
    online_probability: Mapped[float]
    online_version: Mapped[str] = mapped_column(String(64))
    risk_score: Mapped[float]
    decision: Mapped[str] = mapped_column(String(10), index=True)
    review_threshold: Mapped[float]
    block_threshold: Mapped[float]
    latency_ms: Mapped[float]
    created_at: Mapped[datetime] = _created()
    __table_args__ = (
        CheckConstraint("probability >= 0 and probability <= 1", name="probability"),
        CheckConstraint("decision in ('approve','review','block')", name="decision"),
    )


class FraudFeedback(Base):
    __tablename__ = "fraud_feedback"
    id: Mapped[int] = mapped_column(primary_key=True)
    transaction_id: Mapped[str] = mapped_column(ForeignKey("transactions.id", ondelete="CASCADE"))
    revision: Mapped[int]
    label: Mapped[int]
    kind: Mapped[str] = mapped_column(String(12))
    learned: Mapped[bool]
    created_at: Mapped[datetime] = _created()
    __table_args__ = (
        UniqueConstraint("transaction_id", "revision"),  # makes concurrent duplicates impossible
        CheckConstraint("label in (0, 1)", name="label"),
        CheckConstraint("kind in ('verified','review','correction')", name="kind"),
    )


class FraudAlert(Base):
    __tablename__ = "fraud_alerts"
    id: Mapped[int] = mapped_column(primary_key=True)
    transaction_id: Mapped[str] = mapped_column(
        ForeignKey("transactions.id", ondelete="CASCADE"), unique=True
    )
    severity: Mapped[str] = mapped_column(String(10))
    status: Mapped[str] = mapped_column(String(10), default="open", index=True)
    created_at: Mapped[datetime] = _created()
    __table_args__ = (CheckConstraint("status in ('open','fraud','legitimate')", name="status"),)


class SimulationSessionRow(Base):
    __tablename__ = "simulation_sessions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    token_hash: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = _created()
    expires_at: Mapped[datetime] = mapped_column(index=True)


class SimulationRun(Base):
    __tablename__ = "simulation_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(
        ForeignKey("simulation_sessions.id", ondelete="CASCADE"), index=True
    )
    config: Mapped[dict[str, Any]]
    status: Mapped[str] = mapped_column(String(12), default="running")
    summary: Mapped[dict[str, Any] | None]
    created_at: Mapped[datetime] = _created()
    finished_at: Mapped[datetime | None]


class DriftEventRow(Base):
    __tablename__ = "drift_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    detected_at: Mapped[datetime] = mapped_column(index=True)
    detector: Mapped[str] = mapped_column(String(32))
    signal: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(32), index=True)
    magnitude: Mapped[float]
    severity: Mapped[str] = mapped_column(String(10))
    reference_mean: Mapped[float]
    current_mean: Mapped[float]
    reference_size: Mapped[int]
    current_size: Mapped[int]
    model_version: Mapped[str] = mapped_column(String(64))
    labelled: Mapped[bool]
    action: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(12), default="open")
    details: Mapped[dict[str, Any]]
    simulation_run_id: Mapped[int | None] = mapped_column(
        ForeignKey("simulation_runs.id", ondelete="CASCADE"), index=True
    )


class DriftMetric(Base):
    __tablename__ = "drift_metrics"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = _created()
    feature: Mapped[str] = mapped_column(String(64))
    psi: Mapped[float]
    js: Mapped[float]
    wasserstein: Mapped[float]
    ks: Mapped[float]
    level: Mapped[str] = mapped_column(String(10))


class ModelPerformance(Base):
    __tablename__ = "model_performance"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = _created()
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version"), index=True)
    labels: Mapped[int]
    frauds: Mapped[int]
    pr_auc: Mapped[float | None]
    recall: Mapped[float | None]
    precision: Mapped[float | None]
    total_cost: Mapped[float]


class RetrainingJob(Base):
    __tablename__ = "retraining_jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    trigger: Mapped[str] = mapped_column(String(20))
    reason: Mapped[str] = mapped_column(String(300))
    status: Mapped[str] = mapped_column(String(16), index=True)
    checks: Mapped[dict[str, Any]]
    requested_by: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = _created()
    __table_args__ = (
        CheckConstraint("status in ('dispatched','recorded','refused','failed')", name="status"),
    )


class TrainingRun(Base):
    __tablename__ = "training_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int | None] = mapped_column(ForeignKey("retraining_jobs.id", ondelete="SET NULL"))
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version"), unique=True)
    dataset_version: Mapped[str] = mapped_column(String(120))
    metrics: Mapped[dict[str, Any]]
    accepted: Mapped[bool]
    reason: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = _created()


class ModelDeployment(Base):
    __tablename__ = "model_deployments"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version"))
    action: Mapped[str] = mapped_column(String(10))
    reason: Mapped[str] = mapped_column(String(300))
    actor: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = _created()
    __table_args__ = (CheckConstraint("action in ('install','promote','rollback')", name="action"),)


class ModelCheckpoint(Base):
    """Online model state. Container disks are temporary, so the state lives in the database."""

    __tablename__ = "model_checkpoints"
    id: Mapped[int] = mapped_column(primary_key=True)
    model_version: Mapped[str] = mapped_column(String(64))
    updates: Mapped[int]
    checksum: Mapped[str] = mapped_column(String(64))
    payload: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = _created()


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    actor: Mapped[str] = mapped_column(String(80))
    action: Mapped[str] = mapped_column(String(60), index=True)
    target: Mapped[str] = mapped_column(String(120))
    details: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = _created()
