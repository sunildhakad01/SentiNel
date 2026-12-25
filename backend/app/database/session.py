"""Engine construction, registry storage and retention."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import Engine, create_engine, delete, event, or_, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.config.settings import Settings
from backend.app.database import models as db

_FIELDS = (
    "version", "kind", "state", "artifact_uri", "checksum", "trained_at", "dataset_version",
    "feature_version", "hyperparameters", "metrics", "criteria", "history",
)  # fmt: skip


def build_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        memory = ":memory:" in url
        engine = create_engine(
            url, connect_args={"check_same_thread": False}, **({"poolclass": StaticPool} if memory else {})
        )

        @event.listens_for(engine, "connect")
        def _pragma(connection, _record):
            connection.execute("PRAGMA foreign_keys=ON")

        return engine
    # Free databases allow few connections and close idle ones, hence the small pool and pre-ping.
    # Prepared statements are disabled because transaction poolers do not support them.
    return create_engine(
        url, pool_size=3, max_overflow=2, pool_pre_ping=True, pool_recycle=280,
        connect_args={"connect_timeout": 10, "prepare_threshold": None},
    )  # fmt: skip


def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(engine, expire_on_commit=False)


class SqlStore:
    """Registry storage on an open session; the caller controls the transaction."""

    def __init__(self, session: Session, lock: bool = False):
        self.session, self.lock = session, lock

    def load(self) -> dict[str, dict[str, Any]]:
        # Row locks serialise concurrent promotions on PostgreSQL (SQLite ignores them).
        query = select(db.ModelVersion)
        rows = self.session.scalars(query.with_for_update() if self.lock else query)
        return {r.version: {f: getattr(r, f) for f in _FIELDS} for r in rows}

    def save(self, records: dict[str, dict[str, Any]]) -> None:
        # Demote before promoting, so that the single-champion index is never violated.
        for record in sorted(records.values(), key=lambda r: r["state"] == "champion"):
            row = self.session.get(db.ModelVersion, record["version"])
            if row is None:
                self.session.add(db.ModelVersion(**record))
            else:
                for f in _FIELDS:
                    value = record[f]
                    setattr(row, f, list(value) if isinstance(value, list) else value)
            self.session.flush()


def _affected(result: Any) -> int:
    return int(result.rowcount)


def purge(session: Session, settings: Settings) -> dict[str, int]:
    """Apply the retention policy documented in docs/database_schema.md."""
    now = datetime.now(UTC)
    old, demo = (
        now - timedelta(days=settings.retention_days),
        now - timedelta(hours=settings.demo_retention_hours),
    )
    t = db.Transaction
    statements = {
        "transactions": delete(t).where(
            or_(t.created_at < old, (t.source == "demo") & (t.created_at < demo))
        ),
        "simulation_sessions": delete(db.SimulationSessionRow).where(
            db.SimulationSessionRow.expires_at < demo
        ),
        "drift_metrics": delete(db.DriftMetric).where(db.DriftMetric.created_at < old),
        "drift_events": delete(db.DriftEventRow).where(
            db.DriftEventRow.detected_at < now - timedelta(days=180)
        ),
        "audit_logs": delete(db.AuditLog).where(db.AuditLog.created_at < now - timedelta(days=180)),
    }
    out = {name: _affected(session.execute(s)) for name, s in statements.items()}
    keep = select(db.ModelCheckpoint.id).order_by(db.ModelCheckpoint.id.desc()).limit(3)
    out["model_checkpoints"] = _affected(
        session.execute(
            delete(db.ModelCheckpoint).where(db.ModelCheckpoint.id.not_in(keep.scalar_subquery()))
        )
    )
    return out
