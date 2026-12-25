"""Guards batch retraining and hands accepted requests to GitHub Actions."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.config.settings import Settings
from backend.app.database import models as db

log = logging.getLogger("sentinel")
WORKFLOW = "retrain.yml"


def request_retraining(
    session: Session, settings: Settings, trigger: str, reason: str, actor: str
) -> db.RetrainingJob:
    j, now = db.RetrainingJob, datetime.now(UTC)
    since = now - timedelta(hours=settings.retrain_cooldown_hours)
    recent = session.scalar(
        select(func.count())
        .select_from(j)
        .where(j.created_at > since, j.status.in_(("dispatched", "recorded")))
    )
    labels = session.scalar(select(func.count(func.distinct(db.FraudFeedback.transaction_id))))
    # Manual requests may run without stored labels, because CI trains on simulated streams.
    checks = {
        "cooldown_passed": not recent,
        "enough_labels": trigger == "manual" or (labels or 0) >= settings.retrain_min_labels,
        "labels_available": labels or 0,
        "labels_required": 0 if trigger == "manual" else settings.retrain_min_labels,
    }
    job = j(
        trigger=trigger, reason=reason, checks=checks, requested_by=actor, status="refused", created_at=now
    )
    if checks["cooldown_passed"] and checks["enough_labels"]:
        job.status = _dispatch(settings, trigger, reason)
    session.add(job)
    session.flush()
    return job


def _dispatch(settings: Settings, trigger: str, reason: str) -> str:
    if not (settings.github_token and settings.github_repository):
        return "recorded"  # an operator starts the workflow by hand
    url = f"https://api.github.com/repos/{settings.github_repository}/actions/workflows/{WORKFLOW}/dispatches"
    try:
        r = httpx.post(
            url, timeout=10, json={"ref": settings.github_ref, "inputs": {"trigger": trigger, "reason": reason}},
            headers={"Authorization": f"Bearer {settings.github_token.get_secret_value()}",
                     "Accept": "application/vnd.github+json"},
        )  # fmt: skip
        r.raise_for_status()
    except httpx.HTTPError as exc:
        log.warning("workflow dispatch failed: %s", type(exc).__name__)
        return "failed"
    return "dispatched"
