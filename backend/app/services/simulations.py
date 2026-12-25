"""Bounded, isolated simulation sessions running in background threads."""

from __future__ import annotations

import logging
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from backend.app.config.settings import Settings
from backend.app.database import models as db
from backend.app.security.guards import ApiError, digest, same
from sentinel.models.batch.xgb import BatchModel
from sentinel.simulation.session import SessionConfig, SimulationSession

log = logging.getLogger("sentinel")


@dataclass
class Live:
    id: str
    token_hash: str
    expires: float
    speed: int
    state: str = "starting"  # starting | running | paused | finished | stopped | failed
    simulation: SimulationSession | None = None
    run_id: int | None = None
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    resume: threading.Event = field(default_factory=threading.Event)

    @property
    def busy(self) -> bool:
        return self.state in ("starting", "running", "paused")


class SimulationManager:
    def __init__(self, settings: Settings, factory: sessionmaker[Session], champion: Callable[[], BatchModel],
                 persist_events: Callable):  # fmt: skip
        self.settings, self.factory = settings, factory
        self.champion, self.persist_events = champion, persist_events
        self._live: dict[str, Live] = {}
        self._lock = threading.Lock()

    def _expire(self) -> None:
        now = time.monotonic()
        for key, s in list(self._live.items()):
            if now >= s.expires:
                if s.busy:
                    s.state = "stopped"
                s.resume.set()
                del self._live[key]

    @property
    def active(self) -> int:
        with self._lock:
            self._expire()
            return sum(s.busy for s in self._live.values())

    def start(self, cfg: SessionConfig, speed: int) -> tuple[Live, str, datetime]:
        if cfg.n_transactions > self.settings.max_simulation_transactions:
            raise ApiError(422, "simulation_too_large",
                           f"At most {self.settings.max_simulation_transactions:,} transactions per session here.")  # fmt: skip
        token, ttl = secrets.token_urlsafe(24), self.settings.session_ttl_minutes
        expires_at = datetime.now(UTC) + timedelta(minutes=ttl)
        with self._lock:
            self._expire()
            if sum(s.busy for s in self._live.values()) >= self.settings.max_sessions:
                raise ApiError(503, "capacity_reached", "All simulation slots are busy. Try again shortly.",
                               headers={"Retry-After": "30"})  # fmt: skip
            live = Live(str(uuid.uuid4()), digest(token), time.monotonic() + ttl * 60, speed)
            self._live[live.id] = live
        try:
            with self.factory() as s, s.begin():
                s.add(db.SimulationSessionRow(id=live.id, token_hash=live.token_hash, expires_at=expires_at))
                s.flush()
                run = db.SimulationRun(session_id=live.id, config={**cfg.__dict__, "speed": speed})
                s.add(run)
                s.flush()
                live.run_id = run.id
        except Exception:
            self._live.pop(live.id, None)
            raise
        threading.Thread(target=self._work, args=(live, cfg), daemon=True, name=f"sim-{live.id[:8]}").start()
        return live, token, expires_at

    def get(self, session_id: str | None, token: str | None) -> Live:
        with self._lock:
            self._expire()
            live = self._live.get(session_id or "")
        # The same answer for "unknown" and "not yours", so ids cannot be probed.
        if live is None or not token or not same(token, live.token_hash):
            raise ApiError(404, "session_not_found", "No such simulation session, or it has expired.")
        return live

    def _work(self, live: Live, cfg: SessionConfig) -> None:
        try:
            simulation = SimulationSession(cfg, self.champion())
            with live.lock:
                live.simulation = simulation
                if live.state == "starting":
                    live.state = "running"
                    live.resume.set()
            chunk = 50
            while True:
                live.resume.wait()
                if live.state not in ("running", "paused"):
                    break
                if live.state == "paused":
                    continue
                began = time.monotonic()
                with live.lock:
                    simulation.step(chunk)
                    if simulation.finished:
                        live.state = "finished"
                time.sleep(max(chunk / live.speed - (time.monotonic() - began), 0.002))
        except Exception:
            log.exception("simulation %s failed", live.id)
            live.state, live.error = "failed", "The simulation stopped because of an internal error."
        self._record(live)

    def pause(self, live: Live, paused: bool) -> None:
        with live.lock:
            if paused and live.state == "running":
                live.resume.clear()
                live.state = "paused"
            elif not paused and live.state == "paused":
                live.state = "running"
                live.resume.set()

    def stop(self, live: Live) -> None:
        with live.lock:
            if live.busy:
                live.state = "stopped"
            live.resume.set()

    def status(self, live: Live, since: int = 0) -> dict[str, Any]:
        with live.lock:
            out: dict[str, Any] = {"session_id": live.id, "state": live.state, "error": live.error,
                                   "expires_in": round(max(live.expires - time.monotonic(), 0))}  # fmt: skip
            sim = live.simulation
            if sim:
                out["snapshot"] = sim.snapshot(since)
                if sim.finished:
                    out["truth"] = sim.reveal()
        return out

    def require(self, live: Live) -> SimulationSession:
        if live.simulation is None:
            raise ApiError(409, "session_starting", "The simulation is still starting.")
        return live.simulation

    def _record(self, live: Live) -> None:
        """Store the outcome and drift events of a run, never its individual transactions."""
        sim = live.simulation
        try:
            with live.lock, self.factory() as s, s.begin():
                run = s.get(db.SimulationRun, live.run_id)
                if run is None:
                    return
                run.status, run.finished_at = live.state, datetime.now(UTC)
                if sim:
                    snap = sim.snapshot(len(sim.series))
                    keys = ("processed", "alerts", "confirmed_frauds", "static", "adaptive", "promotions")
                    run.summary = {
                        **{k: snap[k] for k in keys},
                        "truth": sim.reveal() if sim.finished else None,
                    }
                    monitor = getattr(sim.adaptive, "monitor", None)
                    if monitor:
                        self.persist_events(s, monitor.events, live.run_id)
        except Exception:
            log.exception("could not record simulation %s", live.id)

    def shutdown(self) -> None:
        for s in list(self._live.values()):
            self.stop(s)
