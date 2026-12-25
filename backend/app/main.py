"""Application factory: ``uvicorn backend.app.main:app``."""

from __future__ import annotations

import logging
import resource
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse
from sqlalchemy import select, text
from starlette.exceptions import HTTPException

from backend.app.api.routes import router
from backend.app.config.settings import Settings, get_settings
from backend.app.database import models as db
from backend.app.database.session import build_engine, purge, session_factory
from backend.app.security.guards import SECURITY_HEADERS, ApiError, RateLimiter, digest
from backend.app.services.production import ProductionService
from backend.app.services.simulations import SimulationManager
from sentinel import __version__

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("sentinel")
_MAINTENANCE_SECONDS = 3_600


def error(status: int, code: str, message: str, details: Any = None, headers=None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, "details": details}}, status, headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    engine = build_engine(settings.sqlalchemy_url)
    factory = session_factory(engine)
    production = ProductionService(settings)
    stop = threading.Event()

    def maintenance() -> None:
        while not stop.wait(_MAINTENANCE_SECONDS):
            try:
                with factory() as s, s.begin():
                    purge(s, settings)
                    with production.lock:
                        report = production.monitor.feature_report()
                    keys = ("feature", "psi", "js", "wasserstein", "ks", "level")
                    s.add_all(db.DriftMetric(**{k: r[k] for k in keys}) for r in report)
                    perf = production.performance(s)
                    if perf["labels"]:
                        s.add(db.ModelPerformance(
                            model_version=production.champion.version, labels=perf["labels"], frauds=perf["frauds"],
                            pr_auc=perf["champion_pr_auc"], recall=perf["recall"], precision=perf["precision"],
                            total_cost=perf["cost"]["total_cost"],
                        ))  # fmt: skip
            except Exception:
                log.exception("maintenance failed")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        began = time.perf_counter()
        if settings.sqlalchemy_url.startswith("sqlite"):
            db.Base.metadata.create_all(engine)  # PostgreSQL is migrated by Alembic instead
        with factory() as s, s.begin():
            _bootstrap_admin(s, settings)
            production.load(s)
            purge(s, settings)
        threading.Thread(target=maintenance, daemon=True, name="maintenance").start()
        app.state.ready = True
        log.info("ready in %.1f s with champion %s", time.perf_counter() - began, production.champion.version)
        yield
        stop.set()
        app.state.simulations.shutdown()
        if production.online.n_seen > production._saved_updates:
            with factory() as s, s.begin():
                production.checkpoint(s, force=True)
        engine.dispose()

    app = FastAPI(
        title="SentiNel API", version=__version__, lifespan=lifespan,
        description="Fraud evolves. Intelligence adapts. Research prototype on simulated data; "
        "not a certified banking system. Never submit real payment data.",
    )  # fmt: skip
    app.state.settings, app.state.factory = settings, factory
    app.state.production, app.state.limiter = production, RateLimiter()
    app.state.simulations = SimulationManager(
        settings, factory, lambda: production.champion, production._persist_events
    )
    app.state.explanations, app.state.ready = {}, False
    app.state.requests: dict[tuple[str, int], int] = {}  # type: ignore[misc]
    started = datetime.now(UTC)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        length = request.headers.get("content-length", "0")
        if not length.isdigit() or int(length) > settings.max_body_bytes:
            return error(413, "body_too_large", f"Bodies are limited to {settings.max_body_bytes} bytes.")
        if request.method == "POST" and "transfer-encoding" in request.headers:
            return error(411, "length_required", "Send a Content-Length header.")
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        key = (request.method, response.status_code)
        app.state.requests[key] = app.state.requests.get(key, 0) + 1
        return response

    app.add_middleware(
        CORSMiddleware, allow_origins=settings.origins, allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "X-Session-Id", "X-Session-Token"], max_age=600,
    )  # fmt: skip
    app.include_router(router)

    @app.exception_handler(ApiError)
    async def on_api_error(_: Request, exc: ApiError):
        return error(exc.status, exc.code, exc.message, exc.details, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def on_invalid(_: Request, exc: RequestValidationError):
        details = [{"field": ".".join(map(str, e["loc"][1:])), "problem": e["msg"]} for e in exc.errors()]
        return error(422, "validation_error", "The request is not valid.", details)

    @app.exception_handler(HTTPException)
    async def on_http(_: Request, exc: HTTPException):
        return error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def on_unexpected(_: Request, exc: Exception):
        log.exception("unhandled error", exc_info=exc)
        return error(500, "internal_error", "Something went wrong. The error has been logged.")

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    @app.get("/health", tags=["Operations"])
    def health() -> dict[str, Any]:
        """Liveness: the process answers. Dependencies are checked by /ready."""
        return {"status": "ok", "version": __version__, "started_at": started}

    @app.get("/ready", tags=["Operations"])
    def ready():
        try:
            with factory() as s:
                s.execute(text("select 1"))
            database = "ok"
        except Exception:
            database = "unavailable"
        loaded = app.state.ready
        body = {
            "ready": database == "ok" and loaded,
            "database": database,
            "database_engine": engine.dialect.name,
            "champion": production.champion.version if loaded else None,
            "online_model": production.online.version if loaded else None,
            "online_state": production.restored_from,
            "last_checkpoint": production.checkpoint_at.isoformat() if production.checkpoint_at else None,
            "active_simulations": app.state.simulations.active,
            "simulation_slots": settings.max_sessions,
        }
        return JSONResponse(body, 200 if body["ready"] else 503)

    @app.get("/metrics", tags=["Operations"], response_class=PlainTextResponse)
    def metrics() -> str:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        lines = [
            "# TYPE sentinel_http_requests_total counter",
            *(f'sentinel_http_requests_total{{method="{m}",status="{c}"}} {n}' for (m, c), n in sorted(app.state.requests.items())),
            "# TYPE sentinel_peak_memory_bytes gauge", f"sentinel_peak_memory_bytes {rss}",
            "# TYPE sentinel_active_simulations gauge", f"sentinel_active_simulations {app.state.simulations.active}",
            "# TYPE sentinel_online_updates_total counter",
            f"sentinel_online_updates_total {production.online.n_seen if app.state.ready else 0}",
        ]  # fmt: skip
        return "\n".join(lines) + "\n"

    return app


def _bootstrap_admin(session, settings: Settings) -> None:
    if settings.admin_api_key is None:
        return
    key = settings.admin_api_key.get_secret_value()
    if len(key) < 24:
        raise RuntimeError("SENTINEL_ADMIN_API_KEY must have at least 24 characters")
    user = session.scalar(select(db.User).where(db.User.name == "admin"))
    if user is None:
        session.add(db.User(name="admin", role="admin", api_key_hash=digest(key)))
    else:
        user.api_key_hash = digest(key)  # rotating the variable rotates the key


app = create_app()
