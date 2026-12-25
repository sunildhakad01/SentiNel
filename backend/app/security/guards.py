"""Authentication, rate limiting, request size limits and security headers."""

from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections import OrderedDict, deque

from fastapi import Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.database.models import User


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: object = None, headers=None):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.details, self.headers = details, headers


def digest(secret: str) -> str:
    """Keys and tokens are long random strings, so a plain fast hash is sufficient."""
    return hashlib.sha256(secret.encode()).hexdigest()


def same(secret: str, stored_hash: str) -> bool:
    return hmac.compare_digest(digest(secret), stored_hash)


def authenticate(session: Session, key: str | None) -> str:
    """Return the administrator's name or raise."""
    if not key:
        raise ApiError(401, "authentication_required", "This operation needs an X-API-Key header.")
    user = session.scalar(select(User).where(User.api_key_hash == digest(key)))
    if user is None:
        raise ApiError(401, "invalid_api_key", "The API key is not valid.")
    if user.role != "admin":
        raise ApiError(403, "forbidden", "This operation needs the administrator role.")
    return user.name


def client_ip(request: Request, trust_proxy: bool) -> str:
    if trust_proxy and (forwarded := request.headers.get("x-forwarded-for")):
        return forwarded.split(",")[0].strip()[:64]
    return request.client.host if request.client else "unknown"


class RateLimiter:
    """Sliding-window limiter for one process, which is all that a free instance runs."""

    def __init__(self, max_keys: int = 5_000):
        self._hits: OrderedDict[tuple[str, str], deque[float]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_keys = max_keys

    def check(self, bucket: str, key: str, limit: int, window: float) -> None:
        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault((bucket, key), deque())
            self._hits.move_to_end((bucket, key))
            while hits and now - hits[0] >= window:
                hits.popleft()
            if len(hits) >= limit:
                wait = max(1, int(window - (now - hits[0])) + 1)
                raise ApiError(429, "rate_limited", f"Too many requests. Retry in {wait} s.",
                               headers={"Retry-After": str(wait)})  # fmt: skip
            hits.append(now)
            if len(self._hits) > self.max_keys:
                self._hits.popitem(last=False)


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
