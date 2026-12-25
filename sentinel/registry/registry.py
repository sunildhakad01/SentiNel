"""Model lifecycle: candidate -> challenger -> champion -> archived, with rollback.

The registry holds metadata and enforces transitions. Where that metadata is stored is the
job of a small ``Store``: a JSON file in CI, PostgreSQL in the backend.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

STATES = ("candidate", "challenger", "champion", "rejected", "archived")
TRANSITIONS = {
    "candidate": {"challenger", "rejected"},
    "challenger": {"champion", "rejected"},
    "champion": {"archived"},
    "archived": {"champion"},  # rollback
    "rejected": set(),
}


class RegistryError(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class ModelRecord:
    version: str
    kind: str
    state: str = "candidate"
    artifact_uri: str = ""
    checksum: str = ""
    trained_at: str = ""
    dataset_version: str = ""
    feature_version: str = ""
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    criteria: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Store(Protocol):
    def load(self) -> dict[str, dict[str, Any]]: ...
    def save(self, records: dict[str, dict[str, Any]]) -> None: ...


class JsonStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)

    def load(self) -> dict[str, dict[str, Any]]:
        return json.loads(self.path.read_text())["models"] if self.path.exists() else {}

    def save(self, records: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent)
        with os.fdopen(fd, "w") as f:
            json.dump({"models": records}, f, indent=2)
        os.chmod(tmp, 0o644)
        os.replace(tmp, self.path)  # readers never see a half-written file


class ModelRegistry:
    def __init__(self, store: Store, now: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self.store, self._now = store, now

    def _records(self) -> dict[str, ModelRecord]:
        return {k: ModelRecord(**v) for k, v in self.store.load().items()}

    def _save(self, records: dict[str, ModelRecord]) -> None:
        self.store.save({k: v.to_dict() for k, v in records.items()})

    def _move(self, r: ModelRecord, state: str, reason: str) -> None:
        if state not in TRANSITIONS[r.state]:
            raise RegistryError(f"{r.version}: {r.state} -> {state} is not allowed")
        r.history.append({"at": self._now().isoformat(), "from": r.state, "to": state, "reason": reason})
        r.state = state

    def list(self) -> list[ModelRecord]:
        return sorted(self._records().values(), key=lambda r: r.trained_at, reverse=True)

    def get(self, version: str) -> ModelRecord:
        try:
            return self._records()[version]
        except KeyError:
            raise RegistryError(f"unknown model version {version!r}") from None

    def champion(self) -> ModelRecord | None:
        return next((r for r in self._records().values() if r.state == "champion"), None)

    def register(self, record: ModelRecord) -> ModelRecord:
        records = self._records()
        if record.version in records:
            raise RegistryError(f"version {record.version!r} already exists; versions are immutable")
        if record.state != "candidate" or not record.checksum:
            raise RegistryError("a new record must be a candidate with an artifact checksum")
        records[record.version] = record
        self._save(records)
        return record

    def submit(self, version: str, reason: str = "submitted for evaluation") -> ModelRecord:
        return self._transition(version, "challenger", reason)

    def reject(self, version: str, reason: str) -> ModelRecord:
        return self._transition(version, "rejected", reason)

    def _transition(self, version: str, state: str, reason: str) -> ModelRecord:
        records = self._records()
        if version not in records:
            raise RegistryError(f"unknown model version {version!r}")
        self._move(records[version], state, reason)
        self._save(records)
        return records[version]

    def promote(self, version: str, reason: str) -> ModelRecord:
        """Make a challenger the champion and archive the current one, in a single save."""
        return self._install(version, reason, "challenger")

    def rollback(self, version: str, reason: str) -> ModelRecord:
        """Reinstate an archived champion."""
        return self._install(version, f"rollback: {reason}", "archived")

    def _install(self, version: str, reason: str, required: str) -> ModelRecord:
        records = self._records()
        if version not in records:
            raise RegistryError(f"unknown model version {version!r}")
        target = records[version]
        if target.state != required:
            raise RegistryError(f"{version} is {target.state}; expected {required}")
        for r in records.values():
            if r.state == "champion":
                self._move(r, "archived", f"replaced by {version}")
        self._move(target, "champion", reason)
        self._save(records)
        return target


def load_artifact(path: Path | str, checksum: str) -> bytes:
    data = Path(path).read_bytes()
    if sha256(data) != checksum:
        raise RegistryError(f"checksum mismatch for {path}")
    return data
