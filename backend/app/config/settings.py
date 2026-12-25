"""Runtime configuration, read from environment variables prefixed with ``SENTINEL_``."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SENTINEL_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    environment: str = "development"
    database_url: SecretStr = SecretStr("sqlite:///./sentinel.db")
    admin_api_key: SecretStr | None = None
    """Creates the administrator on startup. Without it, administrative endpoints refuse everyone."""
    cors_origins: str = "http://localhost:5173,http://localhost:4173"
    artifact_dir: Path = ROOT / "artifacts" / "champion"
    trust_proxy: bool = False
    """Read the client address from X-Forwarded-For. Enable only behind a trusted proxy."""

    github_repository: str | None = None
    github_token: SecretStr | None = None
    """Fine-grained token with Actions write access to this repository only."""
    github_ref: str = "main"
    retrain_cooldown_hours: float = 6
    retrain_min_labels: int = 500

    max_sessions: int = 3
    session_ttl_minutes: float = 15
    max_simulation_transactions: int = 20_000
    max_batch: int = 100
    requests_per_minute: int = 240
    predictions_per_minute: int = 60
    simulations_per_hour: int = 12
    max_body_bytes: int = 256_000

    retention_days: int = Field(default=30, ge=1)
    demo_retention_hours: int = Field(default=24, ge=1)
    checkpoint_every: int = 200
    """Online updates between checkpoints; one is also written on shutdown."""

    @property
    def sqlalchemy_url(self) -> str:
        url = self.database_url.get_secret_value()
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix) :]
        return url

    @property
    def origins(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
