"""Request and response contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

Category = Literal[
    "grocery", "restaurant", "fuel", "retail", "electronics", "jewellery", "digital_goods",
    "gaming", "travel", "money_transfer",
]  # fmt: skip
Identifier = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:\-]+$")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TransactionIn(Strict):
    """Pseudonymous identifiers only. Never send card numbers or other payment credentials."""

    transaction_id: str = Identifier
    timestamp: AwareDatetime
    customer_id: str = Identifier
    merchant_id: str = Identifier
    merchant_category: Category
    amount: float = Field(ge=0, le=1_000_000, allow_inf_nan=False)
    is_online: bool = False
    device_id: str = Field("unknown", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:\-]+$")
    lat: float = Field(0.0, ge=-90, le=90)
    lon: float = Field(0.0, ge=-180, le=180)

    @model_validator(mode="after")
    def no_card_numbers(self) -> TransactionIn:
        for name in ("transaction_id", "customer_id", "merchant_id", "device_id"):
            digits = getattr(self, name).replace("-", "")
            if digits.isdigit() and 13 <= len(digits) <= 19 and _luhn(digits):
                raise ValueError(f"{name} looks like a payment card number; use a pseudonym")
        return self

    def as_record(self) -> dict[str, Any]:
        return {**self.model_dump(), "timestamp": self.timestamp.timestamp()}


def _luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


class PredictIn(Strict):
    transaction: TransactionIn
    history: list[TransactionIn] = Field(default_factory=list, max_length=50)
    """Earlier transactions of the customer, used to compute behavioural features."""


class BatchPredictIn(Strict):
    items: list[PredictIn] = Field(min_length=1)


class PredictionOut(BaseModel):
    prediction_id: str
    transaction_id: str
    fraud_probability: float
    risk_score: float
    decision: Literal["approve", "review", "block"]
    model_version: str
    online_probability: float = Field(description="Shadow score of the online model; it does not decide.")
    online_version: str
    review_threshold: float
    block_threshold: float
    latency_ms: float
    created_at: datetime


class TransactionOut(BaseModel):
    transaction_id: str
    timestamp: datetime
    customer_id: str
    merchant_id: str
    merchant_category: str
    amount: float
    is_online: bool
    prediction: PredictionOut | None = None
    feedback: Literal["pending", "fraud", "legitimate"] = "pending"


class Page[T](BaseModel):
    items: list[T]
    total: int
    limit: int
    offset: int


class FeedbackIn(Strict):
    label: Literal[0, 1]
    kind: Literal["verified", "review", "correction"] = "verified"


class FeedbackOut(BaseModel):
    transaction_id: str
    outcome: Literal["new", "corrected", "duplicate"]
    label: int
    model_updated: bool
    online_version: str
    drift_events: int


class RetrainIn(Strict):
    trigger: Literal["manual", "drift", "performance", "schedule"] = "manual"
    reason: str = Field(min_length=3, max_length=300)


class ReasonIn(Strict):
    reason: str = Field(min_length=3, max_length=300)


class SimulationIn(Strict):
    n_transactions: int = Field(15_000, ge=2_000, le=30_000)
    scenario: Literal["none", "sudden", "gradual", "incremental", "recurring", "prior", "covariate"] = (
        "sudden"
    )
    onset: float = Field(0.4, ge=0.1, le=0.9)
    intensity: float = Field(0.8, ge=0, le=1)
    fraud_rate: float = Field(0.02, ge=0.005, le=0.1)
    label_delay_hours: float = Field(6, ge=0, le=72)
    correction_rate: float = Field(0.05, ge=0, le=0.3)
    strategy: Literal["hybrid", "online_forest", "retrain_only"] = "hybrid"
    sensitivity: float = Field(1.0, ge=0.25, le=4)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    speed: int = Field(400, ge=20, le=5_000, description="Target transactions per second")


class DriftIn(Strict):
    scenario: Literal["none", "sudden", "gradual", "incremental", "recurring", "prior", "covariate"]
    intensity: float = Field(0.8, ge=0, le=1)


class SessionOut(BaseModel):
    session_id: str
    token: str = Field(description="Secret for this session. Send it as X-Session-Token.")
    expires_at: datetime
