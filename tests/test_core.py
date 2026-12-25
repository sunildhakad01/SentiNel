"""Unit tests: generator, features, metrics, calibration, risk, validation and feedback."""

import numpy as np
import pytest
from sklearn import metrics as sk

from sentinel.data.validation import DuplicateFilter, ValidationError, validate_transaction
from sentinel.drift import statistics as st
from sentinel.evaluation import metrics as m
from sentinel.features.engine import FEATURE_NAMES, FeatureEngine
from sentinel.feedback.scheduler import FeedbackScheduler, LabelDelay, LabelEvent
from sentinel.models.calibration.calibrators import (
    IsotonicCalibrator,
    PlattCalibrator,
    calibrator_from_dict,
)
from sentinel.risk.decision import APPROVE, BLOCK, REVIEW, CostModel, Policy, optimise_policy, risk_score
from sentinel.simulation.generator import SCENARIOS, StreamConfig, generate_stream


# -- generator -----------------------------------------------------------------------------
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_stream_is_deterministic_and_chronological(scenario):
    cfg = StreamConfig(5_000, seed=9, scenario=scenario)
    a, b = generate_stream(cfg), generate_stream(cfg)
    assert len(a) == 5_000
    assert all(np.array_equal(a.columns[k], b.columns[k]) for k in a.columns)
    assert (np.diff(a.columns["timestamp"]) >= 0).all()
    assert 0.01 < a.labels[:2_700].mean() < 0.04
    assert "label" not in a.record(0) and "is_fraud" not in a.record(0)


def _digital_fraud_probability(scenario):
    """P(fraud | small online digital purchase from a new device), before and after onset."""
    s = generate_stream(StreamConfig(120_000, seed=1, scenario=scenario, onset=0.5))
    c = s.columns
    region = (c["device"] >= 1_000_000) & c["online"] & np.isin(c["category"], [6, 7]) & (c["amount"] < 40)
    late = np.arange(len(s)) >= (s.truth.onset_indices or [60_000])[0]
    return s.labels[region & ~late].mean(), s.labels[region & late].mean()


def test_sudden_scenario_changes_the_conditional_label_distribution():
    before, after = _digital_fraud_probability("sudden")
    assert before < 0.1 and after > 0.5


def test_covariate_scenario_keeps_the_conditional_label_distribution():
    before, after = _digital_fraud_probability("covariate")
    assert abs(after - before) < 0.06


def test_prior_scenario_changes_prevalence():
    s = generate_stream(StreamConfig(20_000, seed=1, scenario="prior", onset=0.5))
    k = s.truth.onset_indices[0]
    assert s.labels[k:].mean() > 3.5 * s.labels[:k].mean()
    assert not s.truth.is_concept_drift


# -- features ------------------------------------------------------------------------------
def tx(i=0, ts=1_767_225_600.0, amount=50.0, customer="C1", **kw):
    return {
        "transaction_id": f"t{i}", "timestamp": ts, "customer_id": customer, "merchant_id": "M1",
        "merchant_category": "grocery", "amount": amount, "is_online": False, "device_id": "D1",
        "lat": 45.0, "lon": 5.0, **kw,
    }  # fmt: skip


def test_feature_values():
    e = FeatureEngine()
    for i in range(4):
        e.process(tx(i, ts=1_767_225_600.0 + i * 600, amount=50))
    f = dict(zip(FEATURE_NAMES, e.compute(tx(9, ts=1_767_225_600.0 + 2400, amount=200, device_id="D9", lat=46)), strict=True))  # fmt: skip
    assert f["amount_ratio"] == pytest.approx(4.0)
    assert f["count_1h"] == 4 and f["count_24h"] == 4
    assert f["new_device"] == 1 and f["is_night"] == 1
    assert np.expm1(f["geo_distance_log"]) == pytest.approx(111, abs=2)
    assert f["is_weekend"] == 0  # 1 January 2026 was a Thursday


def test_features_never_use_the_future():
    """Features of a prefix are identical whether or not later transactions exist."""
    records = list(generate_stream(StreamConfig(3_000, seed=2)).records())
    full, prefix = FeatureEngine(), FeatureEngine()
    a = [full.process(r) for r in records][:1_500]
    b = [prefix.process(r) for r in records[:1_500]]
    assert a == b


def test_compute_has_no_side_effects_and_excludes_the_current_transaction():
    e = FeatureEngine()
    e.process(tx(0))
    q = tx(1, ts=1_767_225_700.0)
    assert e.compute(q) == e.compute(q)
    assert dict(zip(FEATURE_NAMES, e.compute(q), strict=True))["count_1h"] == 1


def test_labels_affect_features_only_after_arrival_and_corrections_replace():
    e = FeatureEngine()
    k = FEATURE_NAMES.index("merchant_fraud_rate")
    base = e.compute(tx())[k]
    e.observe_label("M1", 1)
    raised = e.compute(tx())[k]
    e.observe_label("M1", 0, previous=1)
    assert raised > base > e.compute(tx())[k]


def test_customer_memory_is_bounded():
    e = FeatureEngine(max_customers=10)
    for i in range(50):
        e.observe(tx(i, customer=f"C{i}"))
    assert len(e._customers) == 10


# -- metrics -------------------------------------------------------------------------------
def test_metrics_match_scikit_learn(rng):
    y = (rng.random(4_000) < 0.05).astype(int)
    p = np.round(np.clip(0.3 * y + rng.random(4_000) * 0.7, 0, 1), 2)  # with ties
    flagged = p > 0.6
    assert m.pr_auc(y, p) == pytest.approx(sk.average_precision_score(y, p))
    assert m.roc_auc(y, p) == pytest.approx(sk.roc_auc_score(y, p))
    t = m.threshold_metrics(y, flagged)
    assert t["f1"] == pytest.approx(sk.f1_score(y, flagged))
    assert t["mcc"] == pytest.approx(sk.matthews_corrcoef(y, flagged))
    assert t["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(y, flagged))
    fpr, tpr, _ = sk.roc_curve(y, p, drop_intermediate=False)
    assert m.recall_at_fpr(y, p, 0.1) == pytest.approx(tpr[fpr <= 0.1].max())
    assert np.isnan(m.pr_auc(np.zeros(5), np.ones(5)))


# -- calibration and risk ------------------------------------------------------------------
@pytest.mark.parametrize("cls", [PlattCalibrator, IsotonicCalibrator])
def test_calibration_improves_and_round_trips(cls, rng):
    truth = rng.beta(1, 20, 20_000)
    y = (rng.random(20_000) < truth).astype(int)
    distorted = truth * 6 / (truth * 6 + 1 - truth)
    c = cls().fit(distorted, y)
    out = c.transform(distorted)
    assert m.expected_calibration_error(y, out) < 0.25 * m.expected_calibration_error(y, distorted)
    assert (out >= 0).all() and (out <= 1).all()
    assert np.allclose(calibrator_from_dict(c.to_dict()).transform(distorted), out)


def test_risk_score_is_bounded_and_monotone():
    s = risk_score(np.linspace(0, 1, 500))
    assert s.min() == 0 and s.max() == 100 and (np.diff(s) >= 0).all()


def test_cost_breakdown_by_hand():
    c = CostModel()
    out = c.breakdown([1, 1, 0, 0, 1], [100, 100, 100, 10, 50], [APPROVE, REVIEW, BLOCK, REVIEW, BLOCK])
    assert out["fraud_loss"] == pytest.approx(95 + 9.5)
    assert out["false_decline_cost"] == pytest.approx(15)
    assert out["review_cost"] == pytest.approx(8)
    assert out["total_cost"] == pytest.approx(sum(v for k, v in out.items() if k != "total_cost"))


def test_policy_decisions_and_validation():
    assert Policy(0.2, 0.7).decide([0.1, 0.2, 0.69, 0.7]).tolist() == [APPROVE, REVIEW, REVIEW, BLOCK]
    with pytest.raises(ValueError):
        Policy(0.8, 0.2)


def test_optimised_policy_beats_default_and_respects_capacity(rng):
    y = (rng.random(8_000) < 0.03).astype(int)
    p = np.clip(rng.beta(1, 30, 8_000) + y * rng.beta(2, 3, 8_000), 0, 1)
    amount, c = rng.gamma(2, 40, 8_000), CostModel()
    best = optimise_policy(y, p, amount, c)
    cost = lambda q: c.breakdown(y, amount, q.decide(p))["total_cost"]  # noqa: E731
    assert cost(best) <= cost(Policy())
    assert (best.decide(p) == REVIEW).mean() <= c.review_capacity + 1e-3


# -- validation and feedback ---------------------------------------------------------------
def test_validation_reports_every_problem():
    with pytest.raises(ValidationError) as e:
        validate_transaction(tx(amount=-5, merchant_category="casino", lat=float("nan")))
    assert len(e.value.problems) == 3
    with pytest.raises(ValidationError, match="missing field: amount"):
        validate_transaction({**tx(), "amount": None})
    with pytest.raises(ValidationError, match="UTC offset"):
        validate_transaction(tx(ts="2026-01-01T00:00:00"))
    assert validate_transaction(tx(ts="2026-01-01T01:00:00+01:00"))["timestamp"] == 1_767_225_600.0


def test_duplicate_filter():
    f = DuplicateFilter(capacity=2)
    assert [f.is_duplicate(x) for x in "aabca"] == [False, True, False, False, False]


def test_labels_arrive_late_in_order_and_once():
    s = FeedbackScheduler(LabelDelay(6), seed=1)
    for i in range(200):
        s.submit(i, 1000.0 * i, i % 2)
    assert s.due(-1) == []
    events = s.due(1e12)
    assert [e.arrival for e in events] == sorted(e.arrival for e in events)
    assert all(e.arrival > 1000.0 * e.index for e in events)
    assert {s.apply(e) for e in events} == {"new"}
    assert {s.apply(e) for e in events} == {"duplicate"}


def test_corrections_are_applied_once():
    s = FeedbackScheduler(LabelDelay(6, correction_rate=1.0), seed=1)
    s.submit(0, 0.0, 1)
    first, second = s.due(1e12)
    assert (first.label, second.label, second.kind) == (0, 1, "correction")
    assert [s.apply(first), s.apply(second), s.apply(second)] == ["new", "corrected", "duplicate"]
    assert s.apply(LabelEvent(9.0, 0, 0, "verified")) == "duplicate"


# -- drift statistics ----------------------------------------------------------------------
def test_distribution_measures(rng):
    a, b = rng.normal(size=5_000), rng.normal(size=5_000)
    same, moved = st.compare(a, b), st.compare(a, b + 1)
    assert same["level"] == "stable" and moved["level"] == "major"
    assert moved["wasserstein"] == pytest.approx(1.0, abs=0.08)
    assert same["ks_p"] > 0.001 > moved["ks_p"]
    assert 0 <= same["js"] < moved["js"] <= 1
    binary = st.compare(rng.random(3_000) < 0.1, rng.random(3_000) < 0.5)
    assert binary["level"] == "major"
    assert st.psi(np.ones(100), np.ones(100)) == 0
