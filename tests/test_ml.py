"""ML behaviour: leakage, serialisation, drift detection, adaptation, registry, explanations."""

import json

import numpy as np
import pytest

from sentinel.drift.monitor import SPECS, DetectorConfig, DriftMonitor, SignalMonitor
from sentinel.evaluation.drift_eval import detection_quality, recovery
from sentinel.evaluation.metrics import pr_auc
from sentinel.evaluation.prequential import enforce_capacity, prepare, run_prequential, warm_batch
from sentinel.explainability.explain import explain_batch, explain_by_occlusion
from sentinel.features.engine import FeatureEngine
from sentinel.feedback.scheduler import LabelDelay
from sentinel.inference.strategies import (
    HybridStrategy,
    OnlineStrategy,
    StaticStrategy,
    Strategy,
    balanced_loss,
)
from sentinel.models.batch.baselines import resample_training
from sentinel.models.batch.xgb import BatchModel, train_batch_model
from sentinel.models.online.river_models import KINDS, OnlineModel
from sentinel.registry.registry import (
    JsonStore,
    ModelRecord,
    ModelRegistry,
    RegistryError,
    load_artifact,
    sha256,
)
from sentinel.retraining.champion import PromotionCriteria, RetrainConfig, challenge, holdout_start, judge
from sentinel.risk.decision import CostModel
from sentinel.simulation.generator import StreamConfig, generate_stream
from sentinel.simulation.session import WARMUP, SessionConfig, SimulationSession


# -- temporal integrity --------------------------------------------------------------------
class Spy(Strategy):
    """Checks the runner's contract from the inside."""

    name = "spy"

    def __init__(self, ps):
        super().__init__()
        self.ps, self.scored, self.learned = ps, 0, []

    def predict(self, X):
        assert np.array_equal(X, self.ps.X[self.ps.start + self.scored :][: len(X)])
        self.scored += len(X)
        return np.full(len(X), 0.01)

    def learn(self, b):
        k = np.searchsorted(self.ps.ts, b.ts, side="left")
        assert (k < self.ps.start + self.scored).all(), "learned from an unscored transaction"
        assert (self.ps.label_ts[k] <= b.now).all(), "label used before it arrived"
        assert np.isfinite(b.p).all()
        self.learned += k.tolist()


def test_runner_tests_before_it_trains(sudden):
    spy = Spy(sudden)
    run_prequential(sudden, spy)
    assert spy.scored == len(sudden.y) - sudden.start
    assert len(spy.learned) == len(set(spy.learned)) > 8_000
    w = warm_batch(sudden)
    assert w.ts.max() < sudden.ts[sudden.start]


def test_future_labels_cannot_change_past_predictions(sudden):
    """Flip every label after a cut: scores before the cut must stay bit-identical."""
    from dataclasses import replace

    cut = sudden.start + 3_000
    y = sudden.y.copy()
    y[cut:] = 1 - y[cut:]
    a = run_prequential(sudden, HybridStrategy(seed=1, unlabelled_monitoring=False))
    b = run_prequential(replace(sudden, y=y), HybridStrategy(seed=1, unlabelled_monitoring=False))
    assert np.array_equal(a.p[:3_000], b.p[:3_000])
    assert not np.array_equal(a.p[3_000:], b.p[3_000:])


def test_label_features_wait_for_label_arrival():
    cfg = StreamConfig(4_000, seed=5)
    late = prepare(cfg, LabelDelay(10_000))
    k = 12  # merchant_fraud_rate stays at its prior when no label has arrived
    assert np.unique(late.X[:, k]).size == 1
    assert np.unique(prepare(cfg, LabelDelay(1)).X[:, k]).size > 10


def test_training_and_serving_features_agree(champion):
    session = SimulationSession(SessionConfig(n_transactions=2_000, label_delay_hours=72, seed=4), champion)
    session.step(300)
    engine = FeatureEngine()
    stream = generate_stream(session.stream_config)
    for i in range(WARMUP):
        engine.process(stream.record(i))
        engine.observe_label(stream.record(i)["merchant_id"], int(stream.labels[i]))
    offline = [engine.process(stream.record(i)) for i in range(WARMUP, WARMUP + 300)]
    assert np.array_equal(np.array(offline, np.float32), session.X[WARMUP : WARMUP + 300])


def test_resampling_only_touches_what_it_is_given(rng):
    X, y = rng.normal(size=(2_000, 4)), (rng.random(2_000) < 0.05).astype(int)
    for method in ("smote", "undersample"):
        Xr, yr = resample_training(X, y, method)
        assert 0.12 < yr.mean() < 0.2
        assert y.mean() < 0.08 and len(Xr) == len(yr)


# -- models --------------------------------------------------------------------------------
def test_batch_model_round_trip_and_reproducibility(sudden, small_model):
    X = sudden.X[:500]
    raw = small_model.to_bytes()
    restored = BatchModel.from_bytes(raw)
    assert np.allclose(restored.predict(X), small_model.predict(X), atol=1e-7)
    assert restored.policy == small_model.policy
    w = warm_batch(sudden)
    assert np.array_equal(train_batch_model(w.X, w.y, w.amount).predict(X), small_model.predict(X))
    p = small_model.predict(sudden.X)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()


def test_batch_model_rejects_other_feature_versions(small_model):
    d = json.loads(small_model.to_bytes())
    d["feature_version"] = "fv0"
    with pytest.raises(ValueError, match="features"):
        BatchModel.from_bytes(json.dumps(d).encode())


@pytest.mark.parametrize("kind", KINDS)
def test_online_model_checkpoint_continues_identically(sudden, kind):
    a = OnlineModel(kind, seed=2)
    for x, y in zip(sudden.X[:2_500], sudden.y[:2_500], strict=True):
        a.learn_one(x, y)
    raw = a.to_bytes()
    b = OnlineModel.from_bytes(raw, sha256(raw))
    for x, y in zip(sudden.X[2_500:3_000], sudden.y[2_500:3_000], strict=True):
        assert a.predict_one(x) == b.predict_one(x)
        a.learn_one(x, y)
        b.learn_one(x, y)
    assert a.version == b.version == f"{kind}-online-u3000"
    p = a.predict(sudden.X[3_000:3_300])
    assert ((p > 0) & (p < 1)).all()


def test_corrupt_checkpoint_is_refused_before_unpickling():
    raw = OnlineModel("logistic").to_bytes()
    with pytest.raises(ValueError, match="checksum"):
        OnlineModel.from_bytes(raw[:-1] + b"x", sha256(raw))


def test_prior_correction_keeps_the_natural_scale(rng):
    X, y = rng.normal(size=(12_000, 20)), (rng.random(12_000) < 0.05).astype(int)
    model = OnlineModel("logistic", neg_keep=0.2)
    for x, t in zip(X, y, strict=True):
        model.learn_one(x, t)
    assert model.predict(X[:500]).mean() == pytest.approx(0.05, abs=0.02)


def test_balanced_loss_prefers_the_calibrated_model(rng):
    truth = rng.beta(0.3, 12, 40_000)
    y = (rng.random(40_000) < truth).astype(int)
    odds = truth / (1 - truth) * 20
    assert balanced_loss(truth, y).sum() < balanced_loss(odds / (1 + odds), y).sum()


# -- drift ---------------------------------------------------------------------------------
def test_signal_monitor_detects_a_shift_and_ignores_stationarity(rng):
    def alarms(after):
        mon = SignalMonitor(SPECS["fraud_miss"], DetectorConfig())
        rates = [0.2] * 150 + [after] * 100
        return [i for i, r in enumerate(rates) if mon.update(float(rng.random() < r))]

    detected = [alarms(0.9) for _ in range(20)]
    assert sum(any(150 <= i for i in a) for a in detected) >= 18
    assert sum(len(alarms(0.2)) for _ in range(20)) <= 2


def _run_monitor(scenario, model, unlabelled=False, n=36_000):
    ps = prepare(StreamConfig(n, seed=8, scenario=scenario, intensity=1.0, onset=0.5), LabelDelay(0))
    mon = DriftMonitor(model_version=model.version, unlabelled=unlabelled)
    p = model.predict(ps.X)
    for i in range(n):
        if unlabelled:
            mon.observe_prediction(ps.X[i], float(p[i]), ps.ts[i], i)
        mon.observe_label(int(ps.y[i]), float(p[i]), model.policy.review_threshold, ps.ts[i], i)
    return mon, ps.stream.truth.onset_indices[0]


def test_event_kinds_match_the_injected_drift(champion):
    mon, onset = _run_monitor("sudden", champion)
    kinds = {e.kind for e in mon.events if e.sample >= onset}
    assert {"suspected_concept_drift", "performance_degradation"} <= kinds
    assert not [e for e in mon.events if e.sample < onset and e.signal == "fraud_miss"]
    mon, onset = _run_monitor("prior", champion)
    assert any(e.kind == "prior_probability_drift" and e.sample >= onset for e in mon.events)
    assert all(e.labelled for e in mon.events)


def test_covariate_drift_is_not_reported_as_degradation(champion):
    mon, onset = _run_monitor("covariate", champion, unlabelled=True)
    late = [e for e in mon.events if e.sample >= onset]
    assert any(e.kind == "covariate_drift" and not e.labelled for e in late)
    assert not any(e.signal == "fraud_miss" for e in late)
    report = {r["feature"]: r for r in mon.feature_report()}
    assert report["is_online"]["psi"] > report["hour_sin"]["psi"]
    e = late[0].to_dict()
    assert {"timestamp", "detector", "magnitude", "severity", "action", "status"} <= e.keys()


def test_detection_quality_matches_alarms_to_onsets():
    q = detection_quality([50, 120, 130, 900], [100, 500], 0, 1000, horizon=300)
    assert (q["detected"], q["missed"], q["mean_delay"], q["false_alarms"]) == (1, 1, 20.0, 2)


def test_recovery_measurement():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.05).astype(int)
    p = np.clip(0.8 * y + rng.random(20_000) * 0.3, 0, 1)
    p[8_000:12_000] = rng.random(4_000)
    r = recovery(y, p, 8_000)
    assert r["degraded"] and r["recovered"] and 4_000 <= r["recovery"] <= 7_000


# -- adaptation and promotion --------------------------------------------------------------
def test_adaptation_beats_a_frozen_model_after_concept_drift(sudden, small_model):
    onset = sudden.stream.truth.onset_indices[0] - sudden.start
    static = run_prequential(sudden, StaticStrategy("static", small_model, small_model.policy))
    hybrid = HybridStrategy(seed=0, unlabelled_monitoring=False)
    adaptive = run_prequential(sudden, hybrid)
    after = slice(onset + 1_500, None)
    assert pr_auc(adaptive.y[after], adaptive.p[after]) > 1.5 * pr_auc(static.y[after], static.p[after])
    assert hybrid.monitor.events and hybrid.log


def test_online_strategy_runs(sudden):
    r = run_prequential(sudden, OnlineStrategy("arf", "arf", n_models=5))
    assert pr_auc(r.y, r.p) > 5 * r.y.mean()


def test_inferior_challenger_is_rejected(sudden, small_model, rng):
    w = warm_batch(sudden)
    noise = train_batch_model(rng.permutation(w.X), w.y, w.amount, version="noise")
    s = slice(0, sudden.start)
    r = judge(
        small_model, noise, sudden.X[s], sudden.y[s], sudden.amount[s], PromotionCriteria(), CostModel()
    )
    assert not r.accepted and "PR-AUC" in r.reasons[0]
    same = judge(
        small_model, small_model, sudden.X[s], sudden.y[s], sudden.amount[s], PromotionCriteria(), CostModel()
    )
    assert not same.accepted, "an equal model must not displace the champion"


def test_challenge_requires_enough_labels(sudden, small_model):
    r = challenge(small_model, sudden.X[:300], sudden.y[:300], sudden.amount[:300], cfg=RetrainConfig(),
                  criteria=PromotionCriteria(), cost=CostModel(), version="x")  # fmt: skip
    assert not r.accepted and r.model is None


def test_holdout_is_the_newest_part():
    y = np.zeros(1_000, int)
    y[::20] = 1
    assert 700 <= holdout_start(y, 10) <= 900


# -- registry ------------------------------------------------------------------------------
def _registry(tmp_path):
    reg = ModelRegistry(JsonStore(tmp_path / "r.json"))
    for v in ("v1", "v2"):
        reg.register(ModelRecord(v, "xgboost", checksum=sha256(v.encode()), trained_at=v))
        reg.submit(v)
    return reg


def test_registry_lifecycle_and_rollback(tmp_path):
    reg = _registry(tmp_path)
    reg.promote("v1", "first")
    reg.promote("v2", "better")
    assert reg.champion().version == "v2" and reg.get("v1").state == "archived"
    reg.rollback("v1", "latency regression")
    assert reg.champion().version == "v1" and reg.get("v2").state == "archived"
    assert reg.get("v1").history[-1]["reason"] == "rollback: latency regression"
    assert sum(r.state == "champion" for r in reg.list()) == 1


def test_registry_refuses_invalid_transitions(tmp_path):
    reg = _registry(tmp_path)
    reg.reject("v2", "worse")
    for bad in (lambda: reg.promote("v2", "x"), lambda: reg.rollback("v1", "x"), lambda: reg.get("nope"),
                lambda: reg.register(ModelRecord("v1", "xgboost", checksum="x"))):  # fmt: skip
        with pytest.raises(RegistryError):
            bad()
    (tmp_path / "a").write_bytes(b"tampered")
    with pytest.raises(RegistryError, match="checksum"):
        load_artifact(tmp_path / "a", sha256(b"original"))


# -- explanations --------------------------------------------------------------------------
def test_treeshap_is_additive_and_matches_the_shap_package(sudden, champion):
    import shap

    X = sudden.X[:50]
    ours = champion.contributions(X)
    theirs = shap.TreeExplainer(champion.booster)
    assert np.allclose(ours[:, :-1], theirs.shap_values(X), atol=1e-3)
    e = explain_batch(champion, X[0], top=20)
    assert sum(c["contribution"] for c in e["contributions"]) + e["base_value"] == pytest.approx(
        e["raw_log_odds"], abs=2e-2
    )


def test_occlusion_reports_no_effect_for_reference_values():
    e = explain_by_occlusion(
        lambda X: 1 / (1 + np.exp(-X[:, 0])), np.r_[2.0, np.zeros(19)], np.zeros(20), "m"
    )
    assert e["contributions"][0]["contribution"] == pytest.approx(2.0, abs=1e-4)
    assert all(c["contribution"] == 0 for c in e["contributions"][1:]) and e["additive"] is False


# -- session -------------------------------------------------------------------------------
def test_session_runs_end_to_end(champion):
    """Replay -> predict -> drift -> detect -> delayed labels -> challenge -> recovery."""
    s = SimulationSession(
        SessionConfig(n_transactions=12_000, scenario="sudden", intensity=1.0, seed=5), champion
    )
    before = champion.to_bytes()
    with pytest.raises(RuntimeError):
        s.reveal()
    while s.step(100):
        pass
    snap = s.snapshot()
    json.dumps(snap, allow_nan=False)
    truth = s.reveal()
    assert snap["processed"] == 12_000 and truth["detection"]["detected"] == 1
    assert snap["challenges"] and all(c["reasons"] for c in snap["challenges"])
    assert snap["feedback"]["labels"] > 9_000 and snap["feedback"]["corrected"] > 0
    late = snap["series"][-1]
    assert late["adaptive_pr_auc"] > late["static_pr_auc"]
    assert champion.to_bytes() == before, "a session must never modify the shared champion"
    e = s.explain(WARMUP + 100)
    assert e["champion"]["method"] == "treeshap" and e["served"]["method"] == "occlusion"


def test_session_is_reproducible_and_validates(champion):
    def run():
        s = SimulationSession(SessionConfig(n_transactions=2_000, seed=11), champion)
        while s.step(77):
            pass
        return s.p[1, WARMUP:]

    assert np.array_equal(run(), run())
    for bad in (
        {"n_transactions": 10**6},
        {"label_delay_hours": 1e4},
        {"strategy": "oracle"},
        {"onset": 1.5},
    ):
        with pytest.raises(ValueError):
            SessionConfig(**bad)


def test_capacity_limits_reviews_per_block():
    d = np.ones(2_000, int)
    assert enforce_capacity(d, 0.03).sum() == 60 and d.sum() == 2_000
