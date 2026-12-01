"""Tests for the model layer: StatisticalDetector, RuleLayer, and
FusionClassifier (fit/predict + the standalone weighted_fusion heuristic),
all exercised on small synthetic arrays.
"""

import numpy as np
import pytest

from src.models.fusion import FusionClassifier, weighted_fusion
from src.models.rule_layer import RuleLayer
from src.models.statistical import StatisticalDetector

WINDOW_SIZE = 32
N_CHANNELS = 4
CHANNEL_NAMES = [f"ch_{i}" for i in range(N_CHANNELS)]


# --------------------------------------------------------------------------
# StatisticalDetector
# --------------------------------------------------------------------------


def _normal_windows(n_windows, seed=0, window_size=WINDOW_SIZE, n_channels=N_CHANNELS):
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0, scale=1.0, size=(n_windows, window_size, n_channels))


def test_statistical_detector_fit_returns_self():
    det = StatisticalDetector()
    result = det.fit(_normal_windows(50, seed=1))
    assert result is det


def test_statistical_detector_score_shape_and_range():
    det = StatisticalDetector().fit(_normal_windows(50, seed=1))
    X = _normal_windows(10, seed=2)
    scores = det.score(X)

    assert scores.shape == (10,)
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)
    assert np.all(np.isfinite(scores))


def test_statistical_detector_scores_anomalies_higher_than_normal():
    train = _normal_windows(200, seed=1)
    det = StatisticalDetector().fit(train)

    normal_test = _normal_windows(20, seed=3)
    # Anomalous windows: large constant offset far outside the fitted
    # normal baseline's distribution.
    anomalous_test = _normal_windows(20, seed=4) + 20.0

    normal_scores = det.score(normal_test)
    anomalous_scores = det.score(anomalous_test)

    assert anomalous_scores.mean() > normal_scores.mean()


def test_statistical_detector_score_before_fit_raises():
    det = StatisticalDetector()
    with pytest.raises(RuntimeError):
        det.score(_normal_windows(5, seed=5))


def test_statistical_detector_diagnose():
    det = StatisticalDetector().fit(_normal_windows(50, seed=1))
    X = _normal_windows(1, seed=2)
    diag = det.diagnose(X[0])
    assert "score" in diag
    assert "raw_score" in diag
    assert "mean_abs_z" in diag
    assert "max_abs_z" in diag
    assert "ewma_score" in diag
    assert "per_channel_mean_z" in diag
    assert len(diag["per_channel_mean_z"]) == N_CHANNELS


# --------------------------------------------------------------------------
# RuleLayer
# --------------------------------------------------------------------------


def test_rule_layer_score_shape_and_range_no_history():
    layer = RuleLayer()
    X = _normal_windows(10, seed=6)
    scores = layer.score(X, CHANNEL_NAMES)

    assert scores.shape == (10,)
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)
    assert np.all(np.isfinite(scores))


def test_rule_layer_score_handles_missing_history_gracefully():
    layer = RuleLayer()
    X = _normal_windows(5, seed=7)
    # Should not raise even though no history buffer is supplied.
    scores = layer.score(X, CHANNEL_NAMES, history=None)
    assert scores.shape == (5,)


def test_rule_layer_flags_out_of_range_values_higher():
    layer = RuleLayer()
    calm = np.zeros((5, WINDOW_SIZE, N_CHANNELS))
    wild = np.zeros((5, WINDOW_SIZE, N_CHANNELS))
    wild[:, WINDOW_SIZE // 2, :] = 500.0  # implausible spike well outside normal z-range

    calm_scores = layer.score(calm, CHANNEL_NAMES)
    wild_scores = layer.score(wild, CHANNEL_NAMES)

    assert wild_scores.mean() > calm_scores.mean()


def test_rule_layer_replay_detection_flags_near_duplicate_window():
    layer = RuleLayer()
    rng = np.random.default_rng(8)
    history = rng.normal(size=(5, WINDOW_SIZE, N_CHANNELS))

    replayed = history[0:1].copy()  # exact duplicate of a history window

    replay_score = layer.score(replayed, CHANNEL_NAMES, history=history)
    no_history_score = layer.score(replayed, CHANNEL_NAMES, history=None)

    # With history supplied, an exact replay should score at least as
    # suspicious as with no history/replay signal available at all.
    assert replay_score[0] >= no_history_score[0]


def test_rule_layer_diagnose():
    layer = RuleLayer()
    wild = np.zeros((WINDOW_SIZE, N_CHANNELS))
    wild[WINDOW_SIZE // 2, 0] = 50.0
    diag = layer.diagnose(wild, CHANNEL_NAMES)
    assert "score" in diag
    assert "range_triggered" in diag
    assert diag["range_triggered"] is True
    assert "jump_triggered" in diag
    assert diag["jump_triggered"] is True



# --------------------------------------------------------------------------
# FusionClassifier
# --------------------------------------------------------------------------


def _synthetic_fusion_data(n_per_class=30, seed=0):
    """Build stat_scores/seq_probs/proto_scores/y that are cleanly separable
    per class, so a fitted FusionClassifier should recover them well above
    chance on held-out data generated the same way.
    """
    rng = np.random.default_rng(seed)
    stat_scores, seq_probs, proto_scores, y = [], [], [], []

    class_profiles = {
        0: dict(stat=0.05, seq=(0.9, 0.05, 0.05), proto=0.05),  # normal
        1: dict(stat=0.6, seq=(0.1, 0.8, 0.1), proto=0.2),  # fault
        2: dict(stat=0.7, seq=(0.05, 0.15, 0.8), proto=0.85),  # attack
    }

    for label, profile in class_profiles.items():
        for _ in range(n_per_class):
            stat_scores.append(np.clip(profile["stat"] + rng.normal(scale=0.03), 0, 1))
            probs = np.array(profile["seq"]) + rng.normal(scale=0.02, size=3)
            probs = np.clip(probs, 1e-3, None)
            probs = probs / probs.sum()
            seq_probs.append(probs)
            proto_scores.append(np.clip(profile["proto"] + rng.normal(scale=0.03), 0, 1))
            y.append(label)

    idx = rng.permutation(len(y))
    stat_scores = np.array(stat_scores)[idx]
    seq_probs = np.array(seq_probs)[idx]
    proto_scores = np.array(proto_scores)[idx]
    y = np.array(y)[idx]
    return stat_scores, seq_probs, proto_scores, y


def test_fusion_classifier_fit_returns_self():
    stat_scores, seq_probs, proto_scores, y = _synthetic_fusion_data(seed=1)
    fusion = FusionClassifier()
    result = fusion.fit(stat_scores, seq_probs, proto_scores, y)
    assert result is fusion


def test_fusion_classifier_predict_shapes_and_confidence_range():
    stat_scores, seq_probs, proto_scores, y = _synthetic_fusion_data(seed=1)
    fusion = FusionClassifier().fit(stat_scores, seq_probs, proto_scores, y)

    test_stat, test_seq, test_proto, test_y = _synthetic_fusion_data(seed=2)
    labels, confidence = fusion.predict(test_stat, test_seq, test_proto)

    n = len(test_y)
    assert labels.shape == (n,)
    assert confidence.shape == (n,)
    assert set(np.unique(labels)).issubset({0, 1, 2})
    assert np.all(confidence >= 0.0)
    assert np.all(confidence <= 1.0 + 1e-8)


def test_fusion_classifier_learns_well_separated_synthetic_classes():
    stat_scores, seq_probs, proto_scores, y = _synthetic_fusion_data(n_per_class=40, seed=1)
    fusion = FusionClassifier().fit(stat_scores, seq_probs, proto_scores, y)

    test_stat, test_seq, test_proto, test_y = _synthetic_fusion_data(n_per_class=40, seed=2)
    labels, _ = fusion.predict(test_stat, test_seq, test_proto)

    accuracy = float(np.mean(labels == test_y))
    assert accuracy > 0.8


def test_fusion_classifier_predict_before_fit_raises():
    fusion = FusionClassifier()
    stat_scores = np.array([0.1, 0.2])
    seq_probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    proto_scores = np.array([0.1, 0.9])
    with pytest.raises(RuntimeError):
        fusion.predict(stat_scores, seq_probs, proto_scores)


# --------------------------------------------------------------------------
# weighted_fusion (standalone heuristic)
# --------------------------------------------------------------------------


def test_weighted_fusion_low_scores_are_normal():
    assert weighted_fusion(stat_score=0.0, seq_score=0.0, proto_score=0.0) == "normal"


def test_weighted_fusion_high_proto_and_seq_are_attack():
    # fused = 0.35*0.7 + 0.45*0.9 + 0.20*0.9 = 0.245+0.405+0.18 = 0.83 (>=0.35)
    # proto_score>0.60 and seq_score>0.50 -> attack
    result = weighted_fusion(stat_score=0.7, seq_score=0.9, proto_score=0.9)
    assert result == "attack"


def test_weighted_fusion_moderate_scores_default_to_fault():
    # fused above the 0.35 cutoff, but proto/seq condition for "attack" not met.
    result = weighted_fusion(stat_score=0.6, seq_score=0.6, proto_score=0.1)
    assert result == "fault"


def test_weighted_fusion_matches_formula_boundary():
    # fused = 0.35*0.35 + 0.45*0.35 + 0.20*0.35 = 0.35 exactly -> not < 0.35
    # proto_score (0.35) not > 0.60 -> falls through to "fault"
    result = weighted_fusion(stat_score=0.35, seq_score=0.35, proto_score=0.35)
    assert result == "fault"


# --------------------------------------------------------------------------- #
# Extensions: behaviour features in fusion, calibration, stream replay scores
# --------------------------------------------------------------------------- #


def test_fusion_with_extra_features_and_calibrated_probabilities():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 3, size=n)
    stat = rng.uniform(0, 1, n)
    seq = rng.dirichlet(np.ones(3), size=n)
    rule = rng.uniform(0, 1, n)
    extra = np.column_stack([y + rng.normal(0, 0.3, n), rng.normal(size=n)])
    fusion = FusionClassifier(n_estimators=60).fit(stat, seq, rule, y, extra=extra)
    proba = fusion.predict_proba(stat, seq, rule, extra)
    assert proba.shape == (n, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    labels, conf = fusion.predict(stat, seq, rule, extra)
    assert (labels == y).mean() > 0.8
    assert np.allclose(conf, proba.max(axis=1))
    with pytest.raises(ValueError):
        fusion.predict(stat, seq, rule)  # missing the extra columns it was trained with


def test_rule_layer_uses_precomputed_replay_scores():
    layer = RuleLayer()
    X = np.random.default_rng(0).normal(size=(2, WINDOW_SIZE, N_CHANNELS))
    base = layer.score(X, CHANNEL_NAMES)
    with_replay = layer.score(X, CHANNEL_NAMES, replay_scores=np.array([0.0, 1.0]))
    assert with_replay[0] == pytest.approx(base[0])
    assert with_replay[1] == pytest.approx(base[1] + 0.30)
    with pytest.raises(ValueError):
        layer.score(X, CHANNEL_NAMES, replay_scores=np.array([1.0]))
