"""Tests for the behaviour-signature analysis and verdict justification."""

import numpy as np
import pytest

from src.behaviour import (
    BEHAVIOUR_FEATURE_NAMES,
    BehaviourCalibration,
    analyze_behaviour,
    behaviour_features,
    build_verdict,
)

WINDOW_SIZE = 64
N_CHANNELS = 4
CHANNELS = [f"ch_{i}" for i in range(N_CHANNELS)]


def _normal(seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, WINDOW_SIZE)[:, None]
    level = rng.uniform(-1.0, 1.0, size=(1, N_CHANNELS))
    return level + 0.05 * np.sin(2 * np.pi * t) + rng.normal(0.0, 0.08, size=(WINDOW_SIZE, N_CHANNELS))


def _primary(Z, raw=None, history=None):
    return analyze_behaviour(Z, CHANNELS, raw_window=raw, history=history)


def test_normal_window_has_no_findings():
    result = _primary(_normal())
    assert result["label"] == "normal"
    assert result["findings"] == []


@pytest.mark.parametrize(
    "mutate, behaviour, label",
    [
        (lambda Z: Z.__setitem__((slice(None), 1), Z[0, 1]), "stuck_at", "fault"),
        (lambda Z: Z.__setitem__((slice(None), 0), Z[:, 0] + np.linspace(0, 2.0, WINDOW_SIZE)), "drift", "fault"),
        (lambda Z: Z.__setitem__((slice(None), 2), Z[:, 2] + np.random.default_rng(1).normal(0, 1.5, WINDOW_SIZE)), "noise_spike", "fault"),
        (lambda Z: Z.__setitem__((slice(None), 3), 6.0), "spoofing", "attack"),
        (lambda Z: Z.__setitem__((slice(None), 1), Z[:, 1] + 1.5 * np.sin(2 * np.pi * 14 * np.arange(WINDOW_SIZE) / WINDOW_SIZE)), "injection", "attack"),
    ],
)
def test_behaviours_are_identified(mutate, behaviour, label):
    Z = _normal(seed=3)
    mutate(Z)
    result = _primary(Z)
    assert result["primary_behaviour"] == behaviour
    assert result["label"] == label


def test_dropout_detected_from_raw_nans():
    Z = _normal(seed=4)
    raw = Z.copy()
    raw[:, 2] = np.nan
    result = _primary(Z, raw=raw)
    assert result["primary_behaviour"] == "dropout"
    assert result["label"] == "fault"


def test_replay_detected_against_history():
    previous = _normal(seed=5)
    current = _normal(seed=6)
    current[:, 0] = previous[:, 0]
    result = _primary(current, history=previous[None])
    assert result["primary_behaviour"] == "replay"
    assert result["label"] == "attack"


def test_fresh_window_is_not_mistaken_for_replay():
    history = np.stack([_normal(seed=s) for s in range(10, 30)])
    result = _primary(_normal(seed=99), history=history)
    assert not any(f["behaviour"] == "replay" for f in result["findings"])


def test_attack_takes_priority_over_fault():
    Z = _normal(seed=7)
    Z[:, 0] = Z[0, 0]  # stuck
    Z[:, 1] = 6.0  # spoofed
    result = _primary(Z)
    assert result["label"] == "attack"
    assert {f["category"] for f in result["findings"]} == {"fault", "attack"}


def test_verdict_label_and_confidence_are_the_models():
    """The served verdict is the calibrated fusion model's -- the number evaluate.py measures."""
    Z = _normal(seed=8)
    Z[:, 3] = 6.0
    verdict = build_verdict(_primary(Z), model_label="attack", model_confidence=0.83)
    assert verdict["label"] == "attack"
    assert verdict["confidence"] == pytest.approx(0.83)
    assert verdict["source"] == "model + behaviour evidence"
    assert verdict["agrees_with_behaviour"]
    assert "spoofing" in verdict["headline"]
    assert set(verdict["why_not"]) == {"normal", "fault"}


def test_verdict_reports_disagreement_with_behaviour_scan():
    Z = _normal(seed=8)
    Z[:, 3] = 6.0
    verdict = build_verdict(_primary(Z), model_label="fault", model_confidence=0.7)
    assert verdict["label"] == "fault"
    assert verdict["behaviour_label"] == "attack"
    assert not verdict["agrees_with_behaviour"]
    assert "rule-based scan alone points to ATTACK" in verdict["model_note"]


def test_verdict_without_evidence_is_flagged_for_review():
    verdict = build_verdict(_primary(_normal()), model_label="attack", model_confidence=0.95)
    assert verdict["label"] == "attack"
    assert verdict["source"] == "model"
    assert "analyst review" in verdict["summary"]


def test_clean_normal_verdict():
    verdict = build_verdict(_primary(_normal()), model_label="normal", model_confidence=0.97)
    assert verdict["label"] == "normal"
    assert verdict["agrees_with_behaviour"]
    assert set(verdict["why_not"]) == {"fault", "attack"}


def test_missing_mask_drives_dropout():
    Z = _normal(seed=9)
    mask = np.zeros_like(Z, dtype=bool)
    mask[:30, 1] = True
    result = analyze_behaviour(Z, CHANNELS, missing=mask)
    assert result["primary_behaviour"] == "dropout"


def test_stream_replay_evidence_drives_replay():
    replay = [{"matched_frac": 0.0, "best_mse": None, "lag": None, "best_ratio": None} for _ in CHANNELS]
    replay[2] = {"matched_frac": 0.5, "best_mse": 0.0, "lag": 640, "best_ratio": 0.0}
    result = analyze_behaviour(_normal(seed=10), CHANNELS, replay=replay)
    assert result["primary_behaviour"] == "replay"
    assert "640 step(s) earlier" in result["findings"][0]["evidence"]


def test_calibration_adapts_thresholds_to_channel_noise():
    rng = np.random.default_rng(0)
    quiet = rng.normal(0, 0.02, size=(200, WINDOW_SIZE, N_CHANNELS))
    noisy = rng.normal(0, 0.2, size=(200, WINDOW_SIZE, N_CHANNELS))
    cal_q, cal_n = BehaviourCalibration.fit(quiet), BehaviourCalibration.fit(noisy)
    assert cal_n.natural_jitter[0] > 5 * cal_q.natural_jitter[0]
    assert cal_n.hf_std[0] > cal_q.hf_std[0]
    # A round trip through JSON keeps the thresholds.
    assert BehaviourCalibration.from_dict(cal_n.to_dict()).hf_std == cal_n.hf_std
    # Noise that is normal for the noisy channel is not a finding under its calibration.
    sample = noisy[0]
    assert analyze_behaviour(sample, CHANNELS, calibration=cal_n)["findings"] == []


def test_behaviour_features_are_finite_and_order_invariant():
    Z = _normal(seed=11)
    Z[:, 0] = 6.0
    a = behaviour_features(_primary(Z))
    b = behaviour_features(_primary(Z[:, ::-1]))
    assert a.shape == (len(BEHAVIOUR_FEATURE_NAMES),)
    assert np.all(np.isfinite(a))
    assert np.allclose(a, b)
