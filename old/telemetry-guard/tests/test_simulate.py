"""Tests for src.simulate.generate_telemetry.

Covers: schema, determinism given a fixed seed, and rough label-ratio
adherence. These exercise the black-box contract in DESIGN.md, not any
particular internal injection strategy.
"""

import numpy as np
import pandas as pd

from src.simulate import generate_telemetry


def _channel_cols(n_channels):
    return [f"ch_{i}" for i in range(n_channels)]


def test_generate_telemetry_shape_and_columns():
    n_steps = 2000
    n_channels = 6
    df = generate_telemetry(n_steps=n_steps, n_channels=n_channels, seed=1)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == n_steps

    expected_cols = {"t", "label"} | set(_channel_cols(n_channels))
    assert expected_cols.issubset(set(df.columns))
    assert list(df["t"]) == list(range(n_steps))


def test_generate_telemetry_channel_count_respected():
    df = generate_telemetry(n_steps=500, n_channels=4, seed=2)
    for i in range(4):
        assert f"ch_{i}" in df.columns
    assert "ch_4" not in df.columns


def test_generate_telemetry_labels_are_valid_values():
    df = generate_telemetry(n_steps=3000, seed=7)
    assert set(df["label"].unique()) <= {"normal", "fault", "attack"}
    assert df["label"].isna().sum() == 0


def test_generate_telemetry_deterministic_given_seed():
    df1 = generate_telemetry(n_steps=1500, seed=42)
    df2 = generate_telemetry(n_steps=1500, seed=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_generate_telemetry_different_seeds_differ():
    df1 = generate_telemetry(n_steps=1500, seed=1)
    df2 = generate_telemetry(n_steps=1500, seed=2)
    channel_cols = _channel_cols(6)
    assert not np.allclose(
        df1[channel_cols].to_numpy(dtype=float),
        df2[channel_cols].to_numpy(dtype=float),
    )


def test_generate_telemetry_label_ratios_roughly_match_request():
    n_steps = 20000
    fault_ratio = 0.15
    attack_ratio = 0.15
    df = generate_telemetry(
        n_steps=n_steps, fault_ratio=fault_ratio, attack_ratio=attack_ratio, seed=42
    )
    counts = df["label"].value_counts(normalize=True)

    # Segment-based injection won't land exactly on the requested ratio;
    # use a generous tolerance band around the target.
    assert abs(counts.get("fault", 0.0) - fault_ratio) < 0.08
    assert abs(counts.get("attack", 0.0) - attack_ratio) < 0.08
    assert counts.get("normal", 0.0) > 0.4


def test_generate_telemetry_respects_small_n_steps():
    df = generate_telemetry(n_steps=50, seed=5)
    assert len(df) == 50


def test_inject_fault_and_attack_helpers():
    from src.simulate import ATTACK_PATTERNS, FAULT_PATTERNS, generate_single_window, inject_attack, inject_fault

    rng = np.random.default_rng(10)
    raw = rng.normal(loc=5.0, scale=1.0, size=(64, 4))

    # Test all fault patterns
    for pat in FAULT_PATTERNS:
        faulty = inject_fault(raw, pattern=pat, affected_channels=[0, 1], seed=42)
        assert faulty.shape == (64, 4)
        assert not np.array_equal(faulty[:, :2], raw[:, :2])
        assert np.array_equal(faulty[:, 2:], raw[:, 2:])

    # Test all attack patterns
    for pat in ATTACK_PATTERNS:
        attacked = inject_attack(raw, pattern=pat, affected_channels=[2], seed=42)
        assert attacked.shape == (64, 4)
        assert not np.array_equal(attacked[:, 2], raw[:, 2])
        assert np.array_equal(attacked[:, :2], raw[:, :2])

    # Test generate_single_window
    base, mod_norm, label = generate_single_window(window_size=32, n_channels=4, anomaly_type="normal", seed=1)
    assert base.shape == (32, 4)
    assert label == "normal"
    assert np.allclose(base, mod_norm)

    _, mod_fault, label_f = generate_single_window(window_size=32, n_channels=4, anomaly_type="fault", pattern="drift", seed=1)
    assert label_f == "fault"
    assert not np.allclose(base, mod_fault)

    _, mod_att, label_a = generate_single_window(window_size=32, n_channels=4, anomaly_type="attack", pattern="spoofing", seed=1)
    assert label_a == "attack"
    assert not np.allclose(base, mod_att)

