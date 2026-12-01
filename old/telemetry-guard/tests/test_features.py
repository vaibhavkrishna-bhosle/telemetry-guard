"""Tests for src.features: extract_features (per-window dict of features)
and extract_feature_matrix (one row per window, consistent columns).
"""

import numpy as np
import pandas as pd
import pytest

from src.features import extract_feature_matrix, extract_features


def _per_channel_keys(channel_names):
    keys = set()
    for ch in channel_names:
        for stat in ("mean", "std", "min", "max", "trend", "rms"):
            keys.add(f"{ch}_{stat}")
    return keys


def test_extract_features_returns_dict_with_expected_keys():
    channel_names = ["ch_0", "ch_1", "ch_2"]
    rng = np.random.default_rng(1)
    window = rng.normal(size=(32, len(channel_names)))

    feats = extract_features(window, channel_names)

    assert isinstance(feats, dict)
    expected = _per_channel_keys(channel_names)
    assert expected.issubset(set(feats.keys()))
    # At least one cross-channel feature beyond the per-channel stats.
    assert len(feats) > len(expected)


def test_extract_features_values_are_finite_numbers():
    channel_names = ["ch_0", "ch_1"]
    rng = np.random.default_rng(2)
    window = rng.normal(size=(16, len(channel_names)))

    feats = extract_features(window, channel_names)
    for key, value in feats.items():
        assert isinstance(value, (int, float, np.integer, np.floating)), key
        assert np.isfinite(value), key


def test_extract_features_sane_on_constant_window():
    channel_names = ["ch_0", "ch_1"]
    window = np.full((10, 2), 5.0)

    feats = extract_features(window, channel_names)

    assert feats["ch_0_mean"] == pytest.approx(5.0)
    assert feats["ch_0_std"] == pytest.approx(0.0, abs=1e-8)
    assert feats["ch_0_min"] == pytest.approx(5.0)
    assert feats["ch_0_max"] == pytest.approx(5.0)
    assert feats["ch_0_trend"] == pytest.approx(0.0, abs=1e-8)
    assert feats["ch_0_rms"] == pytest.approx(5.0)


def test_extract_features_trend_captures_direction():
    channel_names = ["ch_0"]
    rising = np.linspace(0.0, 10.0, 20).reshape(-1, 1)
    falling = np.linspace(10.0, 0.0, 20).reshape(-1, 1)

    rising_feats = extract_features(rising, channel_names)
    falling_feats = extract_features(falling, channel_names)

    assert rising_feats["ch_0_trend"] > 0
    assert falling_feats["ch_0_trend"] < 0


def test_extract_features_large_jump_count_reacts_to_a_spike():
    channel_names = ["ch_0"]
    calm = np.zeros((20, 1))
    calm_feats = extract_features(calm, channel_names)

    spiky = np.zeros((20, 1))
    spiky[10, 0] = 1000.0
    spiky_feats = extract_features(spiky, channel_names)

    jump_keys = [k for k in spiky_feats if "jump" in k.lower()]
    assert jump_keys, "expected a cross-channel large-jump-count feature"
    key = jump_keys[0]
    assert spiky_feats[key] >= calm_feats[key]
    assert spiky_feats[key] > 0


def test_extract_feature_matrix_shape_and_column_consistency():
    channel_names = ["ch_0", "ch_1", "ch_2"]
    n_windows, window_size = 7, 16
    rng = np.random.default_rng(3)
    X = rng.normal(size=(n_windows, window_size, len(channel_names)))

    fmat = extract_feature_matrix(X, channel_names)

    assert isinstance(fmat, pd.DataFrame)
    assert fmat.shape[0] == n_windows

    single = extract_features(X[0], channel_names)
    assert list(fmat.columns) == list(single.keys())


def test_extract_feature_matrix_rows_match_per_window_extraction():
    channel_names = ["ch_0", "ch_1"]
    rng = np.random.default_rng(4)
    X = rng.normal(size=(3, 12, len(channel_names)))

    fmat = extract_feature_matrix(X, channel_names)

    for i in range(3):
        expected = extract_features(X[i], channel_names)
        row = fmat.iloc[i].to_dict()
        for key, value in expected.items():
            assert row[key] == pytest.approx(value)
