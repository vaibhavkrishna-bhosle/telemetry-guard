"""Tests for src.preprocess: LABELS constant, clean_and_normalize, and
make_windows (shape + window-level severity-priority labeling correctness
on a small, hand-built example).
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocess import LABELS, clean_and_normalize, make_windows

CHANNEL_COLS = ["ch_0", "ch_1"]


def test_labels_constant():
    assert LABELS == ["normal", "fault", "attack"]


def _tiny_df():
    """20 steps, 2 channels, hand-crafted labels so each 5-step block under
    window_size=5/stride=5 exercises a different case of the
    attack > fault > normal severity-priority rule:

      steps  0- 4: all normal              -> window label normal
      steps  5- 9: one fault step           -> window label fault
      steps 10-14: fault steps + one attack -> window label attack
      steps 15-19: all attack               -> window label attack
    """
    n = 20
    labels = (
        ["normal"] * 5
        + ["normal", "normal", "fault", "normal", "normal"]
        + ["fault", "fault", "normal", "attack", "normal"]
        + ["attack"] * 5
    )
    assert len(labels) == n

    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "t": np.arange(n),
            "ch_0": rng.normal(size=n),
            "ch_1": rng.normal(size=n),
            "label": labels,
        }
    )
    return df


def test_make_windows_shapes():
    df = _tiny_df()
    X, y, t_index = make_windows(df, CHANNEL_COLS, window_size=5, stride=5)
    assert X.shape == (4, 5, 2)
    assert y.shape == (4,)
    assert t_index.shape == (4,)
    assert X.dtype.kind == "f"


def test_make_windows_start_indices():
    df = _tiny_df()
    _, _, t_index = make_windows(df, CHANNEL_COLS, window_size=5, stride=5)
    assert list(t_index) == [0, 5, 10, 15]


def test_make_windows_severity_priority_labeling():
    df = _tiny_df()
    _, y, _ = make_windows(df, CHANNEL_COLS, window_size=5, stride=5)
    # 0=normal, 1=fault, 2=attack (per src.preprocess.LABELS encoding)
    assert list(y) == [0, 1, 2, 2]


def test_make_windows_content_matches_source_rows():
    df = _tiny_df()
    X, _, t_index = make_windows(df, CHANNEL_COLS, window_size=5, stride=5)
    for i, start in enumerate(t_index):
        expected = df.loc[start : start + 5 - 1, CHANNEL_COLS].to_numpy(dtype=float)
        assert np.allclose(X[i], expected)


def test_make_windows_overlapping_stride_count_and_positions():
    df = _tiny_df()
    X, y, t_index = make_windows(df, CHANNEL_COLS, window_size=5, stride=2)
    expected_n = (len(df) - 5) // 2 + 1
    assert X.shape[0] == expected_n
    assert y.shape[0] == expected_n
    assert t_index[0] == 0
    assert t_index[1] == 2
    assert t_index[-1] == (expected_n - 1) * 2


def test_make_windows_all_normal_gives_normal_label():
    df = _tiny_df().iloc[:5].reset_index(drop=True)
    X, y, t_index = make_windows(df, CHANNEL_COLS, window_size=5, stride=5)
    assert X.shape[0] == 1
    assert y[0] == 0


def test_clean_and_normalize_fills_nans_and_preserves_shape():
    df = _tiny_df()
    df.loc[3, "ch_0"] = np.nan
    out = clean_and_normalize(df)

    assert len(out) == len(df)
    assert list(out["label"]) == list(df["label"])
    assert out[["ch_0", "ch_1"]].isna().sum().sum() == 0


def test_clean_and_normalize_scales_normal_rows_to_roughly_zero_mean_unit_std():
    n = 300
    rng = np.random.default_rng(1)
    ch0 = rng.normal(loc=10.0, scale=2.0, size=n)
    ch1 = rng.normal(loc=-5.0, scale=1.0, size=n)
    labels = ["normal"] * n
    # A handful of anomalous rows must not leak into the fitted scaler.
    labels[50] = "fault"
    ch0[50] = 1000.0
    labels[120] = "attack"
    ch1[120] = -500.0

    df = pd.DataFrame({"t": np.arange(n), "ch_0": ch0, "ch_1": ch1, "label": labels})
    out = clean_and_normalize(df)

    normal_mask = out["label"] == "normal"
    for col in ["ch_0", "ch_1"]:
        normal_vals = out.loc[normal_mask, col]
        assert abs(normal_vals.mean()) < 0.5
        assert abs(normal_vals.std() - 1.0) < 0.5


def test_clean_and_normalize_does_not_mutate_input():
    df = _tiny_df()
    original = df.copy(deep=True)
    clean_and_normalize(df)
    pd.testing.assert_frame_equal(df, original)


# --------------------------------------------------------------------------- #
# Leakage-free split / label-quality / streaming helpers
# --------------------------------------------------------------------------- #
from src.preprocess import (  # noqa: E402
    ambiguous_window_mask,
    chronological_split,
    fit_channel_scaler,
    fit_stream_scaler,
    missing_mask,
    window_anomaly_fraction,
)


def test_clean_and_normalize_uses_given_scaler():
    df = _tiny_df()
    cols = ["ch_0", "ch_1"]
    scaler = (cols, np.array([0.0, 0.0]), np.array([2.0, 2.0]))
    out = clean_and_normalize(df, scaler=scaler)
    assert np.allclose(out["ch_1"], df["ch_1"] / 2.0)


def test_chronological_split_gap_and_sizes():
    df = pd.DataFrame({"t": np.arange(1000), "ch_0": np.zeros(1000), "label": "normal"})
    train, test = chronological_split(df, test_frac=0.2, gap=64)
    assert len(test) == 200 and len(train) == 800 - 64
    assert test["t"].iloc[0] - train["t"].iloc[-1] == 65
    with pytest.raises(ValueError):
        chronological_split(df, test_frac=1.5)


def test_window_anomaly_fraction_and_ambiguity():
    labels = ["normal"] * 100
    labels[60:64] = ["fault"] * 4
    df = pd.DataFrame({"t": np.arange(100), "ch_0": np.zeros(100), "label": labels})
    frac = window_anomaly_fraction(df, window_size=32, stride=16)
    assert frac.tolist() == [0.0, 0.0, 4 / 32, 4 / 32, 0.0]
    assert ambiguous_window_mask(frac, 0.25).tolist() == [False, False, True, True, False]


def test_missing_mask_nan_and_zero():
    vals = np.array([[1.0, np.nan], [0.0, 2.0]])
    assert missing_mask(vals).tolist() == [[False, True], [True, False]]
    assert missing_mask(vals, zero_is_missing=False).tolist() == [[False, True], [False, False]]


def test_stream_scaler_unit_tracks_sensor_noise_not_signal_swing():
    rng = np.random.default_rng(0)
    t = np.arange(5000)
    big_swing = 10 * np.sin(t / 800) + rng.normal(0, 0.2, len(t))
    small_swing = 0.5 * np.sin(t / 800) + rng.normal(0, 0.2, len(t))
    df = pd.DataFrame({"t": t, "ch_0": big_swing, "ch_1": small_swing, "label": "normal"})
    _, _, std = fit_channel_scaler(df)
    _, _, unit = fit_stream_scaler(df)
    assert std[0] > 10 * std[1]  # global std mixes in the swing...
    assert unit[0] == pytest.approx(unit[1], rel=0.1)  # ...the noise unit does not
