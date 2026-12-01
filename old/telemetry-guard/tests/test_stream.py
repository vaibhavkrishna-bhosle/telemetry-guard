"""Receiver stream state: causal normalization, context baseline, replay search,
and parity between whole-stream (training) and incremental (serving) use."""

import numpy as np
import pytest

from src import simulate
from src.preprocess import causal_normalize, fit_stream_scaler
from src.stream import MIN_CONTEXT, StreamBuffer, stream_views

N_CH = 3
W = 64


def _noise_stream(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None]
    return 2.0 * np.sin(2 * np.pi * t / 5000.0 + np.arange(N_CH)) + rng.normal(0, 0.15, (n, N_CH))


def _buffer(**kw):
    return StreamBuffer(np.zeros(N_CH), np.full(N_CH, 2.25), window_size=W, **kw)


def test_causal_normalize_never_uses_future_samples():
    vals = np.array([[1.0], [np.nan], [np.nan], [5.0]])
    z, last = causal_normalize(vals, np.zeros(1), np.ones(1))
    assert z[:, 0].tolist() == [1.0, 1.0, 1.0, 5.0]  # forward fill, not interpolation towards 5
    assert last[0] == 5.0


def test_append_deduplicates_overlapping_windows():
    raw = _noise_stream(200)
    buf = _buffer()
    buf.append(raw[0:64], t_start=0)
    buf.append(raw[16:80], t_start=16)
    assert len(buf) == 80
    assert np.allclose(buf.z, raw[:80] / 2.25)


def test_missing_samples_are_masked_and_forward_filled():
    raw = _noise_stream(100)
    raw[50:60, 1] = np.nan
    raw[70:75, 2] = 0.0
    buf = _buffer()
    buf.append(raw, t_start=0)
    assert buf.missing[50:60, 1].all() and buf.missing[70:75, 2].all()
    assert buf.missing.sum() == 15
    assert np.all(buf.z[50:60, 1] == buf.z[49, 1])


def test_context_baseline_removes_slow_level():
    raw = _noise_stream(600) + 4.0  # big constant offset
    buf = _buffer()
    buf.append(raw, t_start=0)
    view = buf.view(400)
    assert view.has_context
    assert np.abs(np.median(view.z_rel, axis=0)).max() < 0.3
    assert np.abs(np.median(view.z, axis=0)).min() > 1.0


def test_no_context_at_stream_start():
    buf = _buffer()
    buf.append(_noise_stream(W), t_start=0)
    view = buf.view(0)
    assert not view.has_context and MIN_CONTEXT > 0


def test_replay_of_one_channel_at_arbitrary_offset_is_found():
    raw = _noise_stream(3000)
    raw[2000:2050, 1] = raw[777:827, 1]  # 50-sample copy, not window aligned
    buf = _buffer()
    buf.append(raw, t_start=0)
    view = buf.view(1992)
    assert view.replay[1]["matched_frac"] > 0
    assert view.replay[0]["matched_frac"] == 0 and view.replay[2]["matched_frac"] == 0
    assert view.replay[1]["lag"] == 2000 - 777


def test_fresh_noise_is_never_flagged_as_replay():
    raw = _noise_stream(6000, seed=3)
    views = stream_views(raw, np.zeros(N_CH), np.full(N_CH, 2.25), window_size=W, stride=16)
    assert max(v.replay_frac for v in views) == 0.0


def test_frozen_segments_are_not_replay_evidence():
    raw = _noise_stream(2000)
    raw[500:600, 0] = 1.0
    raw[1500:1600, 0] = 1.0  # identical flat stretch: stuck sensor, not a copy
    buf = _buffer()
    buf.append(raw, t_start=0)
    assert buf.view(1520).replay[0]["matched_frac"] == 0.0


def test_whole_stream_and_incremental_views_are_identical():
    df = simulate.generate_telemetry(n_steps=2500, seed=5)
    cols = [c for c in df.columns if c.startswith("ch_")]
    _, mean, unit = fit_stream_scaler(df, cols)
    raw = df[cols].to_numpy()
    offline = stream_views(raw, mean, unit, window_size=W, stride=16)
    live = StreamBuffer(mean, unit, window_size=W)
    for i, v in enumerate(offline):
        live.append(raw[v.t_start:v.t_start + W], t_start=v.t_start)
        if i % 7:
            continue
        online = live.view(v.t_start)
        assert np.allclose(online.z_rel, v.z_rel)
        assert online.replay_frac == pytest.approx(v.replay_frac)


def test_view_outside_buffer_raises():
    buf = _buffer()
    buf.append(_noise_stream(100), t_start=0)
    with pytest.raises(ValueError):
        buf.view(80)


def test_history_is_trimmed_to_capacity():
    buf = _buffer(max_history=500)
    buf.append(_noise_stream(2000), t_start=0)
    assert len(buf) <= 500 and buf.t0 == 2000 - len(buf)
