"""Preprocessing: cleaning, normalization, and windowing.

See DESIGN.md (project root) for the full contract this module must satisfy.
LABELS is the single shared source of truth for label ordering/encoding --
import it from here everywhere else in the project (0=normal, 1=fault,
2=attack).
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

LABELS: List[str] = ["normal", "fault", "attack"]

# Priority for window-level severity labeling: higher index wins.
_LABEL_PRIORITY = {label: idx for idx, label in enumerate(LABELS)}
_LABEL_TO_CODE = {label: idx for idx, label in enumerate(LABELS)}

# Number of standard deviations beyond which a value is clipped as an
# extreme outlier during cleaning.
_CLIP_SIGMA = 10.0

# Raw samples that are exactly 0.0 are treated as "forced to zero" dropouts by
# default (the simulator's zeroed-dropout pattern). Set to False for real data
# where 0.0 is a legitimate reading.
ZERO_IS_MISSING = True


def _infer_channel_cols(df: pd.DataFrame) -> List[str]:
    """Return the ch_* columns present in df, in ch_0..ch_(N-1) order."""
    ch_cols = [c for c in df.columns if isinstance(c, str) and c.startswith("ch_")]
    ch_cols.sort(key=lambda c: int(c.split("_", 1)[1]))
    return ch_cols


def _clean_series(series: pd.Series) -> pd.Series:
    """Fill/interpolate NaNs in a single channel series (linear
    interpolation, then forward/backward fill, then 0 as a last resort so
    no NaNs survive)."""
    series = series.astype(float)
    series = series.interpolate(method="linear", limit_direction="both")
    series = series.ffill().bfill()
    return series.fillna(0.0)


def fit_channel_scaler(
    df: pd.DataFrame, channel_cols: Optional[List[str]] = None
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Fit the same per-channel (mean, std) that `clean_and_normalize` uses
    internally: NaNs interpolated/filled, outliers clipped to
    +/-`_CLIP_SIGMA` sigma, stats computed only on rows where
    label == 'normal' (post-clip). Exposed as a standalone helper so
    callers (e.g. train.py, when persisting a scaler artifact) can recover
    the exact fitted stats without re-deriving the formula.

    Returns (channel_cols, mean: np.ndarray, std: np.ndarray).
    """
    if channel_cols is None:
        channel_cols = _infer_channel_cols(df)

    if "label" in df.columns:
        normal_mask = df["label"] == "normal"
        if not normal_mask.any():
            normal_mask = pd.Series(True, index=df.index)
    else:
        normal_mask = pd.Series(True, index=df.index)

    means = np.empty(len(channel_cols), dtype=float)
    stds = np.empty(len(channel_cols), dtype=float)

    for i, col in enumerate(channel_cols):
        series = _clean_series(df[col])

        normal_vals = series[normal_mask]
        base_mean = float(normal_vals.mean()) if len(normal_vals) else float(series.mean())
        base_std = float(normal_vals.std(ddof=0)) if len(normal_vals) else float(series.std(ddof=0))
        if not np.isfinite(base_std) or base_std < 1e-8:
            base_std = 1.0
        if not np.isfinite(base_mean):
            base_mean = 0.0

        lo = base_mean - _CLIP_SIGMA * base_std
        hi = base_mean + _CLIP_SIGMA * base_std
        series = series.clip(lower=lo, upper=hi)

        normal_vals_clipped = series[normal_mask]
        mean = float(normal_vals_clipped.mean()) if len(normal_vals_clipped) else float(series.mean())
        std = float(normal_vals_clipped.std(ddof=0)) if len(normal_vals_clipped) else float(series.std(ddof=0))
        if not np.isfinite(std) or std < 1e-8:
            std = 1.0
        if not np.isfinite(mean):
            mean = 0.0

        means[i] = mean
        stds[i] = std

    return channel_cols, means, stds


def clean_and_normalize(
    df: pd.DataFrame,
    scaler: Optional[Tuple[List[str], np.ndarray, np.ndarray]] = None,
) -> pd.DataFrame:
    """Fill/interpolate NaNs, clip extreme outliers per channel, and
    z-score normalize each channel column. Scaler stats must be fit only
    on rows where label == 'normal' to avoid leaking anomaly statistics.

    Returns a new DataFrame with the same columns as `df`; channel columns
    are replaced by their cleaned/normalized values. Non-channel columns
    (t, label, ...) are passed through unchanged.

    ``scaler`` -- optional ``(channel_cols, mean, std)`` from
    :func:`fit_channel_scaler`. Pass the scaler fitted on the *training*
    portion when normalizing held-out data so no test statistics leak into
    the normalization. When omitted the scaler is fitted on ``df`` itself.
    """
    out = df.copy()
    channel_cols = _infer_channel_cols(out)

    if scaler is None:
        channel_cols, means, stds = fit_channel_scaler(out, channel_cols)
    else:
        channel_cols, means, stds = scaler
        means, stds = np.asarray(means, dtype=float), np.asarray(stds, dtype=float)

    for i, col in enumerate(channel_cols):
        series = _clean_series(out[col])
        mean, std = means[i], stds[i]
        lo = mean - _CLIP_SIGMA * std
        # Note: clip bounds here are expressed post-fit for consistency;
        # fit_channel_scaler already clipped when computing `mean`/`std`,
        # so re-clipping with the final stats keeps this single-pass and
        # numerically equivalent to the original two-stage clip+normalize.
        hi = mean + _CLIP_SIGMA * std
        series = series.clip(lower=lo, upper=hi)
        out[col] = (series - mean) / std

    return out


def make_windows(
    df: pd.DataFrame,
    channel_cols: List[str],
    window_size: int = 64,
    stride: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice the telemetry DataFrame into overlapping windows.

    Returns (X, y, t_index):
      X: np.ndarray[n_windows, window_size, n_channels]
      y: np.ndarray[n_windows] int labels 0/1/2 using the window-level
         severity priority rule: attack > fault > normal.
      t_index: np.ndarray[n_windows] start timestep of each window.
    """
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")

    n_rows = len(df)
    n_channels = len(channel_cols)

    if n_rows < window_size:
        return (
            np.empty((0, window_size, n_channels), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    values = df[channel_cols].to_numpy(dtype=np.float64)

    if "label" in df.columns:
        label_codes = df["label"].map(_LABEL_TO_CODE).to_numpy()
    else:
        label_codes = np.zeros(n_rows, dtype=np.int64)

    if "t" in df.columns:
        t_values = df["t"].to_numpy()
    else:
        t_values = np.arange(n_rows)

    starts = list(range(0, n_rows - window_size + 1, stride))
    n_windows = len(starts)

    X = np.empty((n_windows, window_size, n_channels), dtype=np.float64)
    y = np.empty((n_windows,), dtype=np.int64)
    t_index = np.empty((n_windows,), dtype=t_values.dtype)

    for i, start in enumerate(starts):
        end = start + window_size
        X[i] = values[start:end]
        # Window-level severity priority: attack > fault > normal.
        window_label_codes = label_codes[start:end]
        y[i] = int(window_label_codes.max()) if len(window_label_codes) else _LABEL_TO_CODE["normal"]
        t_index[i] = t_values[start]

    return X, y, t_index


# --------------------------------------------------------------------------- #
# Leakage-free splitting, label quality, and streaming-parity helpers.
# --------------------------------------------------------------------------- #


def chronological_split(
    df: pd.DataFrame, test_frac: float = 0.2, gap: int = 64
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a telemetry stream in time: the first ``1 - test_frac`` of rows
    train, the last ``test_frac`` test, with ``gap`` rows dropped in between.

    Windows overlap (stride < window_size), so a random window-level split
    puts near-identical windows on both sides of the split. Splitting the
    *stream* in time with a gap of at least one window guarantees no sample
    is shared and mirrors deployment (train on the past, predict the future).
    """
    if not 0.0 < test_frac < 1.0:
        raise ValueError("test_frac must be in (0, 1)")
    n = len(df)
    cut = int(round(n * (1.0 - test_frac)))
    train = df.iloc[: max(0, cut - gap)].reset_index(drop=True)
    test = df.iloc[cut:].reset_index(drop=True)
    return train, test


def window_anomaly_fraction(
    df: pd.DataFrame, window_size: int = 64, stride: int = 16
) -> np.ndarray:
    """Fraction of non-normal steps inside each window (same window starts
    as :func:`make_windows`)."""
    n_rows = len(df)
    if n_rows < window_size:
        return np.empty((0,), dtype=float)
    if "label" in df.columns:
        anomalous = (df["label"].to_numpy() != "normal").astype(float)
    else:
        anomalous = np.zeros(n_rows)
    csum = np.concatenate([[0.0], np.cumsum(anomalous)])
    starts = np.arange(0, n_rows - window_size + 1, stride)
    return (csum[starts + window_size] - csum[starts]) / window_size


def ambiguous_window_mask(
    anomaly_fraction: np.ndarray, min_anomaly_frac: float = 0.25
) -> np.ndarray:
    """True for windows whose label is unreliable: they carry *some*
    anomalous steps but fewer than ``min_anomaly_frac`` of the window.

    The safety-first window rule (any anomalous step makes the window
    anomalous) is kept for labeling, but windows with e.g. one fault step at
    the very edge teach a model that near-normal data is anomalous. Training
    excludes them; evaluation reports metrics with and without them, plus
    event-level metrics on the raw stream.
    """
    frac = np.asarray(anomaly_fraction, dtype=float)
    return (frac > 0.0) & (frac < min_anomaly_frac)


def missing_mask(values: np.ndarray, zero_is_missing: bool = ZERO_IS_MISSING) -> np.ndarray:
    """Boolean mask of missing raw samples (NaN, and exact 0.0 when
    ``zero_is_missing``). Normalization fills these in, so the mask is the
    only place a dropout stays visible to the models."""
    values = np.asarray(values, dtype=float)
    mask = ~np.isfinite(values)
    if zero_is_missing:
        mask |= values == 0.0
    return mask


def causal_normalize(
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    last_valid: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize raw samples the way a receiver can in real time.

    Missing samples are forward-filled from the last valid sample (never
    from the future, unlike whole-series interpolation), then values are
    clipped to +/-``_CLIP_SIGMA`` and z-scored. Training (whole stream) and
    serving (incremental) both call this, so both see identical numbers.

    Returns (z [n, c], last_valid_z [c]); the latter seeds the next call.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"expected (n_samples, n_channels), got {values.shape}")
    mean = np.asarray(mean, dtype=float)
    std = np.maximum(np.asarray(std, dtype=float), 1e-8)
    with np.errstate(invalid="ignore"):
        z = (values - mean) / std
    z[~np.isfinite(z)] = np.nan
    z = np.clip(z, -_CLIP_SIGMA, _CLIP_SIGMA)
    seed = np.zeros(values.shape[1]) if last_valid is None else np.asarray(last_valid, dtype=float)
    filled = pd.DataFrame(np.vstack([seed[None, :], z])).ffill().to_numpy()[1:]
    filled = np.nan_to_num(filled, nan=0.0)
    last = filled[-1].copy() if len(filled) else seed
    return filled, last


# Stream / model units: one unit = NOISE_UNITS x the channel's sensor noise.
# A global z-score mixes up "how far the signal swings over an orbit" with
# "how noisy the sensor is": a satellite whose calibration period covers only
# part of a slow cycle gets a small std, which inflates sensor noise in z-units
# and makes healthy telemetry look like a noise burst. Scaling by the robust
# step-to-step noise makes healthy noise the same size on every channel and
# satellite (~1/NOISE_UNITS), so detectors and thresholds transfer.
NOISE_UNITS = 15.0


def fit_stream_scaler(
    df: pd.DataFrame, channel_cols: Optional[List[str]] = None, noise_units: float = NOISE_UNITS
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Per-channel (mean, unit) for the streaming receiver.

    ``mean`` is the normal-row mean (as in :func:`fit_channel_scaler`);
    ``unit`` is ``noise_units`` x the robust sensor-noise std, estimated from
    first differences of consecutive normal, non-missing samples
    (MAD / 0.6745 / sqrt(2)). Falls back to the global std when the noise
    estimate is degenerate (e.g. a heavily quantized channel).
    """
    channel_cols, mean, std = fit_channel_scaler(df, channel_cols)
    normal = (df["label"] == "normal").to_numpy() if "label" in df.columns else np.ones(len(df), dtype=bool)
    unit = np.empty(len(channel_cols))
    for i, col in enumerate(channel_cols):
        vals = df[col].to_numpy(dtype=float)
        ok = normal & ~missing_mask(vals)
        both = ok[1:] & ok[:-1]
        d = np.diff(vals)[both]
        noise = float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2.0)) if len(d) > 10 else 0.0
        unit[i] = noise_units * noise if noise > 1e-6 * std[i] else std[i]
    return channel_cols, mean, unit
