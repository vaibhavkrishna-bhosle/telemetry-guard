"""Hand-crafted per-window feature extraction.

See DESIGN.md (project root) for the full contract this module must satisfy.
"""

from typing import Dict, List

import numpy as np
import pandas as pd


def extract_features(window: np.ndarray, channel_names: List[str]) -> Dict:
    """Per-channel: mean, std, min, max, trend (last-first), rms.
    Plus cross-channel: max pairwise correlation magnitude, and count of
    large-jump steps (abs(diff) > 3*std).

    `window` has shape (window_size, n_channels); `channel_names` gives the
    name for each of the n_channels columns, in order.
    """
    window = np.asarray(window, dtype=np.float64)
    window_size, n_channels = window.shape
    assert n_channels == len(channel_names), (
        f"window has {n_channels} channels but {len(channel_names)} channel_names given"
    )

    features: Dict[str, float] = {}

    per_channel_std = np.empty(n_channels, dtype=np.float64)

    for i, name in enumerate(channel_names):
        col = window[:, i]
        mean = float(np.mean(col))
        std = float(np.std(col, ddof=0))
        cmin = float(np.min(col))
        cmax = float(np.max(col))
        trend = float(col[-1] - col[0]) if window_size > 0 else 0.0
        rms = float(np.sqrt(np.mean(np.square(col)))) if window_size > 0 else 0.0

        features[f"{name}_mean"] = mean
        features[f"{name}_std"] = std
        features[f"{name}_min"] = cmin
        features[f"{name}_max"] = cmax
        features[f"{name}_trend"] = trend
        features[f"{name}_rms"] = rms

        per_channel_std[i] = std

    # Cross-channel: max pairwise correlation magnitude among channels.
    max_corr = 0.0
    if n_channels >= 2 and window_size >= 2:
        with np.errstate(invalid="ignore", divide="ignore"):
            corr_matrix = np.corrcoef(window, rowvar=False)
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        iu = np.triu_indices(n_channels, k=1)
        pairwise = np.abs(corr_matrix[iu])
        if pairwise.size:
            max_corr = float(np.max(pairwise))
    features["cross_max_pairwise_corr"] = max_corr

    # Cross-channel: count of large-jump steps (abs(diff) > 3*std), summed
    # across all channels, using each channel's own std as the threshold
    # basis.
    large_jump_count = 0
    if window_size >= 2:
        diffs = np.abs(np.diff(window, axis=0))  # shape (window_size-1, n_channels)
        thresholds = 3.0 * per_channel_std
        # Avoid a zero-threshold (constant channel) flagging every tiny
        # float wobble as a jump.
        thresholds = np.where(thresholds > 1e-12, thresholds, np.inf)
        large_jump_count = int(np.sum(diffs > thresholds))
    features["cross_large_jump_count"] = float(large_jump_count)

    return features


def extract_feature_matrix(X: np.ndarray, channel_names: List[str]) -> pd.DataFrame:
    """Apply extract_features to every window in X; one row per window,
    consistent column order.
    """
    X = np.asarray(X, dtype=np.float64)
    n_windows = X.shape[0]

    rows = [extract_features(X[i], channel_names) for i in range(n_windows)]

    if not rows:
        # Build an empty frame with the correct columns by probing the
        # feature names from a dummy zero window.
        dummy = np.zeros((2, len(channel_names)), dtype=np.float64)
        columns = list(extract_features(dummy, channel_names).keys())
        return pd.DataFrame(columns=columns)

    columns = list(rows[0].keys())
    return pd.DataFrame(rows, columns=columns)
