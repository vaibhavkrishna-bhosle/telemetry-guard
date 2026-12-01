"""Statistical anomaly detector (per-channel residual/z-score plus EWMA
deviation against a fitted normal baseline).

See DESIGN.md (project root) for the full contract this module must satisfy.

The detector is fit only on windows known to be normal (caller's
responsibility to pass in normal-only windows). It then scores arbitrary
windows in [0, 1] by combining three signals computed against the fitted
per-channel mean/std baseline:

  1. mean absolute z-score across the window (captures sustained shifts,
     e.g. drift/stuck-at/spoofing-to-a-constant),
  2. max absolute z-score within the window (captures sharp single-step
     spikes, e.g. noise bursts/spoofing),
  3. mean absolute z-score of the EWMA residual (value minus a smoothed
     running baseline -- catches abrupt deviations that a plain mean/std
     comparison can miss when the window itself shifts the mean).

The combined raw score is squashed into [0, 1] via 1 - exp(-raw / scale),
where `scale` is calibrated from the training (normal) data so that normal
windows land near the low end of the range.
"""

import numpy as np

_EPS = 1e-6


class StatisticalDetector:
    def __init__(self, ewma_alpha: float = 0.15):
        self.ewma_alpha = ewma_alpha
        self.mean_ = None
        self.std_ = None
        self.scale_ = None

    def fit(self, X_train: np.ndarray) -> "StatisticalDetector":
        """Fit only on windows known to be normal.

        X_train: np.ndarray[n_windows, window_size, n_channels]
        """
        X_train = np.asarray(X_train, dtype=float)
        if X_train.ndim != 3:
            raise ValueError(
                f"StatisticalDetector.fit expects X_train of shape "
                f"(n_windows, window_size, n_channels), got {X_train.shape}"
            )

        flat = X_train.reshape(-1, X_train.shape[-1])
        flat = flat[~np.any(np.isnan(flat), axis=1)] if flat.size else flat

        if flat.shape[0] == 0:
            # Degenerate fallback: nothing usable to fit on.
            n_channels = X_train.shape[-1]
            self.mean_ = np.zeros(n_channels)
            self.std_ = np.ones(n_channels)
        else:
            self.mean_ = np.mean(flat, axis=0)
            self.std_ = np.std(flat, axis=0)
            self.std_ = np.maximum(self.std_, _EPS)

        raw_train = self._raw_score(X_train)
        # Calibrate the squashing scale from the training distribution so
        # that normal windows score low; guard against a degenerate
        # (all-zero) distribution.
        ref = np.nanpercentile(raw_train, 99) if raw_train.size else 0.0
        self.scale_ = max(float(ref), _EPS) * 1.5 + _EPS
        return self

    def _raw_score(self, X: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        n = X.shape[0]
        if n == 0:
            return np.zeros(0)

        mean_ = self.mean_ if self.mean_ is not None else np.zeros(X.shape[-1])
        std_ = self.std_ if self.std_ is not None else np.ones(X.shape[-1])

        z = (X - mean_) / std_  # (n, window_size, n_channels)
        abs_z = np.abs(z)

        mean_abs_z = np.mean(abs_z, axis=(1, 2))  # (n,)
        max_abs_z = np.max(abs_z, axis=(1, 2))  # (n,)

        ewma = self._ewma(X)  # (n, window_size, n_channels)
        resid_z = np.abs((X - ewma) / std_)
        ewma_score = np.mean(resid_z, axis=(1, 2))  # (n,)

        raw = 0.4 * mean_abs_z + 0.3 * max_abs_z + 0.3 * ewma_score
        return raw

    def _ewma(self, X: np.ndarray) -> np.ndarray:
        """Vectorized (over windows/channels) EWMA along the time axis."""
        alpha = self.ewma_alpha
        n, window_size, n_channels = X.shape
        ewma = np.empty_like(X)
        ewma[:, 0, :] = X[:, 0, :]
        for t in range(1, window_size):
            ewma[:, t, :] = alpha * X[:, t, :] + (1 - alpha) * ewma[:, t - 1, :]
        return ewma

    def score(self, X: np.ndarray) -> np.ndarray:
        """Per-window anomaly score in [0, 1], vectorized."""
        if self.mean_ is None or self.std_ is None or self.scale_ is None:
            raise RuntimeError("StatisticalDetector.score called before fit()")
        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError(
                f"StatisticalDetector.score expects X of shape "
                f"(n_windows, window_size, n_channels), got {X.shape}"
            )
        raw = self._raw_score(X)
        score = 1.0 - np.exp(-raw / self.scale_)
        return np.clip(score, 0.0, 1.0)

    def diagnose(self, X: np.ndarray) -> dict:
        """Detailed diagnostic breakdown of statistical detector signals for X."""
        if self.mean_ is None or self.std_ is None or self.scale_ is None:
            raise RuntimeError("StatisticalDetector.diagnose called before fit()")
        X_arr = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if X_arr.ndim == 2:
            X_arr = X_arr[None, :, :]
        if X_arr.ndim != 3:
            raise ValueError(
                "Expected shape (n_windows, window_size, n_channels) or (window_size, n_channels), "
                f"got {X_arr.shape}"
            )

        mean_ = self.mean_
        std_ = self.std_

        z = (X_arr - mean_) / std_
        abs_z = np.abs(z)

        mean_abs_z = float(np.mean(abs_z, axis=(1, 2))[0])
        max_abs_z = float(np.max(abs_z, axis=(1, 2))[0])

        ewma = self._ewma(X_arr)
        resid_z = np.abs((X_arr - ewma) / std_)
        ewma_score = float(np.mean(resid_z, axis=(1, 2))[0])

        raw = 0.4 * mean_abs_z + 0.3 * max_abs_z + 0.3 * ewma_score
        scale = float(self.scale_)
        score = float(np.clip(1.0 - np.exp(-raw / scale), 0.0, 1.0))

        per_channel_mean_z = [float(v) for v in np.mean(abs_z[0], axis=0)]
        per_channel_max_z = [float(v) for v in np.max(abs_z[0], axis=0)]

        return {
            "score": score,
            "raw_score": float(raw),
            "scale": scale,
            "mean_abs_z": mean_abs_z,
            "max_abs_z": max_abs_z,
            "ewma_score": ewma_score,
            "per_channel_mean_z": per_channel_mean_z,
            "per_channel_max_z": per_channel_max_z,
        }
