"""Heuristic rule-based attack-likelihood scoring layer.

See DESIGN.md (project root) for the full contract this module must satisfy.

No fitting is required -- this layer applies fixed, physically-motivated
heuristics to windows that are assumed to already be cleaned/normalized
(z-scored) by `src.preprocess.clean_and_normalize`, so "normal" values are
expected to sit roughly in [-3, 3]. Three signals are combined:

  1. Hard out-of-range checks: fraction of samples with |value| beyond a
     implausible-value threshold (catches spoofing to an implausible
     constant/value, and injected out-of-band signals).
  2. Abrupt implausible jumps: fraction of consecutive-step deltas whose
     magnitude exceeds a threshold (catches spoofing/injection transients
     that a slow physical process could not produce).
  3. Near-duplicate-window replay detection: minimum distance between the
     current window and a rolling `history` buffer of prior windows; a
     very small distance indicates the window is (close to) an exact
     repeat of previously-seen telemetry, which is the signature of a
     replay attack. Skipped gracefully if `history` is not supplied.
"""

from typing import List, Optional

import numpy as np

# Values are expected to be z-scored (~N(0, 1) for normal data), so these
# thresholds are expressed in "sigmas" / z-units.
RANGE_THRESHOLD = 5.0  # |z| beyond this is treated as implausible
JUMP_THRESHOLD = 6.0  # |consecutive delta| beyond this is an abrupt jump
REPLAY_MSE_THRESHOLD = 0.05  # mean squared distance below this ~= replay

_WEIGHTS = {"range": 0.35, "jump": 0.35, "replay": 0.30}


class RuleLayer:
    def score(
        self,
        X: np.ndarray,
        channel_names: List[str],
        history: Optional[np.ndarray] = None,
        replay_scores: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Heuristic attack-likelihood score per window, in [0, 1].

        Combines hard out-of-range checks, abrupt implausible jumps, and
        near-duplicate-window replay detection against `history` (a small
        rolling buffer of prior windows). If `history` is None, the replay
        check is skipped gracefully. No fit() is needed.

        ``replay_scores`` -- optional precomputed per-window replay evidence
        in [0, 1] (e.g. ``WindowView.replay_frac`` from the stream replay
        detector in ``src/stream.py``). When given it replaces the
        whole-window ``history`` comparison, which only catches replays that
        are aligned with an earlier window on every channel.
        """
        X = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if X.ndim != 3:
            raise ValueError(
                f"RuleLayer.score expects X of shape "
                f"(n_windows, window_size, n_channels), got {X.shape}"
            )
        n_windows, window_size, n_channels = X.shape
        if channel_names is not None and len(channel_names) != n_channels:
            raise ValueError(
                f"channel_names has {len(channel_names)} entries but X has "
                f"{n_channels} channels"
            )

        range_score = self._range_score(X)
        jump_score = self._jump_score(X)
        if replay_scores is not None:
            replay_score = np.clip(np.asarray(replay_scores, dtype=float).reshape(-1), 0.0, 1.0)
            if replay_score.shape[0] != n_windows:
                raise ValueError("replay_scores must have one value per window")
        else:
            replay_score = self._replay_score(X, history)

        combined = (
            _WEIGHTS["range"] * range_score
            + _WEIGHTS["jump"] * jump_score
            + _WEIGHTS["replay"] * replay_score
        )
        return np.clip(combined, 0.0, 1.0)

    @staticmethod
    def _range_score(X: np.ndarray) -> np.ndarray:
        frac_out = np.mean(np.abs(X) > RANGE_THRESHOLD, axis=(1, 2))
        # Even a small fraction of out-of-range samples is suspicious --
        # scale up so a handful of implausible samples saturates the score.
        return np.clip(frac_out * 8.0, 0.0, 1.0)

    @staticmethod
    def _jump_score(X: np.ndarray) -> np.ndarray:
        if X.shape[1] < 2:
            return np.zeros(X.shape[0])
        diffs = np.diff(X, axis=1)
        frac_jump = np.mean(np.abs(diffs) > JUMP_THRESHOLD, axis=(1, 2))
        return np.clip(frac_jump * 8.0, 0.0, 1.0)

    @staticmethod
    def _replay_score(X: np.ndarray, history: Optional[np.ndarray]) -> np.ndarray:
        n_windows = X.shape[0]
        if history is None:
            return np.zeros(n_windows)

        hist = np.asarray(history, dtype=float)
        if hist.size == 0 or hist.ndim != 3:
            return np.zeros(n_windows)
        if hist.shape[1:] != X.shape[1:]:
            # Mismatched window geometry -- can't compare, skip gracefully.
            return np.zeros(n_windows)

        hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)

        # (n_windows, n_history) pairwise mean-squared distance, computed
        # in chunks over the history axis to keep memory bounded even if
        # a caller passes a larger-than-"small" history buffer.
        n_hist = hist.shape[0]
        min_mse = np.full(n_windows, np.inf)
        chunk = max(1, min(n_hist, 64))
        for start in range(0, n_hist, chunk):
            block = hist[start : start + chunk]  # (h, window_size, n_channels)
            diff = X[:, None, :, :] - block[None, :, :, :]
            mse = np.mean(diff**2, axis=(2, 3))  # (n_windows, h)
            min_mse = np.minimum(min_mse, np.min(mse, axis=1))

        replay_score = 1.0 - (min_mse / REPLAY_MSE_THRESHOLD)
        return np.clip(replay_score, 0.0, 1.0)

    def diagnose(
        self,
        X: np.ndarray,
        channel_names: Optional[List[str]] = None,
        history: Optional[np.ndarray] = None,
        replay: Optional[List[dict]] = None,
    ) -> dict:
        """Detailed diagnostic breakdown of safety and heuristic rules for X."""
        X_arr = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if X_arr.ndim == 2:
            X_arr = X_arr[None, :, :]
        if X_arr.ndim != 3:
            raise ValueError(
                "Expected shape (n_windows, window_size, n_channels) or (window_size, n_channels), "
                f"got {X_arr.shape}"
            )

        abs_vals = np.abs(X_arr)
        max_abs_val = float(np.max(abs_vals))
        out_of_range_frac = float(np.mean(abs_vals > RANGE_THRESHOLD))
        range_score = float(np.clip(out_of_range_frac * 8.0, 0.0, 1.0))
        range_triggered = bool(max_abs_val > RANGE_THRESHOLD)

        if X_arr.shape[1] >= 2:
            diffs = np.diff(X_arr, axis=1)
            abs_diffs = np.abs(diffs)
            max_step_jump = float(np.max(abs_diffs))
            jump_frac = float(np.mean(abs_diffs > JUMP_THRESHOLD))
            jump_score = float(np.clip(jump_frac * 8.0, 0.0, 1.0))
            jump_triggered = bool(max_step_jump > JUMP_THRESHOLD)
        else:
            max_step_jump = 0.0
            jump_frac = 0.0
            jump_score = 0.0
            jump_triggered = False

        min_mse = None
        replay_score = 0.0
        replay_triggered = False
        replay_lag = None
        if replay is not None:
            best = max(replay, key=lambda r: r["matched_frac"])
            replay_score = float(np.clip(best["matched_frac"], 0.0, 1.0))
            replay_triggered = replay_score > 0.0
            mses = [r["best_mse"] for r in replay if r["best_mse"] is not None]
            min_mse = float(min(mses)) if mses else None
            replay_lag = best["lag"]
        elif history is not None:
            hist = np.asarray(history, dtype=float)
            if hist.size > 0 and hist.ndim == 3 and hist.shape[1:] == X_arr.shape[1:]:
                hist = np.nan_to_num(hist, nan=0.0, posinf=0.0, neginf=0.0)
                diff = X_arr[:, None, :, :] - hist[None, :, :, :]
                mse_all = np.mean(diff**2, axis=(2, 3))[0]
                min_mse = float(np.min(mse_all))
                replay_score = float(np.clip(1.0 - (min_mse / REPLAY_MSE_THRESHOLD), 0.0, 1.0))
                replay_triggered = bool(replay_score > 0.0)

        combined = float(np.clip(
            _WEIGHTS["range"] * range_score
            + _WEIGHTS["jump"] * jump_score
            + _WEIGHTS["replay"] * replay_score,
            0.0, 1.0,
        ))

        return {
            "score": combined,
            "range_score": range_score,
            "range_threshold": RANGE_THRESHOLD,
            "max_abs_val": max_abs_val,
            "out_of_range_frac": out_of_range_frac,
            "range_triggered": range_triggered,
            "jump_score": jump_score,
            "jump_threshold": JUMP_THRESHOLD,
            "max_step_jump": max_step_jump,
            "jump_frac": jump_frac,
            "jump_triggered": jump_triggered,
            "replay_score": replay_score,
            "replay_mse_threshold": REPLAY_MSE_THRESHOLD,
            "min_history_mse": min_mse,
            "replay_lag": replay_lag,
            "replay_mode": "stream" if replay is not None else ("window" if history is not None else "none"),
            "replay_triggered": replay_triggered,
            "weights": dict(_WEIGHTS),
        }
