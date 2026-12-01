"""Receiver-side stream state shared by training, evaluation and serving.

Why this module exists
----------------------
The original pipeline scored every window against one global baseline. Real
(and simulated) telemetry wanders slowly -- orbital cycles, thermal drift --
so a later stretch of the stream sits at a different level than the stretch
the models were trained on, and the models mistook "a different part of the
orbit" for an anomaly. It also checked for replay by comparing whole windows
against a short list of earlier windows, which misses replays that cover only
some channels or start at an arbitrary offset.

:class:`StreamBuffer` fixes both, and is used *identically* by ``train.py``,
``evaluate.py`` and ``serve.py`` so the models see the same numbers in every
setting:

* **Causal normalization** -- raw samples are z-scored with the training
  scaler; missing samples (NaN, or exact zeros by default) are forward-filled
  from the last valid sample and recorded in a missing-sample mask.
* **Context-relative windows** -- each window is expressed relative to the
  per-channel median of the ``context_len`` samples received just before it.
  Slow baseline wander cancels out; abrupt departures (spoofing, drift,
  stuck values) remain.
* **Chunk-level replay detection** -- the stream is cut into aligned chunks of
  ``chunk`` samples. Each chunk of each channel is compared against *every*
  earlier position in the history; a chunk that matches an earlier stretch
  far more closely than sensor noise allows is a re-transmission. Results are
  cached per chunk, so each chunk is searched exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from src.preprocess import ZERO_IS_MISSING, causal_normalize, missing_mask

CONTEXT_LEN = 256  # samples of history used as the window's reference baseline
MIN_CONTEXT = 32  # fewer than this -> no reliable baseline (falls back to 0)
CHUNK = 8  # replay-search granularity (samples)
MAX_HISTORY = 20000  # samples kept per stream for replay search / context
# A chunk "matches" an earlier stretch when its MSE to it is below this tiny
# fraction of the chunk's own step-to-step variance. Two independent noisy
# readings differ by ~that variance; a copy differs by ~0. The fraction is
# small because each chunk is compared against ~20k earlier positions, so a
# loose tolerance produces chance matches between unrelated noise.
REPLAY_TOL_FRAC = 0.002
# Chunks this smooth (frozen / forward-filled) carry no noise fingerprint and
# would "match" any other flat stretch, so they are never replay evidence.
MIN_CHUNK_JITTER = 1e-3


@dataclass
class WindowView:
    """Everything the detectors need about one window."""

    t_start: int
    z: np.ndarray  # (w, c) z-scored, missing samples forward-filled
    z_rel: np.ndarray  # (w, c) z minus the context baseline
    missing: np.ndarray  # (w, c) bool
    baseline: np.ndarray  # (c,) context baseline in z units
    has_context: bool
    replay: List[dict] = field(default_factory=list)  # one dict per channel

    @property
    def replay_frac(self) -> float:
        return max((r["matched_frac"] for r in self.replay), default=0.0)


class StreamBuffer:
    """Rolling, causally-normalized history of one telemetry stream."""

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        window_size: int = 64,
        context_len: int = CONTEXT_LEN,
        chunk: int = CHUNK,
        max_history: int = MAX_HISTORY,
        zero_is_missing: bool = ZERO_IS_MISSING,
    ) -> None:
        self.mean = np.asarray(mean, dtype=float)
        self.std = np.asarray(std, dtype=float)
        self.n_channels = len(self.mean)
        self.window_size = int(window_size)
        self.context_len = int(context_len)
        self.chunk = int(chunk)
        self.max_history = max(int(max_history), self.window_size + self.context_len)
        self.zero_is_missing = zero_is_missing
        self.reset()

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self.z = np.empty((0, self.n_channels))
        self.missing = np.empty((0, self.n_channels), dtype=bool)
        self.t0 = 0  # absolute timestep of self.z[0]
        self.next_t = 0  # absolute timestep the next new sample will get
        self._last_valid: Optional[np.ndarray] = None
        self._chunk_cache: Dict[int, tuple] = {}

    def __len__(self) -> int:
        return len(self.z)

    def append(self, raw: np.ndarray, t_start: Optional[int] = None, normalized: bool = False) -> int:
        """Add samples (n, c) and return the absolute timestep of ``raw[0]``.

        ``t_start`` places the samples on the stream's timeline. Samples the
        buffer already holds (overlapping windows) are skipped; a jump
        forward leaves a gap of missing samples (or resets the buffer when
        the gap exceeds the history size). Omit ``t_start`` to append right
        after the latest sample.
        """
        raw = np.asarray(raw, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != self.n_channels:
            raise ValueError(f"samples must have shape (n, {self.n_channels}), got {raw.shape}")
        if t_start is None:
            t_start = self.next_t
        t_start = int(t_start)

        if t_start < self.t0 or (len(self.z) == 0 and self.next_t == 0 and t_start > 0):
            # Earlier than anything we hold, or the very first data: (re)start here.
            self.reset()
            self.t0 = self.next_t = t_start
        elif t_start > self.next_t:
            gap = t_start - self.next_t
            if gap >= self.max_history:
                self.reset()
                self.t0 = self.next_t = t_start
            else:
                self._extend(np.full((gap, self.n_channels), np.nan), normalized)

        skip = self.next_t - t_start
        if skip < len(raw):
            self._extend(raw[skip:], normalized)
        return t_start

    def _extend(self, raw: np.ndarray, normalized: bool) -> None:
        if normalized:
            miss = ~np.isfinite(raw)
            vals = np.where(miss, np.nan, raw)
            z, last = causal_normalize(vals, np.zeros(self.n_channels), np.ones(self.n_channels), self._last_valid)
        else:
            miss = missing_mask(raw, self.zero_is_missing)
            vals = np.where(miss, np.nan, raw)
            z, last = causal_normalize(vals, self.mean, self.std, self._last_valid)
        self._last_valid = last
        self.z = np.vstack([self.z, z])
        self.missing = np.vstack([self.missing, miss])
        self.next_t += len(raw)
        overflow = len(self.z) - self.max_history
        if overflow > 0:
            self.z, self.missing = self.z[overflow:], self.missing[overflow:]
            self.t0 += overflow
            self._chunk_cache = {k: v for k, v in self._chunk_cache.items() if k >= self.t0}

    # ------------------------------------------------------------------ #
    # Per-window view
    # ------------------------------------------------------------------ #
    def baseline_before(self, t_start: int) -> tuple:
        i = t_start - self.t0
        lo = max(0, i - self.context_len)
        ctx, ctx_miss = self.z[lo:i], self.missing[lo:i]
        return self.baseline_from(ctx, ctx_miss)

    @staticmethod
    def baseline_from(ctx_z: np.ndarray, ctx_missing: Optional[np.ndarray] = None) -> tuple:
        """Per-channel median of the context (missing samples excluded)."""
        n_channels = ctx_z.shape[1] if ctx_z.ndim == 2 else 0
        if len(ctx_z) < MIN_CONTEXT:
            return np.zeros(n_channels), False
        vals = np.where(ctx_missing, np.nan, ctx_z) if ctx_missing is not None else ctx_z
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                base = np.nanmedian(vals, axis=0)
        return np.nan_to_num(base, nan=0.0), True

    def view(self, t_start: int, baseline: Optional[tuple] = None, replay: bool = True) -> WindowView:
        """The window starting at absolute ``t_start`` (must already be buffered)."""
        i = t_start - self.t0
        w = self.window_size
        if i < 0 or i + w > len(self.z):
            raise ValueError(
                f"window [{t_start}, {t_start + w}) is not in the buffer "
                f"[{self.t0}, {self.t0 + len(self.z)})"
            )
        z = self.z[i:i + w]
        miss = self.missing[i:i + w]
        base, has_ctx = baseline if baseline is not None else self.baseline_before(t_start)
        rep = self.replay_for(t_start) if replay else _empty_replay(self.n_channels)
        return WindowView(
            t_start=int(t_start), z=z, z_rel=z - base, missing=miss,
            baseline=np.asarray(base, dtype=float), has_context=bool(has_ctx), replay=rep,
        )

    # ------------------------------------------------------------------ #
    # Replay search
    # ------------------------------------------------------------------ #
    def replay_for(self, t_start: int) -> List[dict]:
        """Per-channel replay evidence over the aligned chunks inside the window."""
        c = self.chunk
        first = -(-t_start // c) * c  # first aligned chunk start >= t_start
        starts = list(range(first, t_start + self.window_size - c + 1, c))
        if not starts:
            return _empty_replay(self.n_channels)
        stats = [self._chunk_stats(s) for s in starts]
        mse = np.array([s[0] for s in stats])  # (k, c)
        lag = np.array([s[1] for s in stats])
        tol = np.array([s[2] for s in stats])
        valid = np.array([s[3] for s in stats])
        matched = valid & (mse < tol)
        out = []
        for ch in range(self.n_channels):
            ratio = np.where(valid[:, ch], mse[:, ch] / np.maximum(tol[:, ch], 1e-12), np.inf)
            best = int(np.argmin(ratio))
            out.append({
                "matched_frac": float(matched[:, ch].mean()),
                "n_chunks": int(len(starts)),
                "best_ratio": float(ratio[best]) if np.isfinite(ratio[best]) else None,
                "best_mse": float(mse[best, ch]) if np.isfinite(mse[best, ch]) else None,
                "lag": int(lag[best, ch]) if matched[best, ch] else None,
                # Window offsets of the chunks that copy earlier telemetry.
                "matched_offsets": [int(s0 - t_start) for k, s0 in enumerate(starts) if matched[k, ch]],
                "chunk": int(c),
            })
        return out

    def _chunk_stats(self, c0: int) -> tuple:
        cached = self._chunk_cache.get(c0)
        if cached is not None:
            return cached
        c = self.chunk
        i = c0 - self.t0
        chunk = self.z[i:i + c]
        n_ch = self.n_channels
        jitter = np.std(np.diff(chunk, axis=0), axis=0)
        tol = REPLAY_TOL_FRAC * jitter ** 2
        valid = (~self.missing[i:i + c].any(axis=0)) & (jitter >= MIN_CHUNK_JITTER)
        hist = self.z[:i]
        if len(hist) < c or not valid.any():
            result = (np.full(n_ch, np.inf), np.zeros(n_ch, dtype=int), tol, valid & False)
        else:
            # ||h - q||^2 = sum(h^2) - 2 h.q + sum(q^2), with sliding sums of
            # h^2 from a cumulative sum -- avoids an (n, ch, c) temporary.
            sq = np.concatenate([np.zeros((1, n_ch)), np.cumsum(hist ** 2, axis=0)])
            s2 = sq[c:] - sq[:-c]  # (n, ch)
            views = np.lib.stride_tricks.sliding_window_view(hist, c, axis=0)  # (n, ch, c) view
            cross = np.einsum("nck,ck->nc", views, chunk.T, optimize=False)
            mse = np.maximum(s2 - 2.0 * cross + np.sum(chunk ** 2, axis=0), 0.0) / c
            idx = np.argmin(mse, axis=0)
            min_mse = mse[idx, np.arange(n_ch)]
            result = (min_mse, i - idx, tol, valid)
        self._chunk_cache[c0] = result
        return result


def _empty_replay(n_channels: int) -> List[dict]:
    return [
        {"matched_frac": 0.0, "n_chunks": 0, "best_ratio": None, "best_mse": None, "lag": None}
        for _ in range(n_channels)
    ]


def stream_views(
    raw_values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    window_size: int = 64,
    stride: int = 16,
    replay: bool = True,
    **buffer_kwargs,
) -> List[WindowView]:
    """All windows of a whole recorded stream, computed exactly as a live
    receiver would see them (each window only uses samples before its end).
    """
    raw_values = np.asarray(raw_values, dtype=float)
    buffer_kwargs.setdefault("max_history", max(MAX_HISTORY, len(raw_values) + 1))
    buf = StreamBuffer(mean, std, window_size=window_size, **buffer_kwargs)
    buf.append(raw_values, t_start=0)
    starts = range(0, len(raw_values) - window_size + 1, stride)
    return [buf.view(s, replay=replay) for s in starts]
