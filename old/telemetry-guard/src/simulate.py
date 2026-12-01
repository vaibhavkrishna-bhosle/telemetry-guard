"""Telemetry simulator.

See DESIGN.md (project root) for the full contract this module must satisfy.
Generates simulated satellite telemetry with injected fault and cyber-attack
segments, labeled per-step as one of: normal, fault, attack.

Design notes
------------
Each channel is built from a smooth "physical" base signal (a per-channel
sinusoid plus a slow random-walk drift term) plus Gaussian sensor noise.
Non-overlapping contiguous segments are then carved out of the timeline and
overwritten with either a FAULT pattern (drift, stuck-at, dropout,
noise-spike burst) or an ATTACK pattern (spoofing, replay, injection).
Segment placement and pattern choice are driven entirely by a seeded
``numpy.random.Generator`` so the whole DataFrame is reproducible for a
given ``seed``.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

# Fault/attack pattern names (kept as module-level constants for clarity and
# so tests can reference them if useful).
FAULT_PATTERNS = ["drift", "stuck_at", "dropout", "noise_spike"]
ATTACK_PATTERNS = ["spoofing", "replay", "injection"]

# Magnitude ranges used when a pattern parameter is not given explicitly.
# Training uses these defaults; evaluation also generates a *shifted* stream
# (SHIFTED_PATTERN_PARAMS) with weaker / differently-shaped incidents, to
# measure how much the detectors depend on the exact simulator settings.
DEFAULT_PATTERN_PARAMS = {
    "drift_magnitude": (2.0, 5.0),
    "noise_spike_std": (2.0, 5.0),
    "spoof_level": (8.0, 15.0),
    "inject_freq": (10.0, 20.0),  # cycles per segment
    "inject_amp": (1.5, 3.5),
}
SHIFTED_PATTERN_PARAMS = {
    "drift_magnitude": (1.0, 2.5),
    "noise_spike_std": (1.0, 2.0),
    "spoof_level": (4.0, 7.0),
    "inject_freq": (5.0, 30.0),
    "inject_amp": (0.8, 1.8),
}


def _param(params: Optional[dict], key: str, rng: np.random.Generator) -> float:
    lo, hi = (params or DEFAULT_PATTERN_PARAMS).get(key, DEFAULT_PATTERN_PARAMS[key])
    return float(rng.uniform(lo, hi))


def _make_base_signal(rng: np.random.Generator, n_steps: int, n_channels: int) -> np.ndarray:
    """Build the smooth, noisy "physical" telemetry before any fault/attack
    injection: sine + slow random-walk + Gaussian noise, per channel."""
    t = np.arange(n_steps, dtype=float)
    channels = np.zeros((n_steps, n_channels), dtype=float)
    for c in range(n_channels):
        freq = rng.uniform(0.5, 3.0)
        phase = rng.uniform(0.0, 2 * np.pi)
        amp = rng.uniform(1.0, 3.0)
        offset = rng.uniform(-1.0, 1.0)
        sine = amp * np.sin(2 * np.pi * freq * t / n_steps + phase)

        walk_steps = rng.normal(0.0, 0.05, size=n_steps)
        walk = np.cumsum(walk_steps)
        walk -= walk.mean()
        walk *= 0.3

        noise = rng.normal(0.0, 0.15, size=n_steps)

        channels[:, c] = offset + sine + walk + noise
    return channels


def _segment_length_bounds(n_steps: int) -> Tuple[int, int]:
    """Reasonable contiguous-segment length bounds that scale with n_steps
    but stay sane for both small and large series."""
    min_len = max(5, min(20, n_steps // 40))
    max_len = max(min_len + 10, min(120, n_steps // 10))
    max_len = min(max_len, n_steps)
    min_len = min(min_len, max_len)
    return min_len, max_len


def _place_segments(
    rng: np.random.Generator,
    n_steps: int,
    occupied: np.ndarray,
    budget: int,
    min_gap: int = 5,
    max_attempts: int = 4000,
) -> List[Tuple[int, int]]:
    """Greedily place non-overlapping [start, end) segments into `occupied`
    (shared across fault/attack placement so the two never overlap) until
    `budget` steps have been consumed or attempts are exhausted."""
    min_len, max_len = _segment_length_bounds(n_steps)
    segments: List[Tuple[int, int]] = []
    remaining = budget
    attempts = 0
    while remaining >= min_len and attempts < max_attempts:
        attempts += 1
        length = int(rng.integers(min_len, min(max_len, remaining) + 1))
        if n_steps - length <= 0:
            break
        start = int(rng.integers(0, n_steps - length + 1))
        end = start + length
        lo = max(0, start - min_gap)
        hi = min(n_steps, end + min_gap)
        if occupied[lo:hi].any():
            continue
        occupied[start:end] = True
        segments.append((start, end))
        remaining -= length
    return segments


def _pick_channels(rng: np.random.Generator, n_channels: int) -> np.ndarray:
    """Pick a small, realistic subset of channels affected by one segment --
    usually a single sensor, occasionally a few."""
    if n_channels <= 1 or rng.random() < 0.6:
        n_affected = 1
    else:
        n_affected = int(rng.integers(2, min(n_channels, 4) + 1))
    return rng.choice(n_channels, size=n_affected, replace=False)


def _apply_fault(
    rng: np.random.Generator,
    channels: np.ndarray,
    start: int,
    end: int,
    pattern: str,
    affected_channels: Optional[List[int]] = None,
    magnitude: Optional[float] = None,
    params: Optional[dict] = None,
) -> None:
    length = end - start
    if affected_channels is not None:
        ch_idx = np.asarray(affected_channels, dtype=int)
    else:
        ch_idx = _pick_channels(rng, channels.shape[1])

    for ch in ch_idx:
        if pattern == "drift":
            mag = magnitude if magnitude is not None else (_param(params, "drift_magnitude", rng) * rng.choice([-1.0, 1.0]))
            ramp = np.linspace(0.0, mag, length)
            channels[start:end, ch] += ramp
        elif pattern == "stuck_at":
            frozen_val = channels[start, ch] if magnitude is None else magnitude
            channels[start:end, ch] = frozen_val
        elif pattern == "dropout":
            if magnitude is not None:
                channels[start:end, ch] = magnitude
            elif rng.random() < 0.5:
                channels[start:end, ch] = np.nan
            else:
                channels[start:end, ch] = 0.0
        elif pattern == "noise_spike":
            spike_std = magnitude if magnitude is not None else _param(params, "noise_spike_std", rng)
            channels[start:end, ch] += rng.normal(0.0, spike_std, size=length)
        else:  # pragma: no cover - defensive
            raise ValueError(f"unknown fault pattern: {pattern}")


def _apply_attack(
    rng: np.random.Generator,
    channels: np.ndarray,
    start: int,
    end: int,
    pattern: str,
    affected_channels: Optional[List[int]] = None,
    spoof_val: Optional[float] = None,
    inject_freq: Optional[float] = None,
    inject_amp: Optional[float] = None,
    history_channels: Optional[np.ndarray] = None,
    params: Optional[dict] = None,
) -> None:
    length = end - start
    if affected_channels is not None:
        ch_idx = np.asarray(affected_channels, dtype=int)
    else:
        ch_idx = _pick_channels(rng, channels.shape[1])

    for ch in ch_idx:
        if pattern == "spoofing":
            val = spoof_val if spoof_val is not None else (_param(params, "spoof_level", rng) * rng.choice([-1.0, 1.0]))
            channels[start:end, ch] = val + rng.normal(0.0, 0.05, size=length)
        elif pattern == "replay":
            if history_channels is not None and len(history_channels) >= length:
                src_start = int(rng.integers(0, len(history_channels) - length + 1))
                channels[start:end, ch] = history_channels[src_start:src_start + length, ch]
            elif start >= length:
                src_start = int(rng.integers(0, start - length + 1))
                channels[start:end, ch] = channels[src_start:src_start + length, ch]
            else:
                # Not enough history to copy from -- mirror segment
                channels[start:end, ch] = channels[start:end, ch][::-1]
        elif pattern == "injection":
            freq = inject_freq if inject_freq is not None else _param(params, "inject_freq", rng)
            amp = inject_amp if inject_amp is not None else _param(params, "inject_amp", rng)
            phase = rng.uniform(0.0, 2 * np.pi)
            k = np.arange(length)
            channels[start:end, ch] += amp * np.sin(
                2 * np.pi * freq * k / max(length, 1) + phase
            )
        else:  # pragma: no cover - defensive
            raise ValueError(f"unknown attack pattern: {pattern}")


def inject_fault(
    channels: np.ndarray,
    pattern: str = "drift",
    affected_channels: Optional[List[int]] = None,
    start: int = 0,
    end: Optional[int] = None,
    magnitude: Optional[float] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Inject a fault pattern into an array of telemetry channels.

    Returns a modified copy of channels.
    """
    out = np.array(channels, copy=True, dtype=float)
    if end is None or end > len(out):
        end = len(out)
    rng = np.random.default_rng(seed)
    _apply_fault(rng, out, start, end, pattern, affected_channels=affected_channels, magnitude=magnitude)
    return out


def inject_attack(
    channels: np.ndarray,
    pattern: str = "spoofing",
    affected_channels: Optional[List[int]] = None,
    start: int = 0,
    end: Optional[int] = None,
    spoof_val: Optional[float] = None,
    inject_freq: Optional[float] = None,
    inject_amp: Optional[float] = None,
    history_channels: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Inject a cyber-attack pattern into an array of telemetry channels.

    Returns a modified copy of channels.
    """
    out = np.array(channels, copy=True, dtype=float)
    if end is None or end > len(out):
        end = len(out)
    rng = np.random.default_rng(seed)
    _apply_attack(
        rng,
        out,
        start,
        end,
        pattern,
        affected_channels=affected_channels,
        spoof_val=spoof_val,
        inject_freq=inject_freq,
        inject_amp=inject_amp,
        history_channels=history_channels,
    )
    return out


def generate_single_window(
    window_size: int = 64,
    n_channels: int = 6,
    anomaly_type: str = "normal",
    pattern: Optional[str] = None,
    affected_channels: Optional[List[int]] = None,
    magnitude: Optional[float] = None,
    spoof_val: Optional[float] = None,
    inject_freq: Optional[float] = None,
    inject_amp: Optional[float] = None,
    history_channels: Optional[np.ndarray] = None,
    seed: Optional[int] = None,
    context_steps: int = 20000,
    profile_seed: Optional[int] = None,
    context_len: int = 0,
    **kwargs,
):
    """Generate a single telemetry window with base signal and optional injection.

    The window is sliced from a ``context_steps``-long base signal so its
    dynamics match windows cut from ``generate_telemetry`` (what the models
    are trained on), rather than squeezing whole sine cycles into one window.
    Pass ``profile_seed`` (the training seed) to slice from that satellite's
    own channel profile, so per-channel levels match the fitted scaler.

    Returns (base_window, modified_window, true_label). With
    ``context_len > 0`` a fourth element is returned: the ``context_len``
    healthy samples that precede the window in the stream, which a receiver
    would already have seen (used as the window's reference baseline).
    """
    rng = np.random.default_rng(seed)
    context_steps = max(int(context_steps), window_size)
    profile_rng = np.random.default_rng(profile_seed) if profile_seed is not None else rng
    full = _make_base_signal(profile_rng, context_steps, n_channels)
    lo = min(max(int(context_len), 0), context_steps - window_size)
    start = int(rng.integers(lo, context_steps - window_size + 1))
    base = full[start:start + window_size].copy()
    context = full[start - lo:start].copy()
    modified = base.copy()

    if anomaly_type == "fault":
        pat = pattern or FAULT_PATTERNS[rng.integers(0, len(FAULT_PATTERNS))]
        _apply_fault(
            rng,
            modified,
            0,
            window_size,
            pat,
            affected_channels=affected_channels,
            magnitude=magnitude,
        )
        true_label = "fault"
    elif anomaly_type == "attack":
        pat = pattern or ATTACK_PATTERNS[rng.integers(0, len(ATTACK_PATTERNS))]
        _apply_attack(
            rng,
            modified,
            0,
            window_size,
            pat,
            affected_channels=affected_channels,
            spoof_val=spoof_val,
            inject_freq=inject_freq,
            inject_amp=inject_amp,
            history_channels=history_channels,
        )
        true_label = "attack"
    else:
        true_label = "normal"

    if context_len > 0:
        return base, modified, true_label, context
    return base, modified, true_label


def generate_telemetry(
    n_steps: int = 20000,
    n_channels: int = 6,
    fault_ratio: float = 0.15,
    attack_ratio: float = 0.15,
    seed: int = 42,
    pattern_params: Optional[dict] = None,
) -> pd.DataFrame:
    """Simulate telemetry and return a DataFrame with columns:
    t, ch_0..ch_(n_channels-1), label (normal/fault/attack).

    Must be deterministic given `seed`. See DESIGN.md for injected fault
    patterns (drift, stuck-at, dropout, noise-spike) and attack patterns
    (spoofing, replay, injection).
    """
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if n_channels <= 0:
        raise ValueError("n_channels must be positive")

    rng = np.random.default_rng(seed)

    channels = _make_base_signal(rng, n_steps, n_channels)
    labels = np.full(n_steps, "normal", dtype=object)
    occupied = np.zeros(n_steps, dtype=bool)

    fault_budget = int(round(fault_ratio * n_steps))
    attack_budget = int(round(attack_ratio * n_steps))

    fault_segments = _place_segments(rng, n_steps, occupied, fault_budget)
    attack_segments = _place_segments(rng, n_steps, occupied, attack_budget)

    segments = []
    for start, end in fault_segments:
        pattern = FAULT_PATTERNS[rng.integers(0, len(FAULT_PATTERNS))]
        _apply_fault(rng, channels, start, end, pattern, params=pattern_params)
        labels[start:end] = "fault"
        segments.append({"start": start, "end": end, "label": "fault", "pattern": pattern})

    for start, end in attack_segments:
        pattern = ATTACK_PATTERNS[rng.integers(0, len(ATTACK_PATTERNS))]
        _apply_attack(rng, channels, start, end, pattern, params=pattern_params)
        labels[start:end] = "attack"
        segments.append({"start": start, "end": end, "label": "attack", "pattern": pattern})

    data = {"t": np.arange(n_steps, dtype=int)}
    for c in range(n_channels):
        data[f"ch_{c}"] = channels[:, c]
    data["label"] = labels.astype(str)

    df = pd.DataFrame(data)
    # Ground-truth incident list (start/end/label/pattern), used for
    # event-level evaluation. Not part of the CSV schema.
    df.attrs["segments"] = sorted(segments, key=lambda seg: seg["start"])
    return df
