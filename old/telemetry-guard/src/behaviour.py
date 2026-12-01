"""Behaviour-signature analysis for a single telemetry window.

The hybrid models answer *what* a window is (normal / fault / attack). This
module answers *why*: it inspects each channel for the concrete behaviour
that distinguishes an equipment fault from a cyber attack and returns
human-readable evidence for each finding. Its measurements are also fed to
the fusion classifier as features, so the final verdict and its explanation
come from the same evidence.

Fault behaviours (physical degradation -- unintentional, unstructured):
  drift        slow monotonic ramp away from the baseline
  stuck_at     sensor repeats the exact same value (frozen ADC / hardware)
  dropout      samples missing (NaN) or zeroed (lost link / dead sensor)
  noise_spike  broadband random variance burst with no dominant frequency

Attack behaviours (deliberate interference -- intentional, structured):
  spoofing     values pinned at an implausible level / unnaturally smooth
  replay       channel is an exact copy of telemetry already received
  injection    strong periodic high-frequency component (structured signal)

Thresholds
----------
All values are in z-units *relative to the window's context baseline* (see
``src/stream.py``). Each threshold has a fixed floor (the module constants
below, which reproduce the original hand-set values) and, once a
:class:`BehaviourCalibration` has been fitted on normal training windows, a
per-channel data-driven value: e.g. "smoother than half of this channel's
typical sensor noise" rather than a hard-coded 0.055σ. This keeps the rules
tied to the observed normal behaviour of each sensor instead of to the
simulator's injection settings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np

FAULT_BEHAVIOURS = ("drift", "stuck_at", "dropout", "noise_spike")
ATTACK_BEHAVIOURS = ("spoofing", "replay", "injection")

BEHAVIOUR_TITLES = {
    "drift": "Sensor drift",
    "stuck_at": "Stuck-at (frozen sensor)",
    "dropout": "Sensor dropout",
    "noise_spike": "Noise burst",
    "spoofing": "Sensor spoofing",
    "replay": "Replay attack",
    "injection": "Signal injection",
}

# Default (uncalibrated) thresholds, in z-units unless stated otherwise.
MISSING_FRAC = 0.20  # share of missing (NaN / zeroed) samples that counts as dropout
REPEAT_FRAC = 0.80  # share of consecutive samples with identical value -> frozen
SPOOF_LEVEL = 4.0  # median |z| beyond this is outside the physical envelope
SPOOF_SMOOTH_LEVEL = 2.5  # elevated level that is suspicious when also too smooth
NATURAL_JITTER = 0.055  # real sensor noise keeps step-to-step std above this
# Legacy whole-window replay check (used only when stream replay evidence is
# not supplied): a copy must be this much closer than fresh sensor noise.
REPLAY_NOISE_FRACTION = 0.1
HF_MIN_CYCLE = 8  # spectral bins (cycles / window) counted as "high frequency"
HF_STD = 0.35  # std of the high-frequency component that counts as abnormal
PERIODIC_CONCENTRATION = 0.55  # share of HF power in one peak -> periodic signal
DRIFT_NET = 0.6  # net linear change across the window
DRIFT_R2 = 0.80  # how well a straight line explains the channel

# Calibration multipliers (per channel, relative to normal training windows).
CAL_JITTER_FRACTION = 0.5  # "too smooth" = below half the channel's typical jitter
CAL_HF_NOISE_MULT = 3.5  # HF energy must exceed 3.5x the channel's noise jitter...
CAL_HF_P99_MULT = 1.5  # ...and 1.5x the 99th percentile seen in normal windows
CAL_LEVEL_P99_MULT = 4.0  # spoof level: 4x the 99th percentile normal level offset
CAL_DRIFT_P99_MULT = 2.0  # drift: 2x the 99th percentile normal ramp
SPOOF_LEVEL_FLOOR = 3.0
SPOOF_SMOOTH_FLOOR = 2.0
DRIFT_FLOOR = 0.5


@dataclass
class BehaviourCalibration:
    """Per-channel thresholds fitted on normal training windows."""

    natural_jitter: List[float]
    hf_std: List[float]
    spoof_level: List[float]
    spoof_smooth_level: List[float]
    drift_net: List[float]
    reference: Dict[str, List[float]] = field(default_factory=dict)

    @classmethod
    def default(cls, n_channels: int) -> "BehaviourCalibration":
        return cls(
            natural_jitter=[NATURAL_JITTER] * n_channels,
            hf_std=[HF_STD] * n_channels,
            spoof_level=[SPOOF_LEVEL] * n_channels,
            spoof_smooth_level=[SPOOF_SMOOTH_LEVEL] * n_channels,
            drift_net=[DRIFT_NET] * n_channels,
        )

    @classmethod
    def fit(cls, normal_windows_rel: np.ndarray) -> "BehaviourCalibration":
        """Fit from context-relative normal windows, shape (n, w, c)."""
        X = np.asarray(normal_windows_rel, dtype=float)
        if X.ndim != 3 or len(X) == 0:
            raise ValueError("need at least one normal window of shape (n, w, c)")
        n, w, c = X.shape
        jit = np.empty((n, c))
        hf = np.empty((n, c))
        level = np.abs(np.median(X, axis=1))
        slope = np.empty((n, c))
        for i in range(n):
            for ch in range(c):
                f = _channel_features(X[i, :, ch])
                jit[i, ch], hf[i, ch], slope[i, ch] = f["jitter"], f["hf_std"], abs(f["net_change"])
        typ_jit = np.median(jit, axis=0)
        hf_p99 = np.percentile(hf, 99, axis=0)
        lvl_p99 = np.percentile(level, 99, axis=0)
        slope_p99 = np.percentile(slope, 99, axis=0)
        return cls(
            natural_jitter=(CAL_JITTER_FRACTION * typ_jit).tolist(),
            hf_std=np.maximum(CAL_HF_NOISE_MULT * typ_jit, CAL_HF_P99_MULT * hf_p99).tolist(),
            spoof_level=np.maximum(SPOOF_LEVEL_FLOOR, CAL_LEVEL_P99_MULT * lvl_p99).tolist(),
            spoof_smooth_level=np.maximum(SPOOF_SMOOTH_FLOOR, 0.6 * CAL_LEVEL_P99_MULT * lvl_p99).tolist(),
            drift_net=np.maximum(DRIFT_FLOOR, CAL_DRIFT_P99_MULT * slope_p99).tolist(),
            reference={
                "typical_jitter": typ_jit.tolist(),
                "hf_std_p99": hf_p99.tolist(),
                "level_p99": lvl_p99.tolist(),
                "drift_p99": slope_p99.tolist(),
                "n_windows": [float(n)],
            },
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "BehaviourCalibration":
        return cls(**d)

    def thresholds(self, ch: int) -> dict:
        return {
            "natural_jitter": self.natural_jitter[ch],
            "hf_std": self.hf_std[ch],
            "spoof_level": self.spoof_level[ch],
            "spoof_smooth_level": self.spoof_smooth_level[ch],
            "drift_net": self.drift_net[ch],
            "missing_frac": MISSING_FRAC,
            "repeat_frac": REPEAT_FRAC,
            "periodic_concentration": PERIODIC_CONCENTRATION,
            "drift_r2": DRIFT_R2,
        }


def _channel_features(
    z: np.ndarray,
    missing: Optional[np.ndarray] = None,
    history: Optional[np.ndarray] = None,
    replay: Optional[dict] = None,
    raw: Optional[np.ndarray] = None,
) -> dict:
    n = len(z)
    if missing is not None:
        missing_frac = float(np.mean(missing))
    elif raw is not None:
        missing_frac = float(max(np.mean(np.isnan(raw)), np.mean(raw == 0.0)))
    else:
        missing_frac = 0.0
    nan_frac = float(np.mean(np.isnan(raw))) if raw is not None else None
    zero_frac = float(np.mean(raw == 0.0)) if raw is not None else None

    d = np.diff(z)
    repeat_frac = float(np.mean(np.abs(d) < 1e-9)) if n > 1 else 0.0
    jitter = float(np.std(d)) if n > 1 else 0.0

    t = np.linspace(0.0, 1.0, n)
    slope, intercept = np.polyfit(t, z, 1)
    fit = slope * t + intercept
    ss_tot = float(np.sum((z - z.mean()) ** 2))
    r2 = float(1.0 - np.sum((z - fit) ** 2) / ss_tot) if ss_tot > 1e-12 else 0.0

    power = np.abs(np.fft.rfft(z - fit)) ** 2
    hf = power.copy()
    hf[:HF_MIN_CYCLE] = 0.0
    hf_total = float(hf.sum())
    # Parseval: variance contributed by these bins (one-sided spectrum).
    hf_std = float(np.sqrt(2.0 * hf_total) / n)
    if hf_total > 1e-12:
        peak_k = int(np.argmax(hf))
        lo, hi = max(HF_MIN_CYCLE, peak_k - 1), min(len(hf), peak_k + 2)
        concentration = float(hf[lo:hi].sum() / hf_total)
    else:
        peak_k, concentration = 0, 0.0

    replay_mse, replay_lag, replay_frac, replay_ratio = None, None, 0.0, None
    if replay is not None:
        replay_frac = float(replay.get("matched_frac", 0.0))
        replay_mse = replay.get("best_mse")
        replay_lag = replay.get("lag")
        replay_ratio = replay.get("best_ratio")
    elif history is not None and len(history) > 0:
        mses = np.mean((history - z[None, :]) ** 2, axis=1)
        idx = int(np.argmin(mses))
        replay_mse = float(mses[idx])
        replay_lag = int(len(history) - idx)
        limit = REPLAY_NOISE_FRACTION * max(jitter, 1e-3) ** 2
        replay_ratio = replay_mse / limit
        replay_frac = 1.0 if (replay_mse < limit and repeat_frac < REPEAT_FRAC) else 0.0

    return {
        "missing_frac": missing_frac,
        "nan_frac": nan_frac,
        "zero_frac": zero_frac,
        "repeat_frac": repeat_frac,
        "jitter": jitter,
        "median_abs_z": float(np.median(np.abs(z))),
        "max_abs_z": float(np.max(np.abs(z))),
        "net_change": float(slope),
        "trend_r2": r2,
        "hf_std": hf_std,
        "hf_peak_cycles": peak_k,
        "hf_concentration": concentration,
        "replay_frac": replay_frac,
        "replay_mse": replay_mse,
        "replay_ratio": replay_ratio,
        "replay_lag": replay_lag,
    }


def _classify_channel(name: str, f: dict, thr: dict) -> Optional[dict]:
    """Return the dominant behaviour finding for one channel, or None."""
    if f["replay_frac"] > 0.0:
        lag = f["replay_lag"]
        return {
            "behaviour": "replay",
            "evidence": (
                f"{f['replay_frac']:.0%} of {name}'s samples in this window are an exact copy of telemetry "
                f"received {lag if lag is not None else '?'} step(s) earlier"
                + (f" (closest-match MSE {f['replay_mse']:.1e})." if f["replay_mse"] is not None else ".")
            ),
            "why": (
                "Real sensors never reproduce a stretch of noise sample-for-sample; matching earlier "
                "telemetry means recorded data is being re-transmitted."
            ),
            "strength": float(min(1.0, 0.5 + f["replay_frac"])),
        }
    if f["missing_frac"] >= thr["missing_frac"]:
        if f["nan_frac"] is not None and f["zero_frac"] is not None:
            kind = "missing (NaN)" if f["nan_frac"] >= f["zero_frac"] else "forced to 0"
        else:
            kind = "missing or zeroed"
        return {
            "behaviour": "dropout",
            "evidence": f"{name}: {f['missing_frac']:.0%} of samples are {kind}.",
            "why": (
                "Data is absent rather than altered. A lost link or dead sensor produces gaps; an "
                "attacker gains nothing from deleting their own signal."
            ),
            "strength": min(1.0, f["missing_frac"]),
        }
    too_smooth = (
        f["median_abs_z"] >= thr["spoof_smooth_level"]
        and f["jitter"] < thr["natural_jitter"]
        and f["repeat_frac"] < thr["repeat_frac"]
    )
    if f["median_abs_z"] >= thr["spoof_level"] or too_smooth:
        if f["median_abs_z"] >= thr["spoof_level"]:
            evidence = (
                f"{name} is pinned {f['median_abs_z']:.1f}σ (median) away from its recent baseline, beyond "
                f"the {thr['spoof_level']:.1f}σ envelope, peak {f['max_abs_z']:.1f}σ."
            )
        else:
            evidence = (
                f"{name} is held {f['median_abs_z']:.1f}σ away from its baseline with only {f['jitter']:.3f}σ "
                f"step-to-step jitter, smoother than the sensor's natural noise (≥ {thr['natural_jitter']:.3f}σ)."
            )
        return {
            "behaviour": "spoofing",
            "evidence": evidence,
            "why": (
                "The sensor's physics cannot jump that far from its recent baseline, and real readings "
                "are never that smooth. This is a deliberate override of the true measurement."
            ),
            "strength": min(1.0, f["median_abs_z"] / (1.5 * thr["spoof_level"])),
        }
    if f["repeat_frac"] >= thr["repeat_frac"]:
        return {
            "behaviour": "stuck_at",
            "evidence": (
                f"{name} repeats an identical value for {f['repeat_frac']:.0%} of steps at a plausible "
                f"level ({f['median_abs_z']:.1f}σ from baseline)."
            ),
            "why": (
                "Zero variance at a normal level is a frozen sensor or ADC. Spoofed data usually sits "
                "at an implausible level or carries fake jitter to look alive."
            ),
            "strength": f["repeat_frac"],
        }
    if f["hf_std"] >= thr["hf_std"] and f["hf_concentration"] >= thr["periodic_concentration"]:
        return {
            "behaviour": "injection",
            "evidence": (
                f"{name} carries a periodic oscillation at {f['hf_peak_cycles']} cycles/window "
                f"({f['hf_concentration']:.0%} of high-frequency power in one peak, amplitude "
                f"{f['hf_std']:.2f}σ)."
            ),
            "why": (
                "Natural noise spreads across all frequencies. A single sharp, fast tone is structured "
                "and non-physical, so it is an injected signal."
            ),
            "strength": min(1.0, f["hf_concentration"]),
        }
    if f["hf_std"] >= thr["hf_std"]:
        return {
            "behaviour": "noise_spike",
            "evidence": (
                f"{name} shows a broadband variance burst ({f['hf_std']:.2f}σ high-frequency energy) "
                f"with no dominant frequency ({f['hf_concentration']:.0%} peak concentration)."
            ),
            "why": (
                "Random, unstructured noise across the spectrum is the signature of EMI, thermal "
                "noise or a failing component, not a crafted signal."
            ),
            "strength": min(1.0, f["hf_std"] / (3 * thr["hf_std"])),
        }
    if abs(f["net_change"]) >= thr["drift_net"] and f["trend_r2"] >= thr["drift_r2"]:
        direction = "upward" if f["net_change"] > 0 else "downward"
        return {
            "behaviour": "drift",
            "evidence": (
                f"{name} ramps {direction} by {abs(f['net_change']):.1f}σ across the window "
                f"(linear fit R² = {f['trend_r2']:.2f})."
            ),
            "why": (
                "A slow, steady departure from the baseline matches calibration decay or ageing "
                "hardware. Attacks aim for an immediate effect rather than a gradual ramp."
            ),
            "strength": min(1.0, abs(f["net_change"]) / (2 * thr["drift_net"])),
        }
    return None


def analyze_behaviour(
    normalized_window: np.ndarray,
    channel_names: List[str],
    raw_window: Optional[np.ndarray] = None,
    history: Optional[np.ndarray] = None,
    missing: Optional[np.ndarray] = None,
    replay: Optional[List[dict]] = None,
    calibration: Optional[BehaviourCalibration] = None,
) -> dict:
    """Inspect each channel of one window and justify a fault/attack/normal finding.

    normalized_window: (window_size, n_channels) z-scored values, ideally
        relative to the context baseline (``WindowView.z_rel``).
    missing: (window_size, n_channels) bool mask of missing raw samples.
    raw_window: pre-normalization values; used to spot NaN/zeroed samples
        when ``missing`` is not given.
    replay: per-channel stream replay evidence (``WindowView.replay``).
    history: legacy alternative to ``replay`` -- (n_history, window_size,
        n_channels) prior windows compared whole.
    calibration: per-channel thresholds; module defaults when omitted.
    """
    Z = np.nan_to_num(np.asarray(normalized_window, dtype=float))
    n_ch = Z.shape[1]
    raw = np.asarray(raw_window, dtype=float) if raw_window is not None else None
    miss = np.asarray(missing, dtype=bool) if missing is not None else None
    hist = np.asarray(history, dtype=float) if history is not None and len(history) > 0 else None
    cal = calibration or BehaviourCalibration.default(n_ch)

    findings, channels = [], []
    for c, name in enumerate(channel_names):
        feats = _channel_features(
            Z[:, c],
            missing=miss[:, c] if miss is not None else None,
            history=hist[:, :, c] if (hist is not None and replay is None) else None,
            replay=replay[c] if replay is not None else None,
            raw=raw[:, c] if raw is not None else None,
        )
        thr = cal.thresholds(c)
        channels.append({"channel": name, **feats, "thresholds": thr})
        finding = _classify_channel(name, feats, thr)
        if finding is not None:
            category = "attack" if finding["behaviour"] in ATTACK_BEHAVIOURS else "fault"
            findings.append({
                "channel": name,
                "category": category,
                "title": BEHAVIOUR_TITLES[finding["behaviour"]],
                **finding,
            })

    attack = [f for f in findings if f["category"] == "attack"]
    fault = [f for f in findings if f["category"] == "fault"]
    if attack:
        label, primary = "attack", max(attack, key=lambda f: f["strength"])
    elif fault:
        label, primary = "fault", max(fault, key=lambda f: f["strength"])
    else:
        label, primary = "normal", None

    if primary is None:
        peak = max(ch["max_abs_z"] for ch in channels)
        summary = (
            f"No fault or attack behaviour found: every channel stays within {peak:.1f}σ of its recent "
            "baseline, varies naturally, has no high-frequency tone or noise burst, and does not repeat "
            "earlier telemetry."
        )
    else:
        affected = sorted({f["channel"] for f in findings if f["behaviour"] == primary["behaviour"]})
        summary = f"{primary['title']} on {', '.join(affected)}. {primary['why']}"
        if attack and fault:
            summary += (
                " Fault-like behaviour is also present, but deliberate interference takes priority "
                "because it is the higher-risk explanation."
            )

    return {
        "label": label,
        "primary_behaviour": primary["behaviour"] if primary else None,
        "primary_strength": primary["strength"] if primary else 0.0,
        "summary": summary,
        "findings": findings,
        "channels": channels,
    }


# --------------------------------------------------------------------------- #
# Fusion features
# --------------------------------------------------------------------------- #

BEHAVIOUR_FEATURE_NAMES = [
    "bh_missing_max",
    "bh_repeat_max",
    "bh_smooth_max",
    "bh_level_max",
    "bh_peak_max",
    "bh_hf_ratio_max",
    "bh_tone_score",
    "bh_broadband_score",
    "bh_drift_score",
    "bh_replay_frac",
    "bh_n_attack",
    "bh_n_fault",
    "bh_attack_strength",
    "bh_fault_strength",
]


def behaviour_features(behaviour: dict) -> np.ndarray:
    """Channel-order-invariant summary of a behaviour scan, for the fusion model.

    Each value is the worst case over channels, normalised by that channel's
    calibrated threshold where one exists (1.0 ~ "at the threshold").
    """
    chans = behaviour["channels"]
    eps = 1e-9

    def mx(fn):
        return float(max(fn(c) for c in chans))

    findings = behaviour["findings"]
    attack = [f["strength"] for f in findings if f["category"] == "attack"]
    fault = [f["strength"] for f in findings if f["category"] == "fault"]
    hf_ratio = lambda c: min(c["hf_std"] / max(c["thresholds"]["hf_std"], eps), 5.0)  # noqa: E731
    vals = [
        mx(lambda c: c["missing_frac"]),
        mx(lambda c: c["repeat_frac"]),
        mx(lambda c: min(c["thresholds"]["natural_jitter"] / max(c["jitter"], eps), 5.0)
           * min(c["median_abs_z"] / max(c["thresholds"]["spoof_smooth_level"], eps), 2.0)),
        mx(lambda c: min(c["median_abs_z"] / max(c["thresholds"]["spoof_level"], eps), 5.0)),
        mx(lambda c: min(c["max_abs_z"], 12.0)),
        mx(hf_ratio),
        mx(lambda c: hf_ratio(c) * c["hf_concentration"]),
        mx(lambda c: hf_ratio(c) * (1.0 - c["hf_concentration"])),
        mx(lambda c: min(abs(c["net_change"]) / max(c["thresholds"]["drift_net"], eps), 5.0) * max(c["trend_r2"], 0.0)),
        mx(lambda c: c["replay_frac"]),
        float(len(attack)),
        float(len(fault)),
        float(max(attack, default=0.0)),
        float(max(fault, default=0.0)),
    ]
    return np.asarray(vals, dtype=float)


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #


def _why_not(label: str, behaviour: dict) -> dict:
    """Short reasons the window was *not* put in each of the other classes."""
    chans = behaviour["channels"]
    peak = max(ch["median_abs_z"] for ch in chans)
    has_replay_check = any(ch["replay_mse"] is not None or ch["replay_ratio"] is not None for ch in chans)
    findings = behaviour["findings"]

    no_attack = (
        f"No deliberate tampering: levels stay near the recent baseline (max median {peak:.1f}σ), "
        "no periodic injected tone, "
        + ("and no channel repeats earlier telemetry." if has_replay_check
           else "and no earlier telemetry to check for replay.")
    )
    no_fault = (
        "No physical degradation: no frozen or missing samples, no broadband noise burst, "
        "and no slow ramp away from the baseline."
    )
    same = [f for f in findings if f["category"] == label]
    if label != "normal" and not same:
        other = "fault" if label == "attack" else "attack"
        return {
            "normal": "The fusion model's calibrated probability for an anomaly outweighs the clean behaviour scan.",
            other: f"The model's class probabilities favour {label.upper()} over {other.upper()}.",
        }
    if label == "attack":
        fault_hits = [f for f in findings if f["category"] == "fault"]
        why_not_fault = (
            f"Fault-like behaviour ({', '.join(sorted({f['title'] for f in fault_hits}))}) is present too, "
            "but the attack signature is deliberate and higher risk, so it takes priority."
            if fault_hits
            else "The anomaly is structured and intentional, not random degradation. " + no_fault
        )
        return {"normal": f"Concrete attack evidence on {len(same)} channel(s).", "fault": why_not_fault}
    if label == "fault":
        return {"normal": f"Concrete fault evidence on {len(same)} channel(s).", "attack": no_attack}
    return {"fault": no_fault, "attack": no_attack}


def build_verdict(behaviour: dict, model_label: str, model_confidence: float) -> dict:
    """Explain the fusion model's verdict with the behaviour evidence.

    The *label and confidence are the calibrated fusion model's* -- the same
    numbers ``evaluate.py`` measures. The fusion model already consumes the
    behaviour measurements as features; this function turns them into the
    human-readable justification and flags when the rule-based scan alone
    would have said something different.
    """
    b_label = behaviour["label"]
    label, confidence = model_label, float(model_confidence)
    same = [f for f in behaviour["findings"] if f["category"] == label]

    if label != "normal" and same:
        source = "model + behaviour evidence"
        primary = max(same, key=lambda f: f["strength"])
        affected = sorted({f["channel"] for f in same if f["behaviour"] == primary["behaviour"]})
        summary = f"{primary['title']} on {', '.join(affected)}. {primary['why']}"
        model_note = (
            f"The fusion model rates this {label.upper()} at {confidence:.0%} (calibrated), consistent "
            "with the behaviour evidence."
        )
        headline_detail = primary["title"].lower()
    elif label != "normal":
        source = "model"
        summary = (
            f"No single behaviour rule fired, but the fusion model rates this {label.upper()} at "
            f"{confidence:.0%} from the combined detector scores and near-threshold measurements. "
            "Treat it as an early warning for analyst review."
        )
        model_note = summary
        headline_detail = None
    elif b_label == "normal":
        source = "model + behaviour evidence"
        summary = behaviour["summary"]
        model_note = f"The fusion model rates this NORMAL at {confidence:.0%} (calibrated)."
        headline_detail = None
    else:
        source = "model (behaviour scan disagrees)"
        summary = (
            f"The behaviour scan flagged {behaviour['primary_behaviour'].replace('_', '-')} "
            f"({behaviour['summary'].split('.')[0]}), but the fusion model, weighing every detector, "
            f"rates the window NORMAL at {confidence:.0%}."
        )
        model_note = summary
        headline_detail = None

    if b_label != label and label != "normal" and b_label != "normal":
        model_note += (
            f" Note: the rule-based scan alone points to {b_label.upper()} "
            f"({behaviour['primary_behaviour'].replace('_', '-')})."
        )

    headline = {
        "attack": "Classified as a CYBER ATTACK",
        "fault": "Classified as an EQUIPMENT FAULT",
        "normal": "Classified as NORMAL telemetry",
    }[label]
    if headline_detail:
        headline += f" ({headline_detail})"

    return {
        "label": label,
        "confidence": confidence,
        "source": source,
        "headline": headline,
        "summary": summary,
        "model_note": model_note,
        "behaviour_label": b_label,
        "agrees_with_behaviour": b_label == label,
        "why_not": _why_not(label, behaviour),
    }
