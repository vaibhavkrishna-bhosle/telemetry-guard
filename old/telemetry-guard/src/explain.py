"""Model-level explanations for one diagnosed window (explainable AI).

``src/behaviour.py`` explains a window with hand-written behaviour rules. This
module explains the *trained model's* decision, so an operator can see why
the AI classified an event as a fault or a cyber attack:

* **Sensor attribution** -- channels are replaced by healthy sensor noise at
  their baseline (occlusion) and the whole hybrid pipeline is re-run. A
  sensor's contribution is the mean of (a) how much the predicted class's
  probability drops when that sensor alone is healed and (b) how much it
  rises when that sensor alone is left abnormal -- the two end terms of its
  Shapley value, so sensors tampered together are each credited. This is
  model-agnostic: it covers the statistical detector, the sequence model,
  the rule layer, the behaviour scan and the fusion classifier together.
* **Counterfactual** -- the smallest set of sensors which, once restored to
  healthy behaviour, changes the verdict ("if ch_2 had behaved normally the
  window would be classified NORMAL").
* **Detector and feature attribution** -- which detector outputs and fusion
  features drove the fusion classifier, measured by swapping each one for
  its value on the fully healthy reference window.
* **Abnormal values** -- for every implicated sensor: the expected range,
  the observed values, the peak deviation and the exact samples
  (timesteps) that are abnormal, in the sensor's original units when the
  scaler is known.
* **Narrative** -- the above as plain sentences.

Occlusion is used instead of SHAP because the explained quantity is the
whole pipeline (four detectors feeding a calibrated tree ensemble), whose
inputs are raw windows rather than a fixed tabular feature vector. It needs
no extra dependency and is deterministic (the healthy replacement noise uses
a fixed seed).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.behaviour import BEHAVIOUR_TITLES
from src.preprocess import LABELS, NOISE_UNITS
from src.stream import WindowView

if TYPE_CHECKING:  # pragma: no cover
    from src.hybrid import HybridModel

OCCLUSION_SEED = 1234
EXPECTED_BAND_SIGMA = 3.0  # healthy samples stay within +-3 sensor-noise sigma
MAX_LISTED_SAMPLES = 12
MIN_CONTRIBUTION = 0.05  # attribution below this is "no meaningful influence"
TOP_FEATURES = 8

DETECTOR_GROUPS: Dict[str, Tuple[int, ...]] = {
    "Statistical detector": (0,),
    "Sequence model": (1, 2, 3),
    "Rule layer": (4,),
    "Context availability": (5,),
}
BEHAVIOUR_GROUP = "Behaviour scan"

FEATURE_LABELS = {
    "stat_score": "statistical anomaly score",
    "seq_p_normal": "sequence model P(normal)",
    "seq_p_fault": "sequence model P(fault)",
    "seq_p_attack": "sequence model P(attack)",
    "rule_score": "rule-layer score",
    "has_context": "baseline context available",
    "bh_missing_max": "share of missing samples",
    "bh_repeat_max": "share of repeated (frozen) values",
    "bh_smooth_max": "unnatural smoothness at an offset level",
    "bh_level_max": "level offset vs spoofing limit",
    "bh_peak_max": "peak deviation (sigma)",
    "bh_hf_ratio_max": "high-frequency energy vs limit",
    "bh_tone_score": "periodic tone (injection) score",
    "bh_broadband_score": "broadband noise-burst score",
    "bh_drift_score": "linear drift score",
    "bh_replay_frac": "share of replayed telemetry",
    "bh_n_attack": "channels with attack evidence",
    "bh_n_fault": "channels with fault evidence",
    "bh_attack_strength": "strongest attack evidence",
    "bh_fault_strength": "strongest fault evidence",
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def noise_sigma(calibration, n_channels: int) -> np.ndarray:
    """Per-channel healthy sensor-noise std in model (z) units."""
    ref = getattr(calibration, "reference", None) or {}
    jit = ref.get("typical_jitter")
    if jit and len(jit) == n_channels:
        # Step-to-step std of white noise is sqrt(2) x its sample std.
        sig = np.asarray(jit, dtype=float) / np.sqrt(2.0)
    else:
        sig = np.full(n_channels, 1.0 / NOISE_UNITS)
    return np.maximum(sig, 1e-3)


def _empty_replay() -> dict:
    return {"matched_frac": 0.0, "n_chunks": 0, "best_ratio": None, "best_mse": None, "lag": None}


def healthy_view(view: WindowView, channels: Sequence[int], sigma: np.ndarray) -> WindowView:
    """Copy of ``view`` with ``channels`` replaced by healthy noise at their baseline."""
    z_rel = np.array(view.z_rel, dtype=float, copy=True)
    z = np.array(view.z, dtype=float, copy=True)
    miss = np.array(view.missing, dtype=bool, copy=True)
    replay = [dict(r) for r in view.replay] if view.replay else [_empty_replay() for _ in range(z.shape[1])]
    w = z.shape[0]
    for ch in channels:
        rng = np.random.default_rng(OCCLUSION_SEED + int(ch))
        noise = rng.normal(0.0, sigma[ch], size=w)
        z_rel[:, ch] = noise
        z[:, ch] = view.baseline[ch] + noise
        miss[:, ch] = False
        replay[ch] = _empty_replay()
    return replace(view, z=z, z_rel=z_rel, missing=miss, replay=replay)


def _split(X: np.ndarray) -> tuple:
    return X[:, 0], X[:, 1:4], X[:, 4], X[:, 5:]


def _feature_matrix(comp: dict) -> np.ndarray:
    return np.column_stack([comp["stat"], comp["seq"], comp["rule"], comp["extra"]])


def _pct(p: float) -> str:
    return f"{100 * p:.0f}%"


# --------------------------------------------------------------------------- #
# Abnormal values
# --------------------------------------------------------------------------- #


def _abnormal_mask(z_rel: np.ndarray, missing: np.ndarray, sigma: float, behaviour: Optional[str],
                   replay: Optional[dict], chunk: int = 8) -> np.ndarray:
    """Which samples of one channel carry the abnormal behaviour."""
    w = len(z_rel)
    band = EXPECTED_BAND_SIGMA * sigma
    if behaviour == "dropout":
        return missing.copy()
    if behaviour == "stuck_at":
        d = np.abs(np.diff(z_rel)) < 1e-9
        mask = np.zeros(w, dtype=bool)
        mask[1:] |= d
        mask[:-1] |= d
        return mask
    if behaviour in ("injection", "noise_spike"):
        t = np.arange(w)
        trend = np.polyval(np.polyfit(t, z_rel, 1), t)
        return np.abs(z_rel - trend) > band
    if behaviour == "replay":
        rep = replay or {}
        offsets = rep.get("matched_offsets")
        mask = np.zeros(w, dtype=bool)
        if offsets:
            size = int(rep.get("chunk", chunk))
            for o in offsets:
                mask[max(o, 0):o + size] = True
            return mask
        if float(rep.get("matched_frac", 0.0)) > 0:
            # Legacy evidence without chunk positions: the whole window is suspect.
            mask[:] = True
            return mask
    return missing | (np.abs(z_rel) > band)


def abnormal_values(
    view: WindowView,
    channel_names: List[str],
    channels: Sequence[int],
    behaviour_by_channel: Dict[str, str],
    sigma: np.ndarray,
    scaler: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> List[dict]:
    """Expected range, observed values and abnormal samples for each channel."""
    out = []
    w = view.z.shape[0]
    for ch in channels:
        name = channel_names[ch]
        bh = behaviour_by_channel.get(name)
        z_rel = np.asarray(view.z_rel[:, ch], dtype=float)
        miss = np.asarray(view.missing[:, ch], dtype=bool)
        rep = view.replay[ch] if view.replay else None
        mask = _abnormal_mask(z_rel, miss, sigma[ch], bh, rep)

        base = float(view.baseline[ch])
        band = EXPECTED_BAND_SIGMA * sigma[ch]
        if scaler is not None:
            mean, unit = float(scaler[0][ch]), float(scaler[1][ch])
            to_units = lambda zz: zz * unit + mean  # noqa: E731
            units = "raw"
        else:
            to_units = lambda zz: zz  # noqa: E731
            units = "z"
        values = to_units(np.asarray(view.z[:, ch], dtype=float))
        values = np.where(miss, np.nan, values)
        lo, hi = to_units(base - band), to_units(base + band)
        expected = to_units(base)

        dev = np.abs(z_rel) / sigma[ch]
        dev_valid = np.where(miss, -np.inf, dev)
        if np.any(mask & ~miss):
            idx = int(np.argmax(np.where(mask, dev_valid, -np.inf)))
        else:
            idx = int(np.argmax(dev_valid)) if np.any(~miss) else 0
        peak_val = None if miss[idx] else float(values[idx])

        abn_idx = np.flatnonzero(mask)
        samples = [
            {
                "index": int(i),
                "t": int(view.t_start + i),
                "value": None if miss[i] else float(values[i]),
                "missing": bool(miss[i]),
                "deviation_sigma": None if miss[i] else float(z_rel[i] / sigma[ch]),
            }
            for i in abn_idx[:MAX_LISTED_SAMPLES]
        ]
        finite = values[np.isfinite(values)]
        out.append({
            "channel": name,
            "behaviour": bh,
            "behaviour_title": BEHAVIOUR_TITLES.get(bh, "Model-flagged deviation") if bh else "Model-flagged deviation",
            "units": units,
            "expected_value": float(expected),
            "expected_low": float(min(lo, hi)),
            "expected_high": float(max(lo, hi)),
            "observed_min": float(finite.min()) if finite.size else None,
            "observed_max": float(finite.max()) if finite.size else None,
            "observed_median": float(np.median(finite)) if finite.size else None,
            "peak": {
                "index": idx,
                "t": int(view.t_start + idx),
                "value": peak_val,
                "deviation_sigma": None if miss[idx] else float(z_rel[idx] / sigma[ch]),
            },
            "n_abnormal": int(mask.sum()),
            "n_missing": int(miss.sum()),
            "n_samples": int(w),
            "first_t": int(view.t_start + abn_idx[0]) if abn_idx.size else None,
            "last_t": int(view.t_start + abn_idx[-1]) if abn_idx.size else None,
            "samples": samples,
            "mask": mask.tolist(),
            "values": [None if not np.isfinite(v) else float(v) for v in values],
        })
    return out


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return "missing"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.3g}" if a < 1 else f"{v:.2f}"


def describe_abnormal(av: dict) -> str:
    """One sentence about one sensor's abnormal values."""
    name = av["channel"]
    rng = f"{_fmt(av['expected_low'])} to {_fmt(av['expected_high'])}"
    span = (f" between t={av['first_t']} and t={av['last_t']}" if av["first_t"] is not None
            and av["first_t"] != av["last_t"] else (f" at t={av['first_t']}" if av["first_t"] is not None else ""))
    count = f"{av['n_abnormal']} of {av['n_samples']} samples are abnormal{span}"
    bh = av["behaviour"]
    if bh == "dropout":
        return f"{name}: {av['n_missing']} of {av['n_samples']} samples are missing{span}; expected readings near {_fmt(av['expected_value'])}."
    if bh == "stuck_at":
        return (f"{name}: frozen at {_fmt(av['observed_median'])} ({count}); a live sensor fluctuates within {rng}.")
    if bh == "replay":
        return (f"{name}: {count} (an exact copy of earlier telemetry); values {_fmt(av['observed_min'])} to "
                f"{_fmt(av['observed_max'])} look plausible, which is what makes replay hard to spot.")
    peak = av["peak"]
    dev = peak["deviation_sigma"]
    dev_txt = f" ({dev:+.1f}σ of sensor noise)" if dev is not None else ""
    return (f"{name}: expected {rng}, observed {_fmt(av['observed_min'])} to {_fmt(av['observed_max'])}; "
            f"peak {_fmt(peak['value'])} at t={peak['t']}{dev_txt}; {count}.")


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #


def explain_window(
    model: "HybridModel",
    view: WindowView,
    comp: dict,
    proba: np.ndarray,
    scaler: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> dict:
    """Explain the hybrid model's verdict on one window.

    ``comp`` / ``proba`` are the window's components and calibrated
    probabilities, as already computed by :meth:`HybridModel.diagnose`.
    """
    names = model.channel_cols
    n_ch = len(names)
    proba = np.asarray(proba, dtype=float).reshape(-1)
    label_id = int(np.argmax(proba))
    label = LABELS[label_id]
    p_label = float(proba[label_id])
    sigma = noise_sigma(model.calibration, n_ch)
    behaviour = comp["behaviour"][0]
    bh_by_channel = {}
    for f in sorted(behaviour["findings"], key=lambda f: f["strength"]):
        bh_by_channel[f["channel"]] = f["behaviour"]

    # ---- 1. Sensor attribution, two-sided occlusion (approximate Shapley):
    #   drop  = P(label) - P(label | this sensor healed)            (leave-one-out)
    #   alone = P(label | only this sensor abnormal) - P(label | all healed)
    # Leave-one-out alone under-credits sensors that are tampered together
    # (healing one leaves the other to give the attack away); keep-one-in
    # alone over-credits interactions. Their mean is the Shapley value's
    # first-and-last-position terms and handles both cases.
    all_ch = list(range(n_ch))
    views = [healthy_view(view, [c], sigma) for c in all_ch]
    views += [healthy_view(view, [o for o in all_ch if o != c], sigma) for c in all_ch]
    views.append(healthy_view(view, all_ch, sigma))
    occ_comp = model.components(views)
    occ_proba = model.predict_proba_from(occ_comp)
    loo_proba, alone_proba, ref_proba = occ_proba[:n_ch], occ_proba[n_ch:2 * n_ch], occ_proba[-1]

    sensors = []
    for c in all_ch:
        p, pa = loo_proba[c], alone_proba[c]
        drop = float(p_label - p[label_id])
        alone = float(pa[label_id] - ref_proba[label_id])
        sensors.append({
            "channel": names[c],
            "contribution": 0.5 * (drop + alone),
            "drop_without": drop,
            "gain_alone": alone,
            "p_label_without": float(p[label_id]),
            "p_label_alone": float(pa[label_id]),
            "label_without": LABELS[int(np.argmax(p))],
            "label_alone": LABELS[int(np.argmax(pa))],
            "probabilities_without": {LABELS[i]: float(p[i]) for i in range(3)},
            "behaviour": bh_by_channel.get(names[c]),
        })
    pos_total = sum(max(s["contribution"], 0.0) for s in sensors)
    for s in sensors:
        s["share"] = float(max(s["contribution"], 0.0) / pos_total) if pos_total > 1e-9 else 0.0
    sensors.sort(key=lambda s: s["contribution"], reverse=True)

    # ---- 2. Counterfactual: smallest prefix of sensors that flips the verdict.
    counterfactual = None
    if label != "normal":
        order = [names.index(s["channel"]) for s in sensors if s["contribution"] >= MIN_CONTRIBUTION]
        for ch_name in bh_by_channel:
            idx = names.index(ch_name)
            if idx not in order:
                order.append(idx)
        if order:
            prefix_views = [healthy_view(view, order[:k], sigma) for k in range(2, len(order) + 1)]
            prefix_proba = [loo_proba[order[0]]]
            if prefix_views:
                prefix_proba += list(model.predict_proba_from(model.components(prefix_views)))
            for k, p in enumerate(prefix_proba, start=1):
                new_label = LABELS[int(np.argmax(p))]
                if new_label != label:
                    chans = [names[i] for i in order[:k]]
                    counterfactual = {
                        "achieved": True,
                        "channels": chans,
                        "label_after": new_label,
                        "probabilities_after": {LABELS[i]: float(p[i]) for i in range(3)},
                        "text": (
                            f"If {', '.join(chans)} had behaved like {'a healthy sensor' if k == 1 else 'healthy sensors'}, "
                            f"the model would classify this window as {new_label.upper()} "
                            f"({_pct(float(p[int(np.argmax(p))]))}) instead of {label.upper()}."
                        ),
                    }
                    break
        if counterfactual is None:
            counterfactual = {
                "achieved": False,
                "channels": [names[i] for i in order],
                "label_after": label,
                "probabilities_after": {LABELS[i]: float(ref_proba[i]) for i in range(3)},
                "text": (
                    f"Restoring individual sensors does not change the verdict: the {label.upper()} decision rests on "
                    "the window as a whole (or on its missing baseline context) rather than on specific sensors."
                ),
            }

    # ---- 3. Detector / feature attribution on the fusion classifier.
    from src.hybrid import FUSION_FEATURE_NAMES  # local: avoid import cycle

    X = _feature_matrix(comp)[:1]
    X_ref = _feature_matrix(occ_comp)[-1:]
    n_feat = X.shape[1]
    groups = dict(DETECTOR_GROUPS)
    groups[BEHAVIOUR_GROUP] = tuple(range(6, n_feat))
    rows, keys = [], []
    for gname, idx in groups.items():
        Xg = X.copy()
        Xg[0, list(idx)] = X_ref[0, list(idx)]
        rows.append(Xg[0])
        keys.append(("group", gname))
    for j in range(n_feat):
        if X[0, j] == X_ref[0, j]:
            continue
        Xj = X.copy()
        Xj[0, j] = X_ref[0, j]
        rows.append(Xj[0])
        keys.append(("feature", j))
    swap_proba = model.fusion.predict_proba(*_split(np.asarray(rows))) if rows else np.empty((0, 3))

    detectors, features = [], []
    for (kind, key), p in zip(keys, swap_proba):
        drop = float(p_label - p[label_id])
        if kind == "group":
            detectors.append({"detector": key, "contribution": drop})
        else:
            fname = FUSION_FEATURE_NAMES[key] if key < len(FUSION_FEATURE_NAMES) else f"f{key}"
            features.append({
                "feature": fname,
                "description": FEATURE_LABELS.get(fname, fname),
                "value": float(X[0, key]),
                "reference": float(X_ref[0, key]),
                "contribution": drop,
            })
    detectors.sort(key=lambda d: d["contribution"], reverse=True)
    features.sort(key=lambda f: abs(f["contribution"]), reverse=True)
    features = features[:TOP_FEATURES]

    # ---- 4. Abnormal values for the implicated sensors.
    implicated = [names.index(s["channel"]) for s in sensors if s["contribution"] >= MIN_CONTRIBUTION]
    for ch_name in bh_by_channel:
        if names.index(ch_name) not in implicated:
            implicated.append(names.index(ch_name))
    if label == "normal":
        implicated = [names.index(n) for n in bh_by_channel]
    abnormal = abnormal_values(view, names, implicated, bh_by_channel, sigma, scaler)

    # ---- 5. Narrative.
    primary = (sensors[0] if label != "normal" and sensors and sensors[0]["contribution"] >= MIN_CONTRIBUTION
               else None)
    narrative = []
    if label == "normal":
        narrative.append(
            f"The model classifies this window as NORMAL ({_pct(p_label)}). Replacing any single sensor with "
            f"healthy noise changes that probability by at most {_pct(max(abs(s['contribution']) for s in sensors))}, "
            "so no sensor carries anomalous evidence."
        )
    else:
        kind = "a CYBER ATTACK" if label == "attack" else "an EQUIPMENT FAULT"
        if primary is not None:
            bh = primary["behaviour"]
            bh_txt = f" showing {BEHAVIOUR_TITLES[bh].lower()}" if bh else ""
            narrative.append(
                f"The model classifies this window as {kind} ({_pct(p_label)}). The most influential sensor is "
                f"{primary['channel']}{bh_txt} ({_pct(primary['share'])} of the total sensor attribution): on its "
                f"own it raises P({label}) to {_pct(primary['p_label_alone'])}, and with it restored to healthy "
                f"behaviour P({label}) is {_pct(primary['p_label_without'])}."
            )
            others = [s["channel"] for s in sensors[1:] if s["contribution"] >= MIN_CONTRIBUTION]
            if others:
                narrative.append(f"Other contributing sensors: {', '.join(others)}.")
        else:
            narrative.append(
                f"The model classifies this window as {kind} ({_pct(p_label)}), but no single sensor dominates the "
                "decision; the evidence is spread across the window."
            )
        narrative.extend(describe_abnormal(av) for av in abnormal)
        if detectors and detectors[0]["contribution"] >= MIN_CONTRIBUTION:
            top = [d for d in detectors if d["contribution"] >= MIN_CONTRIBUTION][:2]
            narrative.append(
                "Inside the fusion model the decision is driven mainly by the "
                + " and the ".join(f"{d['detector'].lower()} (−{_pct(d['contribution'])} without it)" for d in top)
                + "."
            )
        if counterfactual is not None:
            narrative.append(counterfactual["text"])

    return {
        "method": "two-sided occlusion (approximate Shapley): sensors replaced by healthy noise at their baseline, whole pipeline re-run",
        "label": label,
        "confidence": p_label,
        "primary_sensor": primary["channel"] if primary else None,
        "sensor_attribution": sensors,
        "counterfactual": counterfactual,
        "detector_attribution": detectors,
        "feature_attribution": features,
        "abnormal_values": abnormal,
        "reference_probabilities": {LABELS[i]: float(ref_proba[i]) for i in range(3)},
        "narrative": narrative,
    }
