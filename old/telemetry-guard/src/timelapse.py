"""Time-lapse of the detector reacting to scripted satellite passes.

Each scenario is one continuous telemetry stream (sliced from the training
satellite's own channel profile) with incidents separated by healthy
telemetry. The full hybrid pipeline slides across it window by window and
every frame records the verdict, every detector's output, and the raw
behaviour measurements (per channel) that the verdict was based on. This
shows *which values* in the stream cross *which threshold*, and when.

Run ``python -m src.timelapse [--scenario KEY]`` to render a GIF into
``artifacts/reports/``. The dashboard's Time-lapse tab plays the same frames
interactively.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from src import simulate
from src.models.rule_layer import JUMP_THRESHOLD, RANGE_THRESHOLD
from src.serve import Pipeline

REPORTS_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "reports"
TIMELAPSE_SESSION = "timelapse"
CONTEXT_STEPS = 256  # healthy samples the receiver has seen before the scenario starts

LABEL_COLORS = {"normal": "#16a34a", "fault": "#d97706", "attack": "#dc2626"}

# Segment: (name, anomaly_type, pattern, length, channels, params). Lengths are
# multiples of the stride so a replayed copy lines up exactly with windows
# already seen by the receiver.
_HEALTHY_LEAD = ("Healthy telemetry", "normal", None, 192, None, {})
_HEALTHY = ("Healthy telemetry", "normal", None, 128, None, {})
_INCIDENTS = {
    "drift": ("Sensor drift", "fault", "drift", 160, [1], {"magnitude": 5.0}),
    "stuck_at": ("Stuck-at sensor", "fault", "stuck_at", 128, [3], {}),
    "dropout": ("Sensor dropout", "fault", "dropout", 128, [5], {"magnitude": np.nan}),
    "noise_spike": ("Noise burst", "fault", "noise_spike", 128, [2], {"magnitude": 3.5}),
    "spoofing": ("Spoofing attack", "attack", "spoofing", 128, [0], {"spoof_val": 11.0}),
    "injection": ("Injection attack", "attack", "injection", 128, [4], {"inject_freq": 15.0, "inject_amp": 2.5}),
    "replay": ("Replay attack", "attack", "replay", 128, None, {}),
}

SCENARIOS = {
    "full_pass": {
        "title": "Full pass (all incidents)",
        "story": "Every fault and attack back to back, separated by healthy telemetry.",
        "segments": [_HEALTHY_LEAD] + [
            seg for key in ("drift", "stuck_at", "noise_spike", "spoofing", "injection", "replay")
            for seg in (_INCIDENTS[key], _HEALTHY)
        ],
    },
    "drift": {
        "title": "Sensor drift (fault)",
        "story": "ch_1 slowly ramps away from its baseline by +5 units over 160 steps, as a sensor losing "
                 "calibration would, then snaps back when it is recalibrated.",
    },
    "stuck_at": {
        "title": "Stuck-at sensor (fault)",
        "story": "ch_3 freezes and keeps reporting the exact same value for 128 steps, as a hung ADC would. "
                 "The level is normal; only the lack of variation gives it away.",
    },
    "dropout": {
        "title": "Sensor dropout (fault)",
        "story": "ch_5 stops delivering samples for 128 steps (lost link / dead sensor). The pipeline "
                 "interpolates the gap, but the raw stream shows the data is simply missing.",
    },
    "noise_spike": {
        "title": "Noise burst (fault)",
        "story": "ch_2 picks up a burst of random broadband noise (σ = 3.5) for 128 steps, as EMI or a "
                 "failing component would cause.",
    },
    "spoofing": {
        "title": "Spoofing attack",
        "story": "An attacker overrides ch_0 with a fake, almost perfectly steady value far beyond what "
                 "the sensor can physically report, for 128 steps.",
    },
    "injection": {
        "title": "Injection attack",
        "story": "An attacker adds a sharp, fast periodic tone (15 cycles per 64-step window) on top of "
                 "ch_4's real signal for 128 steps.",
    },
    "replay": {
        "title": "Replay attack",
        "story": "An attacker records 128 steps of healthy telemetry on every channel and re-transmits it, "
                 "hiding what the satellite is really doing. The replayed data looks perfectly normal.",
    },
}
for _key in _INCIDENTS:
    SCENARIOS[_key]["segments"] = [_HEALTHY_LEAD, _INCIDENTS[_key], _HEALTHY]

BEHAVIOUR_KIND = {
    "drift": "fault", "stuck_at": "fault", "dropout": "fault", "noise_spike": "fault",
    "spoofing": "attack", "replay": "attack", "injection": "attack",
}
BEHAVIOUR_NAMES = {
    "drift": "Drift", "stuck_at": "Stuck-at", "dropout": "Dropout", "noise_spike": "Noise burst",
    "spoofing": "Spoofing", "replay": "Replay", "injection": "Injection",
}


def _thr(key: str):
    """Threshold accessor: each channel carries its own calibrated thresholds."""
    return lambda f: f["thresholds"][key]


def _missing(f: dict) -> float:
    return f["missing_frac"]


# behaviour -> measurements that decide it: (label, value(f), op, threshold(f), fmt).
# op is ">=" / "<" for conditions that must hold, or None for context-only values.
CONDITIONS = {
    "drift": [
        ("Ramp across window", lambda f: abs(f["net_change"]), ">=", _thr("drift_net"), "{:.2f}σ"),
        ("Straight-line fit R²", lambda f: f["trend_r2"], ">=", _thr("drift_r2"), "{:.2f}"),
    ],
    "stuck_at": [
        ("Identical consecutive samples", lambda f: f["repeat_frac"], ">=", _thr("repeat_frac"), "{:.0%}"),
        ("Level vs baseline", lambda f: f["median_abs_z"], None, None, "{:.2f}σ"),
    ],
    "dropout": [
        ("Missing / zeroed samples", _missing, ">=", _thr("missing_frac"), "{:.0%}"),
    ],
    "noise_spike": [
        ("High-frequency energy", lambda f: f["hf_std"], ">=", _thr("hf_std"), "{:.2f}σ"),
        ("Power in a single tone", lambda f: f["hf_concentration"], "<", _thr("periodic_concentration"), "{:.0%}"),
    ],
    "spoofing": [
        ("Median level vs baseline", lambda f: f["median_abs_z"], ">=", _thr("spoof_level"), "{:.2f}σ"),
        ("Step-to-step jitter", lambda f: f["jitter"], None, _thr("natural_jitter"), "{:.3f}σ"),
    ],
    "injection": [
        ("High-frequency energy", lambda f: f["hf_std"], ">=", _thr("hf_std"), "{:.2f}σ"),
        ("Power in a single tone", lambda f: f["hf_concentration"], ">=", _thr("periodic_concentration"), "{:.0%}"),
        ("Tone frequency", lambda f: f["hf_peak_cycles"], None, None, "{} cycles/window"),
    ],
    "replay": [
        ("Samples that copy earlier telemetry", lambda f: f["replay_frac"], ">=", lambda f: 1e-9, "{:.0%}"),
        ("Copied from", lambda f: f["replay_lag"] or 0, None, None, "{} steps back"),
    ],
}


def evidence_ratio(behaviour: str, f: dict) -> float:
    """How close one channel is to meeting a behaviour's conditions (>= 1.0 means met)."""
    eps = 1e-9
    t = f["thresholds"]
    if behaviour == "drift":
        r = min(abs(f["net_change"]) / t["drift_net"], f["trend_r2"] / t["drift_r2"])
    elif behaviour == "stuck_at":
        r = f["repeat_frac"] / t["repeat_frac"]
    elif behaviour == "dropout":
        r = _missing(f) / t["missing_frac"]
    elif behaviour == "noise_spike":
        r = min(f["hf_std"] / t["hf_std"], t["periodic_concentration"] / max(f["hf_concentration"], eps))
    elif behaviour == "injection":
        r = min(f["hf_std"] / t["hf_std"], f["hf_concentration"] / t["periodic_concentration"])
    elif behaviour == "spoofing":
        smooth = min(f["median_abs_z"] / t["spoof_smooth_level"], t["natural_jitter"] / max(f["jitter"], eps))
        r = max(f["median_abs_z"] / t["spoof_level"], smooth)
    elif behaviour == "replay":
        r = 3.0 * f["replay_frac"] if f["replay_frac"] > 0 else (
            0.0 if not f.get("replay_ratio") else min(1.0, 1.0 / max(f["replay_ratio"], eps)))
    else:
        raise ValueError(behaviour)
    return float(min(r, 3.0))


def condition_rows(behaviour: str, f: dict) -> List[dict]:
    rows = []
    for label, value_fn, op, thr_fn, fmt in CONDITIONS[behaviour]:
        value = value_fn(f)
        thr = thr_fn(f) if thr_fn else None
        met = None
        if op == ">=":
            met = bool(value >= thr)
        elif op == "<":
            met = bool(value < thr)
        rows.append({
            "label": label,
            "value": "n/a" if not np.isfinite(value) else fmt.format(value),
            "rule": None if op is None else f"needs {'≥' if op == '>=' else '<'} {fmt.format(thr)}",
            "context": f"natural ≥ {fmt.format(thr)}" if op is None and thr is not None else None,
            "met": met,
        })
    return rows


def rule_rows(row: pd.Series) -> List[dict]:
    """Rule-layer and statistical measurements for one frame, with thresholds."""
    replay = row["replay_score"]
    return [
        {"label": "Peak |z| (range rule)", "value": f"{row['max_abs_val']:.2f}σ",
         "rule": f"fires > {RANGE_THRESHOLD:.0f}σ", "met": bool(row["range_rule"]), "kind": "attack"},
        {"label": "Largest step jump (jump rule)", "value": f"{row['max_step_jump']:.2f}σ",
         "rule": f"fires > {JUMP_THRESHOLD:.0f}σ", "met": bool(row["jump_rule"]), "kind": "attack"},
        {"label": "Copied samples (replay search)", "value": f"{replay:.0%}",
         "rule": "fires > 0%", "met": bool(row["replay_rule"]), "kind": "attack"},
        {"label": "Mean |z| (statistical)", "value": f"{row['mean_abs_z']:.2f}σ", "rule": None, "met": None},
        {"label": "EWMA residual (statistical)", "value": f"{row['ewma_score']:.2f}σ", "rule": None, "met": None},
    ]


def build_scenario(pipeline: Pipeline, key: str = "full_pass", offset: int = 5000, seed: int = 7) -> tuple:
    """Return (raw_stream [T, C], per-step truth labels [T], incidents DataFrame)."""
    segments = SCENARIOS[key]["segments"]
    total = sum(seg[3] for seg in segments)
    profile_rng = np.random.default_rng(int(pipeline.meta.get("seed", 42)))
    context = int(pipeline.meta.get("n_steps", 20000))
    full = simulate._make_base_signal(profile_rng, context, pipeline.n_channels)
    offset = min(offset, context - total)
    stream = full[offset:offset + total].copy()
    truth = np.array(["normal"] * total, dtype=object)

    rng = np.random.default_rng(seed)
    incidents = []
    start = 0
    for name, kind, pattern, length, channels, params in segments:
        end = start + length
        if kind == "fault":
            stream = simulate.inject_fault(
                stream, pattern, affected_channels=channels, start=start, end=end,
                seed=int(rng.integers(1 << 31)), **params,
            )
        elif kind == "attack" and pattern == "replay":
            # The attacker re-transmits the telemetry recorded just before, on every channel.
            stream[start:end] = stream[start - length:start]
        elif kind == "attack":
            if pattern == "injection":
                # Keep the tone at the same cycles-per-window the models were trained on.
                params = {**params, "inject_freq": params["inject_freq"] * length / pipeline.window_size}
            stream = simulate.inject_attack(
                stream, pattern, affected_channels=channels, start=start, end=end,
                seed=int(rng.integers(1 << 31)), **params,
            )
        if kind != "normal":
            truth[start:end] = kind
            chans = channels if channels is not None else list(range(pipeline.n_channels))
            incidents.append({
                "name": name, "kind": kind, "pattern": pattern, "start": start, "end": end,
                "channel_ids": list(chans),
                "channels": ", ".join(pipeline.channel_cols[c] for c in chans),
            })
        start = end
    return stream, truth, pd.DataFrame(incidents)


def scenario_context(pipeline: Pipeline, offset: int = 5000, steps: int = CONTEXT_STEPS) -> np.ndarray:
    """Healthy telemetry the receiver saw just before the scenario starts."""
    profile_rng = np.random.default_rng(int(pipeline.meta.get("seed", 42)))
    full = simulate._make_base_signal(profile_rng, int(pipeline.meta.get("n_steps", 20000)), pipeline.n_channels)
    offset = max(steps, min(offset, len(full)))
    return full[offset - steps:offset].copy()


def run_timelapse(
    pipeline: Pipeline,
    stream: np.ndarray,
    truth: np.ndarray,
    stride: Optional[int] = None,
    context: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Slide the pipeline over the stream; one row per window (frame).

    Runs in its own session; ``context`` (healthy samples preceding the
    stream) is fed first so early windows have a baseline."""
    w = pipeline.window_size
    stride = stride or pipeline.stride
    pipeline.reset_history(TIMELAPSE_SESSION)
    offset = 0
    if context is not None and len(context):
        pipeline.session(TIMELAPSE_SESSION).buffer.append(np.asarray(context, dtype=float), t_start=0)
        offset = len(context)
    rows = []
    try:
        for t0 in range(0, len(stream) - w + 1, stride):
            window = stream[t0:t0 + w]
            diag = pipeline.diagnose_window(window, t_start=offset + t0, use_history=True,
                                            session_id=TIMELAPSE_SESSION)
            labels, counts = np.unique(truth[t0:t0 + w], return_counts=True)
            anomalous = {lab: c for lab, c in zip(labels, counts) if lab != "normal"}
            true_label = max(anomalous, key=anomalous.get) if anomalous and max(anomalous.values()) >= w // 2 else "normal"
            probs = diag["component_scores"]["sequence_probs"]
            rule, stat, behaviour = diag["rule_details"], diag["statistical_details"], diag["behaviour"]
            channels = behaviour["channels"]
            rows.append({
                "t_start": t0,
                "t_end": t0 + w,
                "true_label": true_label,
                "verdict": diag["label"],
                "confidence": diag["confidence"],
                "source": diag["verdict"]["source"],
                "headline": diag["verdict"]["headline"],
                "summary": diag["verdict"]["summary"],
                "model_label": diag["model_label"],
                "statistical": diag["component_scores"]["statistical"],
                "rule": diag["component_scores"]["rule"],
                "lstm_fault": probs["fault"],
                "lstm_attack": probs["attack"],
                "range_rule": bool(rule["range_triggered"]),
                "jump_rule": bool(rule["jump_triggered"]),
                "replay_rule": bool(rule["replay_triggered"]),
                "max_abs_val": rule["max_abs_val"],
                "max_step_jump": rule["max_step_jump"],
                "min_history_mse": rule["min_history_mse"],
                "replay_score": rule["replay_score"],
                "mean_abs_z": stat["mean_abs_z"],
                "ewma_score": stat["ewma_score"],
                "primary_behaviour": behaviour["primary_behaviour"],
                "findings": [{k: f[k] for k in ("channel", "behaviour", "category", "evidence")} for f in behaviour["findings"]],
                "channels": channels,
                **{f"ev_{b}": max(evidence_ratio(b, f) for f in channels) for b in CONDITIONS},
            })
    finally:
        pipeline.reset_history(TIMELAPSE_SESSION)
    return pd.DataFrame(rows)


def focus_for_frame(row: pd.Series, incidents: pd.DataFrame, channel_cols: List[str]) -> tuple:
    """(behaviour, channel indices) to zoom in on: the incident in the window, else the strongest finding."""
    best, best_overlap = None, 0
    for _, inc in incidents.iterrows():
        overlap = min(row["t_end"], inc["end"]) - max(row["t_start"], inc["start"])
        if overlap > best_overlap:
            best, best_overlap = inc, overlap
    if best is not None:
        return best["pattern"], list(best["channel_ids"])
    if row["primary_behaviour"]:
        chans = [channel_cols.index(f["channel"]) for f in row["findings"] if f["behaviour"] == row["primary_behaviour"]]
        return row["primary_behaviour"], chans
    return None, []


def channel_offsets(pipeline: Pipeline, spacing: float = 6.0) -> np.ndarray:
    """Vertical offset per channel so z-scored channels stack without overlapping."""
    return -spacing * np.arange(pipeline.n_channels)


def normalized_stream(pipeline: Pipeline, stream: np.ndarray) -> np.ndarray:
    """z-scored stream for display; missing samples stay NaN."""
    return np.clip((stream - pipeline.mean_) / pipeline.std_, -6.0, 6.0)


def stacked_stream(
    pipeline: Pipeline, z: np.ndarray, gain: float = 0.35, half_height: float = 2.8, trend_window: int = 384,
) -> np.ndarray:
    """Per-channel traces for the stacked overview, each centred on its slow baseline and scaled by its
    own step-to-step sensor noise.

    Natural jitter is ~0.1σ, invisible on a shared axis spanning dozens of σ; without this a frozen
    channel looks identical to a live one. The baseline is a rolling median over ``trend_window``
    steps, which must stay > 2x the longest incident so incidents don't drag it along. Values are
    clipped to the channel's band so large excursions (spoofing, drift) saturate instead of
    overlapping neighbours.
    """
    centre = pd.DataFrame(z).rolling(trend_window, center=True, min_periods=1).median().to_numpy()
    d = np.abs(np.diff(z, axis=0))
    d[d < 1e-9] = np.nan  # frozen / missing stretches must not shrink the noise estimate
    noise = np.nan_to_num(np.nanmedian(d, axis=0), nan=1.0)
    scaled = (z - centre) * (gain / np.maximum(noise, 1e-6))
    return np.clip(scaled, -half_height, half_height) + channel_offsets(pipeline)


def render_gif(key: str = "full_pass", out_path: Optional[Path] = None, fps: int = 8, frame_step: int = 1) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    out_path = out_path or REPORTS_DIR / ("timelapse.gif" if key == "full_pass" else f"timelapse_{key}.gif")
    pipeline = Pipeline()
    stream, truth, incidents = build_scenario(pipeline, key)
    frames = run_timelapse(pipeline, stream, truth, context=scenario_context(pipeline))
    stacked = stacked_stream(pipeline, normalized_stream(pipeline, stream))
    offsets = channel_offsets(pipeline)
    T, w = len(stream), pipeline.window_size

    fig = plt.figure(figsize=(13, 8.6), dpi=80)
    gs = fig.add_gridspec(4, 1, height_ratios=[4.2, 2.0, 0.55, 1.2], hspace=0.35)
    ax_sig, ax_score, ax_rib, ax_txt = (fig.add_subplot(gs[i]) for i in range(4))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.02)

    for _, inc in incidents.iterrows():
        for ax in (ax_sig, ax_score):
            ax.axvspan(inc["start"], inc["end"], color=LABEL_COLORS[inc["kind"]], alpha=0.10, lw=0)
        chans = "all channels" if len(inc["channel_ids"]) == pipeline.n_channels else inc["channels"]
        ax_sig.text((inc["start"] + inc["end"]) / 2, 6.8, f"{inc['name']}\n({chans})",
                    ha="center", va="bottom", fontsize=8, color=LABEL_COLORS[inc["kind"]], fontweight="bold")
        if inc["pattern"] == "replay":
            src = (inc["start"] - (inc["end"] - inc["start"]), inc["start"])
            ax_sig.axvspan(*src, fc="none", ec="#dc2626", hatch="//", alpha=0.25, lw=0)
            ax_sig.text(sum(src) / 2, offsets[-1] - 4.0, "recorded here, replayed next",
                        ha="center", va="bottom", fontsize=7.5, color="#dc2626", style="italic")

    sig_lines = [ax_sig.plot([], [], lw=0.9)[0] for _ in range(pipeline.n_channels)]
    ax_sig.set_xlim(0, T)
    ax_sig.set_ylim(offsets[-1] - 4.5, 12.5)
    ax_sig.set_yticks(offsets, pipeline.channel_cols)
    ax_sig.set_title("Telemetry stream (each channel scaled to its own sensor noise) -- shaded = injected incident, box = window being analysed",
                     fontsize=10, loc="left")
    win_box = Rectangle((0, offsets[-1] - 4.2), w, 11.0 - offsets[-1], fill=True, fc="#38bdf8", alpha=0.18, ec="#0284c7", lw=1.5)
    ax_sig.add_patch(win_box)

    score_specs = [
        ("statistical", "Statistical deviation", "#6366f1"),
        ("rule", "Safety rule layer", "#0f172a"),
        ("lstm_fault", "LSTM P(fault)", "#d97706"),
        ("lstm_attack", "LSTM P(attack)", "#dc2626"),
    ]
    score_lines = {k: ax_score.plot([], [], lw=1.6, label=lbl, color=c)[0] for k, lbl, c in score_specs}
    ax_score.set_xlim(0, T)
    ax_score.set_ylim(-0.03, 1.05)
    ax_score.set_title("Detector outputs (plotted at window end)", fontsize=10, loc="left")
    ax_score.legend(loc="upper left", ncol=4, fontsize=8, frameon=False)

    ax_rib.set_xlim(0, T)
    ax_rib.set_ylim(0, 2)
    ax_rib.set_yticks([0.5, 1.5], ["Verdict", "Truth"])
    ax_rib.set_xticks([])
    ax_txt.axis("off")
    verdict_txt = ax_txt.text(0.0, 0.98, "", fontsize=13, fontweight="bold", va="top", transform=ax_txt.transAxes)
    detail_txt = ax_txt.text(0.0, 0.66, "", fontsize=9, va="top", color="#334155", transform=ax_txt.transAxes)
    title = fig.suptitle("", fontsize=13, fontweight="bold", x=0.07, ha="left")

    step = int(frames["t_start"].diff().iloc[1]) if len(frames) > 1 else w
    ribbon_drawn = set()

    def draw(i):
        row = frames.iloc[i]
        t_end = int(row["t_end"])
        x = np.arange(t_end)
        for c, line in enumerate(sig_lines):
            line.set_data(x, stacked[:t_end, c])
        win_box.set_x(row["t_start"])
        seen = frames.iloc[: i + 1]
        for k, line in score_lines.items():
            line.set_data(seen["t_end"], seen[k])
        for j in range(i + 1):
            if j not in ribbon_drawn:
                r = frames.iloc[j]
                ax_rib.add_patch(Rectangle((r["t_end"] - step, 0), step, 1, color=LABEL_COLORS[r["verdict"]], lw=0))
                ax_rib.add_patch(Rectangle((r["t_end"] - step, 1), step, 1, color=LABEL_COLORS[r["true_label"]], lw=0))
                ribbon_drawn.add(j)
        behaviour, chans = focus_for_frame(row, incidents, pipeline.channel_cols)
        measured = ""
        if behaviour and chans:
            f = row["channels"][chans[0]]
            parts = [
                f"{c['label']} = {c['value']}" + (f" ({c['rule']} {'MET' if c['met'] else 'not met'})" if c["rule"] else "")
                for c in condition_rows(behaviour, f)
            ]
            measured = f"{BEHAVIOUR_NAMES[behaviour]} check on {pipeline.channel_cols[chans[0]]}: " + "; ".join(parts)
        rules = [n for n, on in (("range", row["range_rule"]), ("jump", row["jump_rule"]), ("replay", row["replay_rule"])) if on]
        title.set_text(f"telemetry-guard time-lapse: {SCENARIOS[key]['title']}   |   t = {t_end}   |   window {i + 1}/{len(frames)}")
        verdict_txt.set_text(f"{row['headline']}  --  {row['confidence']:.0%} confidence   [truth: {row['true_label'].upper()}]")
        verdict_txt.set_color(LABEL_COLORS[row["verdict"]])
        detail_txt.set_text(
            f"{measured}\nEvidence: {row['source']}  |  fusion model said {row['model_label'].upper()}  |  "
            f"rules fired: {', '.join(rules) or 'none'}\n{row['summary'][:200]}"
        )
        return []

    anim = FuncAnimation(fig, draw, frames=list(range(0, len(frames), frame_step)), blit=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="full_pass")
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--frame-step", type=int, default=1, help="render every Nth window")
    args = parser.parse_args()
    for k in (SCENARIOS if args.scenario == "all" else [args.scenario]):
        print(f"Wrote {render_gif(k, fps=args.fps, frame_step=args.frame_step)}")
