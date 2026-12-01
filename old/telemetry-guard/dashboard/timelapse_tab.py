"""Time-lapse tab: play a scripted pass window by window and show the
measurements in the data stream that drive every verdict."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src import timelapse as tl
from src.models.rule_layer import RANGE_THRESHOLD
from src.serve import Pipeline

LABEL_COLORS = tl.LABEL_COLORS
COLOR_SCALE = alt.Scale(domain=list(LABEL_COLORS), range=list(LABEL_COLORS.values()))
CARD = (
    "background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; "
    "box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);"
)
DETECTORS = {
    "statistical": ("Statistical deviation", "#6366f1"),
    "rule": ("Safety rule layer", "#0f172a"),
    "lstm_fault": ("LSTM P(fault)", "#d97706"),
    "lstm_attack": ("LSTM P(attack)", "#dc2626"),
}

TALKING_POINTS = {
    "full_pass": "Switch to a single situation to slow down on one incident. Here, compare how differently the "
                 "detectors react: spoofing moves everything, replay moves almost nothing except the replay rule.",
    "drift": "Watch **Ramp across window** and **R²** climb as the window slides into the ramp. Drift is declared "
             "once both clear their thresholds. When the sensor snaps back, the window holds half ramp and half "
             "baseline, R² collapses and the verdict briefly misses. The statistical score lags behind it.",
    "stuck_at": "The level stays normal, so the statistical score and the rule layer barely move. Only "
                "**Identical consecutive samples** gives it away, and it needs ≥ 80% of the window frozen. "
                "That is why detection starts several windows after the freeze.",
    "dropout": "In the zoomed window the missing samples appear as red ticks. **Missing / zeroed samples** crosses "
               "20% almost immediately. Note the pipeline interpolates the gap, so the models see a smooth line, "
               "but the raw-stream check still catches it.",
    "noise_spike": "**High-frequency energy** jumps far above 0.35σ, while **Power in a single tone** stays low: "
                   "the energy is spread across all frequencies, which is random degradation, not a crafted "
                   "signal. Compare with the injection scenario, where the same energy sits in one tone.",
    "spoofing": "**Median level** leaps past the 4σ physical envelope and the range rule (> 5σ) fires. Jitter "
                "drops far below natural sensor noise because the fake value is too steady. Every detector agrees.",
    "injection": "**High-frequency energy** rises like in a noise burst, but **Power in a single tone** is high, "
                 "so it is one structured tone, i.e. a deliberate signal. The fusion model alone is unsure here, "
                 "which is why the explicit behaviour check exists.",
    "replay": "The replayed signal looks perfectly healthy: no level, noise or tone changes. In the zoomed view "
              "the dashed line is the window received earlier, and it lies exactly on top of the current one. "
              "The **distance to the closest earlier window** drops to ~0, far below what sensor noise allows.",
}


@st.cache_data(show_spinner="Running the detector across the scenario...")
def load_scenario(_pipeline: Pipeline, key: str):
    stream, truth, incidents = tl.build_scenario(_pipeline, key)
    frames = tl.run_timelapse(_pipeline, stream, truth, context=tl.scenario_context(_pipeline))
    return stream, tl.normalized_stream(_pipeline, stream), frames, incidents


# --------------------------------------------------------------------------
# Playback state
# --------------------------------------------------------------------------
def _reset() -> None:
    st.session_state.tl_playing = False
    st.session_state.tl_pos = 1


def _start(n: int) -> None:
    if st.session_state.tl_pos >= n:
        st.session_state.tl_pos = 1
    st.session_state.tl_playing = True
    st.session_state.tl_hold = True


def _pause() -> None:
    st.session_state.tl_playing = False


def _step(delta: int, n: int) -> None:
    st.session_state.tl_playing = False
    st.session_state.tl_pos = int(np.clip(st.session_state.tl_pos + delta, 1, n))


# --------------------------------------------------------------------------
# Frame pieces
# --------------------------------------------------------------------------
def _focus(pipeline: Pipeline, row: pd.Series, incidents: pd.DataFrame) -> tuple:
    """(behaviour, channel index, is_incident) to explain for this frame."""
    behaviour, chans = tl.focus_for_frame(row, incidents, pipeline.channel_cols)
    feats = row["channels"]
    if behaviour and chans:
        best = max(chans, key=lambda c: tl.evidence_ratio(behaviour, feats[c]))
        return behaviour, best, True
    behaviour, best = max(
        ((b, c) for b in tl.CONDITIONS for c in range(len(feats))),
        key=lambda bc: tl.evidence_ratio(bc[0], feats[bc[1]]),
    )
    return behaviour, best, False


def _tile(label: str, value: str, rule, met, kind: str, context=None) -> str:
    if met is True:
        color, badge = LABEL_COLORS[kind], "● condition met"
    elif met is False:
        color, badge = "#94a3b8", "○ not met"
    else:
        color, badge = "#94a3b8", "for context"
    sub = rule or context or ""
    return (
        f'<div style="{CARD} border-top: 4px solid {color}; padding: 0.55rem 0.75rem;">'
        f'<div style="font-size: 0.75rem; color: #64748b; font-weight: 600;">{label}</div>'
        f'<div style="font-size: 1.3rem; font-weight: 700; color: #0f172a; white-space: nowrap;">{value}</div>'
        f'<div style="font-size: 0.75rem; color: #64748b;">{sub}</div>'
        f'<div style="font-size: 0.75rem; font-weight: 700; color: {color};">{badge}</div></div>'
    )


def _tile_grid(tiles: list) -> None:
    st.markdown(
        '<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.6rem; '
        f'margin-bottom: 0.6rem;">{"".join(tiles)}</div>',
        unsafe_allow_html=True,
    )


def _verdict_card(row: pd.Series, i: int, n: int, status: str) -> None:
    color = LABEL_COLORS[row["verdict"]]
    correct = "✅ matches" if row["verdict"] == row["true_label"] else "❌ differs from"
    rules = [k for k, on in (("range", row["range_rule"]), ("jump", row["jump_rule"]), ("replay", row["replay_rule"])) if on]
    st.markdown(
        f'<div style="{CARD} border-left: 6px solid {color}; padding: 0.8rem 1rem; margin-bottom: 0.6rem;">'
        f'<div style="font-size: 0.8rem; color: #64748b; font-weight: 600;">{status} · window {i + 1}/{n} · '
        f'steps {row["t_start"]}–{row["t_end"]} · {correct} ground truth ({row["true_label"].upper()})</div>'
        f'<div style="font-size: 1.3rem; font-weight: 700; color: {color};">{row["headline"]} · {row["confidence"]:.0%}</div>'
        f'<div style="font-size: 0.85rem; color: #334155;">{row["summary"]}</div>'
        f'<div style="font-size: 0.8rem; color: #64748b; margin-top: 0.3rem;">Evidence: {row["source"]} · fusion model '
        f'said {row["model_label"].upper()} · rules fired: {", ".join(rules) or "none"}</div></div>',
        unsafe_allow_html=True,
    )


def _measurement_tiles(pipeline: Pipeline, row: pd.Series, behaviour: str, ch: int, is_incident: bool) -> None:
    name = pipeline.channel_cols[ch]
    kind = tl.BEHAVIOUR_KIND[behaviour]
    if is_incident:
        st.markdown(f"**What the {tl.BEHAVIOUR_NAMES[behaviour].lower()} check measures on `{name}` right now**")
    else:
        st.markdown(
            f"**No incident in this window.** Closest any channel comes to a condition: "
            f"{tl.BEHAVIOUR_NAMES[behaviour].lower()} on `{name}`"
        )
    tiles = [
        _tile(c["label"], c["value"], c["rule"], c["met"], kind, c["context"])
        for c in tl.condition_rows(behaviour, row["channels"][ch])
    ]
    tiles += [_tile(r["label"], r["value"], r["rule"], r["met"], r.get("kind", "attack")) for r in tl.rule_rows(row)]
    _tile_grid(tiles)


def _incident_layers(incidents: pd.DataFrame, x_scale, with_labels: bool, n_channels: int):
    if incidents.empty:
        return []
    inc = incidents.drop(columns=["channel_ids"]).assign(
        label=lambda d: d["name"] + " (" + np.where(d["channels"].str.count(",") >= n_channels - 1, "all", d["channels"]) + ")"
    )
    layers = [alt.Chart(inc).mark_rect(opacity=0.12).encode(
        x=alt.X("start:Q", scale=x_scale), x2="end:Q",
        color=alt.Color("kind:N", scale=COLOR_SCALE, legend=None),
    )]
    if with_labels:
        layers.append(alt.Chart(inc).mark_text(fontSize=11, fontWeight="bold", baseline="top").encode(
            x=alt.X("mid:Q", scale=x_scale), y=alt.value(4), text="label:N",
            color=alt.Color("kind:N", scale=COLOR_SCALE, legend=None),
        ).transform_calculate(mid="(datum.start + datum.end) / 2"))
    return layers


def _stream_chart(pipeline: Pipeline, z: np.ndarray, row: pd.Series, incidents: pd.DataFrame, x_scale, focus_ch: int):
    t_end = int(row["t_end"])
    offsets = tl.channel_offsets(pipeline)
    sig = pd.DataFrame(tl.stacked_stream(pipeline, z)[:t_end], columns=pipeline.channel_cols)
    sig["t"] = np.arange(t_end)
    sig = sig.melt("t", var_name="channel", value_name="z")
    focus_name = pipeline.channel_cols[focus_ch]
    lines = alt.Chart(sig).mark_line(strokeWidth=1, invalid="break-paths-show-domains").encode(
        x=alt.X("t:Q", scale=x_scale, title="time step"),
        y=alt.Y("z:Q", scale=alt.Scale(domain=[offsets[-1] - 3.5, 5.5]), axis=None),
        color=alt.Color("channel:N", legend=alt.Legend(orient="left", title=None)),
        opacity=alt.condition(alt.datum.channel == focus_name, alt.value(1.0), alt.value(0.45)),
    )
    window = alt.Chart(pd.DataFrame([row[["t_start", "t_end"]]])).mark_rect(
        opacity=0.15, color="#0284c7", stroke="#0284c7", strokeWidth=1.5,
    ).encode(x=alt.X("t_start:Q", scale=x_scale), x2="t_end:Q")
    layers = _incident_layers(incidents, x_scale, True, pipeline.n_channels)
    return alt.layer(*layers, window, lines).resolve_scale(color="independent").properties(
        height=320, title=alt.Title(
            "Whole stream · blue box = window being analysed · bold line = channel explained below",
            subtitle="Each channel scaled to its own sensor noise (true σ values in the zoomed chart)",
        ),
    )


def _window_chart(pipeline: Pipeline, z: np.ndarray, frames: pd.DataFrame, row: pd.Series, behaviour: str, ch: int):
    t0, t1 = int(row["t_start"]), int(row["t_end"])
    t = np.arange(t0, t1)
    y = z[t0:t1, ch]
    name = pipeline.channel_cols[ch]
    x_scale = alt.Scale(domain=[t0, t1 - 1], nice=False)
    df = pd.DataFrame({"t": t, "z": y, "series": f"{name} (this window)"})
    layers = []

    if behaviour == "replay" and row["channels"][ch]["replay_lag"]:
        src0 = t0 - int(row["channels"][ch]["replay_lag"])
        if src0 >= 0:
            earlier = pd.DataFrame({"t": t, "z": z[src0:src0 + len(t), ch], "series": f"window received at step {src0}"})
            df = pd.concat([df, earlier])
    if behaviour == "drift":
        finite = np.isfinite(y)
        if finite.sum() > 2:
            slope, icpt = np.polyfit(t[finite], y[finite], 1)
            df = pd.concat([df, pd.DataFrame({"t": t, "z": slope * t + icpt, "series": "straight-line fit"})])

    vals = df["z"].dropna()
    lo = min(-2.5, float(vals.min()) - 0.8) if len(vals) else -2.5
    hi = max(2.5, float(vals.max()) + 0.8) if len(vals) else 2.5
    y_scale = alt.Scale(domain=[lo, hi], nice=False)

    thresholds = [(RANGE_THRESHOLD, "range rule ±5σ", "#dc2626", [2, 2])]
    if behaviour == "spoofing":
        lvl = float(row["channels"][ch]["thresholds"]["spoof_level"])
        thresholds.append((lvl, f"physical envelope ±{lvl:.1f}σ", "#d97706", [6, 3]))
    for v, lbl, c, d in thresholds:
        lines_at = pd.DataFrame([{"y": s * v} for s in (1, -1) if lo <= s * v <= hi])
        if lines_at.empty:
            continue
        layers.append(alt.Chart(lines_at).mark_rule(color=c, strokeDash=d, strokeWidth=1.2).encode(y=alt.Y("y:Q", scale=y_scale)))
        layers.append(alt.Chart(lines_at.head(1).assign(label=lbl)).mark_text(
            align="left", dx=4, dy=-6, fontSize=10, color=c,
        ).encode(x=alt.value(0), y=alt.Y("y:Q", scale=y_scale), text="label:N"))

    series = list(dict.fromkeys(df["series"]))
    palette = {"straight-line fit": "#d97706"}
    colors = [palette.get(s, "#0f172a" if s.startswith("window received") else "#0284c7") for s in series]
    layers.append(alt.Chart(df).mark_line(strokeWidth=2, invalid="break-paths-show-domains").encode(
        x=alt.X("t:Q", scale=x_scale, title="time step"),
        y=alt.Y("z:Q", scale=y_scale, title="z-score (σ)"),
        color=alt.Color("series:N", scale=alt.Scale(domain=series, range=colors), legend=alt.Legend(orient="bottom", title=None)),
        strokeDash=alt.condition(alt.datum.series == f"{name} (this window)", alt.value([1, 0]), alt.value([5, 3])),
    ))

    if behaviour == "dropout":
        missing = pd.DataFrame({"t": t[~np.isfinite(y)]})
        if not missing.empty:
            layers.append(alt.Chart(missing.assign(z=lo + 0.3)).mark_tick(color="#dc2626", thickness=2, size=14).encode(
                x=alt.X("t:Q", scale=x_scale), y=alt.Y("z:Q", scale=y_scale)))
    if behaviour == "stuck_at":
        rep = np.r_[False, np.abs(np.diff(y)) < 1e-9]
        frozen = pd.DataFrame({"t": t[rep], "z": y[rep]})
        if not frozen.empty:
            layers.append(alt.Chart(frozen).mark_circle(color="#d97706", size=22).encode(
                x=alt.X("t:Q", scale=x_scale), y=alt.Y("z:Q", scale=y_scale)))

    extra = {"dropout": " · red ticks = missing samples", "stuck_at": " · dots = repeated value",
             "replay": " · dashed = earlier window it matches"}.get(behaviour, "")
    return alt.layer(*layers).properties(height=320, title=f"Inside the window: {name}, steps {t0}–{t1}{extra}")


def _evidence_chart(frames: pd.DataFrame, i: int, incidents: pd.DataFrame, x_scale, behaviour: str, n_channels: int):
    seen = frames.iloc[: i + 1]
    names = [tl.BEHAVIOUR_NAMES[b] for b in tl.CONDITIONS]
    ev = seen.melt("t_end", value_vars=[f"ev_{b}" for b in tl.CONDITIONS], var_name="b", value_name="ratio")
    ev["behaviour"] = ev["b"].str[3:].map(tl.BEHAVIOUR_NAMES)
    focus = tl.BEHAVIOUR_NAMES[behaviour]
    palette = ["#d97706", "#b45309", "#f59e0b", "#92400e", "#dc2626", "#7f1d1d", "#ef4444"]
    lines = alt.Chart(ev).mark_line(invalid="break-paths-show-domains").encode(
        x=alt.X("t_end:Q", scale=x_scale, title="time step (window end)"),
        y=alt.Y("ratio:Q", scale=alt.Scale(domain=[0, 3]), title="evidence / threshold"),
        color=alt.Color("behaviour:N", scale=alt.Scale(domain=names, range=palette), legend=alt.Legend(orient="top", title=None, columns=4)),
        opacity=alt.condition(alt.datum.behaviour == focus, alt.value(1.0), alt.value(0.3)),
        strokeWidth=alt.condition(alt.datum.behaviour == focus, alt.value(3), alt.value(1.2)),
    )
    line_at_one = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(color="#0f172a", strokeDash=[4, 3]).encode(y="y:Q")
    label = alt.Chart(pd.DataFrame({"y": [1.0], "text": ["condition met ↑"]})).mark_text(
        align="left", dx=4, dy=-7, fontSize=10).encode(x=alt.value(0), y="y:Q", text="text:N")
    layers = _incident_layers(incidents, x_scale, False, n_channels)
    return alt.layer(*layers, line_at_one, label, lines).resolve_scale(color="independent").properties(
        height=230, title=f"Behaviour evidence over time (best channel; {focus} highlighted)",
    )


def _detector_chart(frames: pd.DataFrame, i: int, incidents: pd.DataFrame, x_scale, n_channels: int):
    seen = frames.iloc[: i + 1].rename(columns={k: v[0] for k, v in DETECTORS.items()})
    names = [v[0] for v in DETECTORS.values()]
    scores = seen.melt("t_end", value_vars=names, var_name="detector", value_name="score")
    lines = alt.Chart(scores).mark_line(strokeWidth=2).encode(
        x=alt.X("t_end:Q", scale=x_scale, title="time step (window end)"),
        y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]), title="score"),
        color=alt.Color("detector:N", scale=alt.Scale(domain=names, range=[v[1] for v in DETECTORS.values()]),
                        legend=alt.Legend(orient="top", title=None, columns=2)),
    )
    layers = _incident_layers(incidents, x_scale, False, n_channels)
    return alt.layer(*layers, lines).resolve_scale(color="independent").properties(height=230, title="Detector outputs")


def _ribbon_chart(frames: pd.DataFrame, i: int, x_scale, window_size: int):
    seen = frames.iloc[: i + 1]
    step = int(frames["t_start"].diff().iloc[1]) if len(frames) > 1 else window_size
    ribbon = pd.concat([
        seen[["t_end"]].assign(track="Truth", label=seen["true_label"]),
        seen[["t_end"]].assign(track="Verdict", label=seen["verdict"]),
    ])
    ribbon["x0"] = ribbon["t_end"] - step
    return alt.Chart(ribbon).mark_rect().encode(
        x=alt.X("x0:Q", scale=x_scale, title=None), x2="t_end:Q",
        y=alt.Y("track:N", title=None, sort=["Truth", "Verdict"]),
        color=alt.Color("label:N", scale=COLOR_SCALE, legend=alt.Legend(orient="right", title=None)),
    ).properties(height=70)


def _channel_table(pipeline: Pipeline, row: pd.Series, focus_ch: int) -> None:
    found = {f["channel"]: f for f in row["findings"]}
    recs = []
    hits = []
    for name, f in zip(pipeline.channel_cols, row["channels"]):
        t = f["thresholds"]
        hits.append({
            "Median |z|": f["median_abs_z"] >= t["spoof_level"],
            "Peak |z|": f["max_abs_z"] > RANGE_THRESHOLD,
            "Repeated": f["repeat_frac"] >= t["repeat_frac"],
            "Missing": f["missing_frac"] >= t["missing_frac"],
            "Ramp σ": abs(f["net_change"]) >= t["drift_net"],
            "Trend R²": f["trend_r2"] >= t["drift_r2"],
            "HF energy σ": f["hf_std"] >= t["hf_std"],
            "Single-tone share": f["hf_std"] >= t["hf_std"] and f["hf_concentration"] >= t["periodic_concentration"],
            "Copied": f["replay_frac"] > 0,
        })
        recs.append({
            "Channel": name,
            "Finding": tl.BEHAVIOUR_NAMES[found[name]["behaviour"]] if name in found else "—",
            "Median |z|": f["median_abs_z"],
            "Peak |z|": f["max_abs_z"],
            "Jitter σ": f["jitter"],
            "Repeated": f["repeat_frac"],
            "Missing": f["missing_frac"],
            "Ramp σ": f["net_change"],
            "Trend R²": f["trend_r2"],
            "HF energy σ": f["hf_std"],
            "Single-tone share": f["hf_concentration"],
            "Copied": f["replay_frac"],
        })
    df = pd.DataFrame(recs)
    hit_df = pd.DataFrame(hits)
    hit = "background-color: #fee2e2; color: #991b1b; font-weight: 700;"

    def highlight(d: pd.DataFrame) -> pd.DataFrame:
        css = pd.DataFrame("", index=d.index, columns=d.columns)
        for col in hit_df.columns:
            css.loc[hit_df[col].to_numpy(), col] = hit
        css.loc[d["Finding"] != "—", "Finding"] = hit
        css.loc[focus_ch, "Channel"] = "font-weight: 700; background-color: #e0f2fe;"
        return css

    styler = df.style.apply(highlight, axis=None).format({
        "Median |z|": "{:.2f}", "Peak |z|": "{:.2f}", "Jitter σ": "{:.3f}", "Repeated": "{:.0%}", "Missing": "{:.0%}",
        "Ramp σ": "{:+.2f}", "Trend R²": "{:.2f}", "HF energy σ": "{:.2f}", "Single-tone share": "{:.0%}",
        "Copied": "{:.0%}",
    })
    st.markdown("**Every behaviour measurement for this window** (red = crosses its threshold)")
    st.dataframe(styler, hide_index=True, width="stretch")
    st.caption(
        "Values are relative to the window's context baseline, in units where healthy sensor noise is ~0.07. "
        f"Thresholds are calibrated per channel (peak |z| > {RANGE_THRESHOLD:.0f} for the range rule); "
        "Copied = share of 8-sample chunks that exactly repeat earlier telemetry."
    )


def _render_frame(pipeline: Pipeline, z: np.ndarray, frames: pd.DataFrame, incidents: pd.DataFrame, i: int, status: str) -> None:
    row = frames.iloc[i]
    behaviour, ch, is_incident = _focus(pipeline, row, incidents)
    x_scale = alt.Scale(domain=[0, len(z)], nice=False)

    _verdict_card(row, i, len(frames), status)
    _measurement_tiles(pipeline, row, behaviour, ch, is_incident)

    left, right = st.columns([3, 2])
    left.altair_chart(_stream_chart(pipeline, z, row, incidents, x_scale, ch), width="stretch")
    right.altair_chart(_window_chart(pipeline, z, frames, row, behaviour, ch), width="stretch")

    left, right = st.columns(2)
    left.altair_chart(_evidence_chart(frames, i, incidents, x_scale, behaviour, pipeline.n_channels), width="stretch")
    right.altair_chart(_detector_chart(frames, i, incidents, x_scale, pipeline.n_channels), width="stretch")
    st.altair_chart(_ribbon_chart(frames, i, x_scale, pipeline.window_size), width="stretch")

    _channel_table(pipeline, row, ch)


# --------------------------------------------------------------------------
# Tab entry point
# --------------------------------------------------------------------------
def render(pipeline: Pipeline) -> None:
    st.markdown("### ⏱️ Time-lapse: watch the data that drives each verdict")
    st.caption(
        "Pick a situation, press Start, and the detector slides across the stream one window at a time. "
        "The tiles show the exact measurements each check computes and the threshold they must cross; the "
        "zoomed chart shows the samples inside the window that produce those numbers."
    )
    for k, v in {"tl_playing": False, "tl_pos": 1, "tl_hold": False}.items():
        st.session_state.setdefault(k, v)

    key = st.segmented_control(
        "Situation", list(tl.SCENARIOS), format_func=lambda k: tl.SCENARIOS[k]["title"],
        default="drift", required=True, key="tl_scenario", on_change=_reset,
    )
    st.info(f"**What is injected:** {tl.SCENARIOS[key]['story']}", icon=":material/science:")

    stream, z, frames, incidents = load_scenario(pipeline, key)
    n = len(frames)
    st.session_state.tl_pos = int(np.clip(st.session_state.tl_pos, 1, n))

    c = st.columns([1, 1, 1, 1, 1, 2])
    c[0].button("▶️ Start", on_click=_start, args=(n,), type="primary", width="stretch")
    c[1].button("⏸️ Pause", on_click=_pause, width="stretch")
    c[2].button("⏹️ Stop", on_click=_reset, width="stretch")
    c[3].button("⏮️ Step back", on_click=_step, args=(-1, n), width="stretch")
    c[4].button("⏭️ Step", on_click=_step, args=(1, n), width="stretch")
    fps = c[5].slider("Speed (windows/sec)", 1, 8, 2, key="tl_fps")

    @st.fragment(run_every=1.0 / fps if st.session_state.tl_playing else None)
    def player() -> None:
        if st.session_state.tl_playing:
            if st.session_state.tl_hold:
                st.session_state.tl_hold = False
            elif st.session_state.tl_pos < n:
                st.session_state.tl_pos += 1
            else:
                st.session_state.tl_playing = False
                st.rerun()
        st.slider("Scrub to window", 1, n, key="tl_pos")
        status = "▶️ Playing" if st.session_state.tl_playing else "⏸️ Paused"
        _render_frame(pipeline, z, frames, incidents, st.session_state.tl_pos - 1, status)

    player()

    with st.expander("What to point out in this situation", expanded=True):
        st.markdown(TALKING_POINTS[key])
