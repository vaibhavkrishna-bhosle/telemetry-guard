"""Interactive Streamlit dashboard for telemetry-guard.

Hybrid fault & cyber-attack detection over simulated satellite telemetry.
The request console sends telemetry windows to the detection service (the
FastAPI ``POST /diagnose`` endpoint, or the in-process pipeline when the API
is not running) at the click of a button, then shows the verdict and the
behaviour evidence that justifies it. Also provides live streaming,
parameter tuning, and an architecture guide.

Run with: streamlit run dashboard/app.py
Optional API: uvicorn src.serve:app --reload
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import httpx
import numpy as np
import pandas as pd
import streamlit as st

# Allow `streamlit run dashboard/app.py` to find the `src` package when run
# from the project root without it being installed as a package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard import timelapse_tab, xai_panel  # noqa: E402
from src import preprocess, simulate  # noqa: E402
from src.serve import ArtifactLoadError, Pipeline, diagnosis_to_json  # noqa: E402

st.set_page_config(
    page_title="telemetry-guard | Satellite Telemetry Anomaly & Cyber Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

LABEL_COLORS = {
    "normal": "#16a34a",  # green
    "fault": "#d97706",   # amber
    "attack": "#dc2626",  # red
}

CARD_STYLE = (
    "background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; "
    "box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);"
)

LABEL_BADGES = {
    "normal": "🟢 NORMAL TELEMETRY",
    "fault": "🟡 EQUIPMENT / SENSOR FAULT",
    "attack": "🔴 MALICIOUS CYBER ATTACK",
}

# key -> (anomaly_type, pattern, button label, icon)
REQUEST_TYPES = {
    "drift": ("fault", "drift", "Sensor drift", ":material/trending_up:"),
    "stuck_at": ("fault", "stuck_at", "Stuck-at", ":material/ac_unit:"),
    "dropout": ("fault", "dropout", "Dropout", ":material/signal_disconnected:"),
    "noise_spike": ("fault", "noise_spike", "Noise burst", ":material/graphic_eq:"),
    "spoofing": ("attack", "spoofing", "Spoofing", ":material/gpp_bad:"),
    "replay": ("attack", "replay", "Replay", ":material/replay:"),
    "injection": ("attack", "injection", "Injection", ":material/electric_bolt:"),
    "normal": ("normal", None, "Normal telemetry", ":material/check_circle:"),
}

API_DEFAULT_URL = "http://127.0.0.1:8000"
MAX_SENT_WINDOWS = 20


def metric_grid(items: List[tuple]) -> None:
    """Render (label, value) tiles in a grid that wraps instead of truncating on narrow screens."""
    tiles = "".join(
        f'<div style="{CARD_STYLE} padding: 0.7rem 0.9rem;">'
        f'<div style="font-size: 0.78rem; color: #64748b; font-weight: 600;">{label}</div>'
        f'<div style="font-size: 1.45rem; font-weight: 700; color: #0f172a; white-space: nowrap;">{value}</div>'
        "</div>"
        for label, value in items
    )
    st.markdown(
        '<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 0.75rem; margin-bottom: 1rem;">'
        f"{tiles}</div>",
        unsafe_allow_html=True,
    )


def stage_card(color: str, title: str, subtitle: str, headline: str, body: str) -> str:
    return (
        f'<div style="{CARD_STYLE} border-top: 4px solid {color}; padding: 1rem 1.1rem; color: #334155; display: flex; flex-direction: column;">'
        f'<h4 style="color: #0f172a; font-size: 1.05rem; margin: 0 0 0.35rem 0; padding: 0;">{title}</h4>'
        f'<p style="color: #64748b; font-size: 0.82rem; line-height: 1.45; margin: 0;">{subtitle}</p>'
        '<hr style="border: none; border-top: 1px solid #e2e8f0; margin: 0.75rem 0;">'
        f'<div style="font-size: 1.2rem; font-weight: 700; color: {color}; margin-bottom: 0.6rem; white-space: nowrap;">{headline}</div>'
        f'<div style="font-size: 0.85rem; line-height: 1.6;">{body}</div>'
        "</div>"
    )


def stat_row(label: str, value: str) -> str:
    return (
        '<div style="display: flex; justify-content: space-between; gap: 0.5rem; border-bottom: 1px dashed #e2e8f0; padding: 2px 0;">'
        f'<span style="color: #475569;">{label}</span><strong style="color: #0f172a; white-space: nowrap;">{value}</strong></div>'
    )


def score_headline(score: float) -> str:
    return f'{score:.3f} <span style="font-size: 0.8rem; color: #94a3b8; font-weight: 600;">/ 1.000</span>'


@st.cache_resource(show_spinner="Loading trained artifacts...")
def load_pipeline() -> Pipeline:
    return Pipeline()


@st.cache_data(show_spinner="Simulating telemetry pass...")
def build_dataset(
    n_steps: int,
    n_channels: int,
    fault_ratio: float,
    attack_ratio: float,
    seed: int,
    window_size: int,
    stride: int,
):
    df = simulate.generate_telemetry(
        n_steps=n_steps,
        n_channels=n_channels,
        fault_ratio=fault_ratio,
        attack_ratio=attack_ratio,
        seed=seed,
    )
    channel_cols = [c for c in df.columns if c.startswith("ch_")]
    # Raw windows (NaNs kept): the pipeline normalizes them with the training
    # scaler and its own stream history, exactly like the API does.
    X, y, t_index = preprocess.make_windows(df, channel_cols, window_size=window_size, stride=stride)
    return df, X, y, t_index


@st.cache_data(ttl=5, show_spinner=False)
def api_status(api_url: str) -> Optional[dict]:
    """/meta from the API if it is reachable and has its models loaded, else None."""
    try:
        health = httpx.get(f"{api_url}/health", timeout=1.5).json()
        if not health.get("model_loaded"):
            return None
        return httpx.get(f"{api_url}/meta", params={"session_id": CONSOLE_SESSION}, timeout=1.5).json()
    except (httpx.HTTPError, ValueError):
        return None


def window_payload(window: np.ndarray) -> List[List[Optional[float]]]:
    """JSON body rows for a window, with NaN (missing samples) sent as null."""
    return [[float(v) if np.isfinite(v) else None for v in row] for row in np.asarray(window, dtype=float)]


CONSOLE_SESSION = "dashboard-console"
STREAM_SESSION = "dashboard-stream"


def send_request(window: np.ndarray, via: str, api_url: str, context: Optional[np.ndarray] = None) -> tuple:
    """Send one window for diagnosis. Returns (diagnosis_json, transport_meta)."""
    payload = {"window": window_payload(window), "use_history": True, "session_id": CONSOLE_SESSION}
    if context is not None:
        payload["context"] = window_payload(context)
    t0 = time.perf_counter()
    if via == "api":
        endpoint = f"{api_url}/diagnose"
        try:
            resp = httpx.post(endpoint, json=payload, timeout=15)
            resp.raise_for_status()
            return resp.json(), {
                "transport": "api",
                "endpoint": f"POST {endpoint}",
                "status": resp.status_code,
                "latency_ms": (time.perf_counter() - t0) * 1000,
                "note": None,
            }
        except httpx.HTTPError as exc:
            note = f"API request failed ({exc.__class__.__name__}); ran in-process instead."
            t0 = time.perf_counter()
    else:
        note = None
    diag = diagnosis_to_json(
        pipeline.diagnose_window(window, use_history=True, session_id=CONSOLE_SESSION, context=context)
    )
    return diag, {
        "transport": "in-process",
        "endpoint": "Pipeline.diagnose_window()",
        "status": 200,
        "latency_ms": (time.perf_counter() - t0) * 1000,
        "note": note,
    }


def new_seed() -> int:
    return int(time.time_ns() % 2_147_483_647)


def make_window(anomaly_type: str, pattern: Optional[str], affected: Optional[List[int]], history_raw=None):
    """(base, window, true_label, context): a window plus the healthy samples
    that precede it, which the receiver uses as the window's baseline."""
    return simulate.generate_single_window(
        window_size=pipeline.window_size,
        n_channels=pipeline.n_channels,
        anomaly_type=anomaly_type,
        pattern=pattern,
        affected_channels=affected,
        history_channels=history_raw,
        seed=new_seed(),
        profile_seed=int(pipeline.meta.get("seed", 42)),
        context_steps=int(pipeline.meta.get("n_steps", 20000)),
        context_len=256,
    )


def run_request(choice: str, channel_choice: str, via: str, api_url: str) -> None:
    """Build the telemetry window for a button press, send it, and record the result."""
    hidden = choice == "mystery"
    if hidden:
        choice = str(np.random.default_rng().choice(list(REQUEST_TYPES)))
    anomaly_type, pattern, title, _ = REQUEST_TYPES[choice]

    affected: Optional[List[int]] = None
    if channel_choice == "all":
        affected = list(range(pipeline.n_channels))
    elif channel_choice.startswith("ch_"):
        affected = [int(channel_choice.split("_")[1])]

    notes = []
    history_raw = None
    if pattern == "replay":
        # An attacker replays recorded healthy telemetry to mask what is really happening.
        transport = "api" if via == "api" else "in-process"
        prior = [
            w for w in st.session_state.sent_windows
            if w["transport"] == transport and w["label"] == "normal"
        ]
        if prior:
            history_raw = prior[-1]["window"]
            notes.append("Replayed the most recent normal window you sent, as an attacker masking a problem would.")
        else:
            _, warmup, _, warm_ctx = make_window("normal", None, None)
            _, warm_meta = send_request(warmup, via, api_url, warm_ctx)
            st.session_state.sent_windows.append({"transport": warm_meta["transport"], "window": warmup, "label": "normal"})
            history_raw = warmup
            notes.append("Sent one normal warm-up request first, so there was recorded healthy telemetry to replay.")

    _, window, true_label, context = make_window(anomaly_type, pattern, affected, history_raw)
    diag, meta = send_request(window, via, api_url, context)
    if meta["note"]:
        notes.append(meta["note"])

    st.session_state.sent_windows.append({"transport": meta["transport"], "window": window, "label": true_label})
    del st.session_state.sent_windows[:-MAX_SENT_WINDOWS]
    st.session_state.request_count += 1

    st.session_state.last_request = {
        "n": st.session_state.request_count,
        "choice": choice,
        "title": title,
        "true_label": true_label,
        "hidden": hidden,
        "affected": affected,
        "window": window,
        "diag": diag,
        "meta": meta,
        "notes": notes,
    }
    st.session_state.request_log.append({
        "#": st.session_state.request_count,
        "Time": datetime.now().strftime("%H:%M:%S"),
        "Sent": "🎲 Mystery" if hidden else title,
        "Actual": f"{true_label} ({pattern or 'baseline'})",
        "Verdict": diag["label"],
        "Confidence": diag["confidence"],
        "Evidence": diag["verdict"]["source"],
        "Rules alone said": diag["verdict"].get("behaviour_label", diag["behaviour"]["label"]),
        "Correct": "✅" if diag["label"] == true_label else "❌",
        "Via": meta["transport"],
        "Latency (ms)": round(meta["latency_ms"], 1),
    })


def clear_history(via: str, api_url: str) -> None:
    pipeline.reset_history(CONSOLE_SESSION)
    if via == "api":
        try:
            httpx.post(f"{api_url}/sessions/{CONSOLE_SESSION}/reset", timeout=3)
        except httpx.HTTPError:
            pass
    st.session_state.sent_windows = []


# -----------------------------------------------------------------------------
# Main Application Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div style="background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); padding: 1.5rem 2rem; border-radius: 12px; margin-bottom: 1.5rem; border-left: 6px solid #38bdf8;">
        <h1 style="color: #f8fafc; margin: 0; font-size: 2.2rem; font-weight: 700;">
            🛡️ telemetry-guard
        </h1>
        <p style="color: #94a3b8; margin: 0.5rem 0 0 0; font-size: 1.05rem;">
            Interactive Satellite Telemetry Anomaly & Cyber-Attack Defense System
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    pipeline = load_pipeline()
except ArtifactLoadError as exc:
    st.error(
        f"Could not load model artifacts. Run `python src/train.py` first to produce them.\n\nDetail: {exc}"
    )
    st.stop()

for _key, _default in {
    "request_log": [],
    "sent_windows": [],
    "request_count": 0,
    "last_request": None,
    "stream_playing": False,
    "stream_pos": 0,
    "stream_rows": [],
    "stream_correct": 0,
    "stream_inject": None,
    "stream_inject_left": 0,
    "stream_inject_notice": None,
    "stream_reset_history": False,
    "stream_config": None,
}.items():
    st.session_state.setdefault(_key, _default)

# -----------------------------------------------------------------------------
# Sidebar: request transport, replay buffer, model metadata
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("📨 Request target")
    target = st.segmented_control(
        "Send requests to",
        ["API server", "In-process"],
        default="API server",
        required=True,
        key="request_target",
    )
    via = "api" if target == "API server" else "local"
    api_url = st.text_input("API URL", value=API_DEFAULT_URL, disabled=via != "api").rstrip("/")

    api_meta = api_status(api_url) if via == "api" else None
    if via == "api":
        if api_meta:
            st.success(f"API online · `{api_meta.get('sequence_backend') or 'torch'}` backend", icon=":material/cloud_done:")
        else:
            st.warning(
                "API not reachable, so requests will run in-process. Start it with "
                "`uvicorn src.serve:app --reload`.",
                icon=":material/cloud_off:",
            )

    if via == "api" and api_meta:
        hist_size, hist_cap = api_meta.get("history_size", 0), api_meta.get("history_capacity", 20000)
    else:
        info = pipeline.history_info(CONSOLE_SESSION)
        hist_size, hist_cap = info["samples"], info["capacity"]
    st.caption(
        f"Stream history: **{hist_size:,} / {hist_cap:,}** samples remembered by the receiver "
        "(used for the context baseline and replay search)."
    )
    if st.button("Clear replay buffer", icon=":material/delete_sweep:", width="stretch"):
        clear_history(via, api_url)
        api_status.clear()
        st.rerun()

    st.divider()
    st.header("⚙️ Model architecture")
    st.markdown(
        f"""
        - **Window size:** `{pipeline.window_size}` time steps
        - **Stride:** `{pipeline.stride}` steps
        - **Channels:** `{pipeline.n_channels}` sensors (`{', '.join(pipeline.channel_cols)}`)
        - **Sequence backend:** `{pipeline.sequence_backend or 'torch (LSTM)'}`
        - **Fusion classifier:** `calibrated gradient boosting (3-class)`
        - **Model version:** `{pipeline.model_version or 'unknown'}`
        """
    )
    st.divider()
    st.markdown(
        """
        **💡 How detection works:**
        1. **Context baseline:** each window is compared with the samples received just before it, so slow orbital/thermal wander is not mistaken for an anomaly.
        2. **Statistical detector:** deviation, spikes and EWMA residuals relative to that baseline.
        3. **Safety rule layer:** out-of-range values (>5σ), step jumps (>6σ), and stream replay matches.
        4. **Sequence model (LSTM):** temporal patterns over values, differences and the missing-sample mask.
        5. **Behaviour analysis:** per-channel drift, freezes, dropouts, noise bursts, spoofed levels, replays and injected tones, with thresholds calibrated on each sensor's normal data.
        6. **Fusion classifier:** calibrated model over all of the above; its probability is the confidence shown.
        """
    )

# -----------------------------------------------------------------------------
# Navigation Tabs
# -----------------------------------------------------------------------------
tab_interactive, tab_timelapse, tab_stream, tab_playground, tab_architecture = st.tabs(
    [
        "📨 Request Console",
        "⏱️ Time-lapse",
        "🛰️ Continuous Stream & Live Injector",
        "🎛️ Live Parameter Playground",
        "📖 System Architecture & Guide",
    ]
)

# =============================================================================
# TAB 1: REQUEST CONSOLE -- SEND A WINDOW, GET A JUSTIFIED VERDICT
# =============================================================================
with tab_interactive:
    st.markdown("### 📨 Send telemetry requests and see why they are classified")
    st.caption(
        "Each button generates a 64-step telemetry window with that behaviour and sends it to the "
        "detector. The response says whether it is normal, an equipment fault, or a cyber attack, and "
        "justifies the verdict from the behaviour observed in each channel."
    )

    channel_choice = st.selectbox(
        "Target sensor channel(s)",
        options=["auto", *pipeline.channel_cols, "all"],
        format_func=lambda x: "Random subset (realistic)" if x == "auto" else ("All channels" if x == "all" else f"Channel {x}"),
        key="console_channels",
    )

    clicked: Optional[str] = None
    col_fault, col_attack, col_other = st.columns([4, 3, 2])
    with col_fault:
        with st.container(border=True):
            st.markdown("**⚡ Equipment faults**")
            fault_cols = st.columns(4)
            for col, key in zip(fault_cols, ["drift", "stuck_at", "dropout", "noise_spike"]):
                _, _, label, icon = REQUEST_TYPES[key]
                if col.button(label, icon=icon, width="stretch", key=f"send_{key}"):
                    clicked = key
    with col_attack:
        with st.container(border=True):
            st.markdown("**🛡️ Cyber attacks**")
            attack_cols = st.columns(3)
            for col, key in zip(attack_cols, ["spoofing", "replay", "injection"]):
                _, _, label, icon = REQUEST_TYPES[key]
                if col.button(label, icon=icon, width="stretch", key=f"send_{key}", type="primary"):
                    clicked = key
    with col_other:
        with st.container(border=True):
            st.markdown("**🧪 Other**")
            other_cols = st.columns(2)
            if other_cols[0].button("Normal", icon=":material/check_circle:", width="stretch", key="send_normal"):
                clicked = "normal"
            if other_cols[1].button("Mystery", icon=":material/casino:", width="stretch", key="send_mystery",
                                    help="Send a random behaviour without revealing it, then see if the detector works it out."):
                clicked = "mystery"

    if clicked is not None:
        with st.spinner("Sending request..."):
            run_request(clicked, channel_choice, via, api_url)
        api_status.clear()

    last = st.session_state.last_request
    if last is None:
        st.info("Press any button above to send your first telemetry request.", icon=":material/touch_app:")
    else:
        diag = last["diag"]
        meta = last["meta"]
        verdict = diag["verdict"]
        behaviour = diag["behaviour"]
        pred_label = diag["label"]
        confidence = diag["confidence"]
        stat_diag = diag["statistical_details"]
        rule_diag = diag["rule_details"]
        seq_diag = diag["sequence_details"]
        fusion_diag = diag["fusion_details"]
        is_correct = pred_label == last["true_label"]

        for note in last["notes"]:
            st.caption(f":material/info: {note}")

        st.divider()
        st.markdown(f"### 🔍 Response to request #{last['n']}")

        badge_color = LABEL_COLORS.get(pred_label, "#38bdf8")
        status_text = LABEL_BADGES.get(pred_label, pred_label.upper())
        if last["hidden"]:
            sent_text = "🎲 Mystery request (expand <em>Reveal what was sent</em> below)"
        else:
            match_badge = "✅ Correct" if is_correct else "⚠️ Mismatch"
            match_color = "#15803d" if is_correct else "#b45309"
            sent_text = (
                f'Sent: <strong style="color: #0f172a;">{last["title"]} ({last["true_label"]})</strong>'
                f' &nbsp;|&nbsp; <strong style="color: {match_color};">{match_badge}</strong>'
            )
        st.markdown(
            f"""
            <div style="{CARD_STYLE} border-left: 6px solid {badge_color}; padding: 1.2rem 1.8rem; margin-bottom: 1rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1rem;">
                    <div>
                        <span style="font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; color: #64748b; font-weight: 600;">Classification verdict</span>
                        <h2 style="color: {badge_color}; margin: 0.2rem 0; padding: 0; font-size: 1.8rem; font-weight: 800;">{status_text}</h2>
                        <p style="color: #475569; margin: 0; font-size: 0.95rem;">{sent_text}</p>
                        <p style="color: #64748b; margin: 0.3rem 0 0 0; font-size: 0.85rem;">
                            Decided by: <strong>{verdict['source']}</strong> &nbsp;|&nbsp; via {meta['endpoint']} ({meta['latency_ms']:.0f} ms)
                        </p>
                    </div>
                    <div style="text-align: right;">
                        <span style="font-size: 0.8rem; text-transform: uppercase; letter-spacing: 1px; color: #64748b; font-weight: 600;">Confidence</span>
                        <h2 style="color: #0f172a; margin: 0.2rem 0; padding: 0; font-size: 2.2rem; font-weight: 800;">{confidence * 100:.1f}%</h2>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if last["hidden"]:
            with st.expander("Reveal what was sent"):
                outcome = "✅ The detector got it right." if is_correct else "❌ The detector got it wrong."
                st.markdown(f"It was **{last['title']}** ({last['true_label']}). {outcome}")

        # ---------------- Justification ----------------
        col_why, col_why_not = st.columns([3, 2])
        with col_why:
            with st.container(border=True):
                st.markdown(f"#### 🧾 Why: {verdict['headline']}")
                st.markdown(verdict["summary"])
                if behaviour["findings"]:
                    st.markdown("**Behaviour evidence by channel:**")
                    for f in behaviour["findings"]:
                        color = "red" if f["category"] == "attack" else "orange"
                        st.markdown(f"- :{color}[**{f['title']}**] ({f['category']}): {f['evidence']}")
                st.markdown(f"**Model cross-check:** {verdict['model_note']}")
        with col_why_not:
            with st.container(border=True):
                st.markdown("#### 🚫 Why not the other classes")
                for other, reason in verdict["why_not"].items():
                    st.markdown(f"- **Not {other}:** {reason}")

        # ---------------- Explainable AI ----------------
        xai_panel.render_xai(diag)

        # ---------------- Waveform ----------------
        st.markdown("#### 📈 Telemetry that was sent")
        window = last["window"]
        affected = last["affected"]
        flagged = sorted({f["channel"] for f in behaviour["findings"]})
        wave_df = pd.DataFrame(window, columns=pipeline.channel_cols)
        wave_df["timestep"] = np.arange(len(window))
        col_chart, col_signal = st.columns([3, 1])
        with col_chart:
            st.line_chart(wave_df.set_index("timestep"), height=300)
        with col_signal:
            st.markdown(
                f"""
                **Signal metadata:**
                - **Timesteps:** `{len(window)}`
                - **Missing samples:** `{int(np.isnan(window).sum())}`
                - **Max abs dev:** `{rule_diag['max_abs_val']:.2f}σ`
                - **Channels flagged:** `{', '.join(flagged) if flagged else 'none'}`
                - **Channels tampered:** `{('hidden' if last['hidden'] else (', '.join(f'ch_{c}' for c in affected) if affected else 'random subset'))}`
                """
            )

        with st.expander("Per-channel behaviour measurements"):
            ch_df = pd.DataFrame(behaviour["channels"]).set_index("channel")
            ch_df = ch_df[[
                "median_abs_z", "max_abs_z", "jitter", "repeat_frac", "missing_frac",
                "net_change", "trend_r2", "hf_std", "hf_concentration", "hf_peak_cycles", "replay_frac",
            ]]
            st.dataframe(ch_df.style.format(precision=3, na_rep="—"), width="stretch")
            thr_df = pd.DataFrame([ch["thresholds"] for ch in behaviour["channels"]],
                                  index=[ch["channel"] for ch in behaviour["channels"]])
            st.markdown("**Thresholds applied** (calibrated per channel on normal training data):")
            st.dataframe(thr_df.style.format(precision=3), width="stretch")
            st.caption(
                "Values are relative to the window's context baseline. Spoofing: median level ≥ spoof_level (or ≥ "
                "spoof_smooth_level with jitter < natural_jitter) · stuck-at ≥ 80% repeated values · dropout ≥ 20% "
                "missing/zeroed · noise/injection: high-frequency std ≥ hf_std (injection when ≥ 55% of that power is "
                "in one peak) · drift: ramp ≥ drift_net with R² ≥ 0.8 · replay: share of 8-sample chunks that exactly "
                "copy earlier telemetry."
            )

        # ---------------- Detector breakdown ----------------
        st.markdown("#### ⚙️ What each detector reported")

        stat_color = LABEL_COLORS["attack"] if stat_diag["score"] > 0.4 else (LABEL_COLORS["fault"] if stat_diag["score"] > 0.15 else LABEL_COLORS["normal"])
        stat_card = stage_card(
            stat_color,
            "1. Statistical detector",
            "Deviation from the context baseline, in multiples of the normal spread seen in training.",
            score_headline(stat_diag["score"]),
            stat_row("Mean deviation", f"{stat_diag['mean_abs_z']:.2f}×")
            + stat_row("Peak deviation", f"{stat_diag['max_abs_z']:.2f}×")
            + stat_row("EWMA residual", f"{stat_diag['ewma_score']:.2f}×")
            + stat_row("Calibrated scale", f"{stat_diag['scale']:.2f}"),
        )

        rule_color = LABEL_COLORS["attack"] if rule_diag["score"] > 0.4 else (LABEL_COLORS["fault"] if rule_diag["score"] > 0.1 else LABEL_COLORS["normal"])

        def rule_status(fired: bool) -> str:
            return "🚨 FIRED" if fired else "✅ OK"

        if rule_diag["replay_triggered"]:
            replay_detail = f"{rule_diag['replay_score']:.0%} copied, lag {rule_diag.get('replay_lag')}"
        elif rule_diag.get("replay_mode") == "stream":
            replay_detail = "no copy found"
        else:
            replay_detail = "no history"
        rule_card = stage_card(
            rule_color,
            "2. Safety rule layer",
            "Physical range limits, step-jump thresholds, and stream replay search.",
            score_headline(rule_diag["score"]),
            stat_row("Out-of-range (&gt;5σ)", rule_status(rule_diag["range_triggered"]))
            + stat_row("&nbsp;&nbsp;Peak", f"{rule_diag['max_abs_val']:.1f}σ")
            + stat_row("Step jump (&gt;6σ)", rule_status(rule_diag["jump_triggered"]))
            + stat_row("&nbsp;&nbsp;Max Δ", f"{rule_diag['max_step_jump']:.1f}σ")
            + stat_row("Replay (exact copy)", rule_status(rule_diag["replay_triggered"]))
            + stat_row("&nbsp;&nbsp;Match", replay_detail),
        )

        seq_top = max(seq_diag["probs"], key=seq_diag["probs"].get)

        def prob_bar(label: str, key: str) -> str:
            p = seq_diag["probs"][key]
            return (
                '<div style="margin-bottom: 0.45rem;">'
                f'<div style="display: flex; justify-content: space-between;"><span style="color: #475569;">{label}</span>'
                f'<strong style="color: #0f172a;">{p:.1%}</strong></div>'
                f'<div style="background: #f1f5f9; border-radius: 4px; height: 6px; overflow: hidden;">'
                f'<div style="width: {p * 100:.1f}%; height: 100%; background: {LABEL_COLORS[key]};"></div></div></div>'
            )

        seq_card = stage_card(
            LABEL_COLORS[seq_top],
            "3. Sequence model (LSTM)",
            f"Learned temporal transitions across time steps ({seq_diag['backend'] or 'torch'}).",
            f"Top: {seq_top.upper()}",
            prob_bar("Normal", "normal") + prob_bar("Fault", "fault") + prob_bar("Attack", "attack"),
        )

        model_color = LABEL_COLORS[diag["model_label"]]
        fv = fusion_diag["feature_vector"]
        fprobs = fusion_diag.get("probabilities", {})
        fusion_card = stage_card(
            model_color,
            "4. Fusion classifier",
            "Calibrated boosting over detector scores + behaviour features. Its probability is the verdict.",
            f"{diag['model_label'].upper()} ({diag['model_confidence']:.0%})",
            stat_row("Statistical / rule score", f"{fv[0]:.3f} / {fv[4]:.3f}")
            + stat_row("LSTM P(n / f / a)", f"{fv[1]:.2f} / {fv[2]:.2f} / {fv[3]:.2f}")
            + stat_row("Fused P(n / f / a)", " / ".join(f"{fprobs.get(k, 0):.2f}" for k in ("normal", "fault", "attack")))
            + stat_row("Behaviour scan agrees", "✅ yes" if verdict.get("agrees_with_behaviour", True) else "⚠️ no"),
        )

        st.markdown(
            '<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 1rem; margin-bottom: 1rem;">'
            f"{stat_card}{rule_card}{seq_card}{fusion_card}</div>",
            unsafe_allow_html=True,
        )

        col_req, col_resp = st.columns(2)
        with col_req:
            with st.expander("Request sent"):
                rows = window_payload(window)
                st.code(f"{meta['endpoint']}\nContent-Type: application/json", language="http")
                st.json(
                    {"window": [*rows[:3], f"... {len(rows) - 3} more rows of {pipeline.n_channels} values"],
                     "context": "... 256 preceding samples ...", "session_id": CONSOLE_SESSION, "use_history": True},
                    expanded=True,
                )
        with col_resp:
            with st.expander("Raw response JSON"):
                st.json(
                    {k: v for k, v in diag.items() if k not in ("normalized_window",)},
                    expanded=1,
                )

    # ---------------- Request log ----------------
    if st.session_state.request_log:
        st.markdown("#### 🗂️ Request log")
        log_df = pd.DataFrame(st.session_state.request_log).iloc[::-1]
        n_total = len(log_df)
        n_correct = int((log_df["Correct"] == "✅").sum())
        metric_grid([
            ("Requests sent", n_total),
            ("Correct verdicts", f"{n_correct} / {n_total}"),
            ("Attacks flagged", int((log_df["Verdict"] == "attack").sum())),
            ("Faults flagged", int((log_df["Verdict"] == "fault").sum())),
        ])
        st.dataframe(
            log_df,
            hide_index=True,
            width="stretch",
            column_config={"Confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent")},
        )
        if st.button("Clear log", icon=":material/clear_all:"):
            st.session_state.request_log = []
            st.session_state.last_request = None
            st.rerun()


# =============================================================================
# TIME-LAPSE: WATCH EACH DETECTOR REACT TO A SCRIPTED SATELLITE PASS
# =============================================================================
with tab_timelapse:
    timelapse_tab.render(pipeline)


# =============================================================================
# TAB 2: CONTINUOUS STREAM SIMULATION WITH LIVE INJECTION
# =============================================================================
# How long a click keeps rewriting upcoming windows. The old buttons were
# read only inside a blocking loop, so a click during playback never landed.
STREAM_INJECT_SECONDS = 2.0


def _stream_burst_windows() -> int:
    speed = int(st.session_state.get("stream_speed", 8))
    return max(8, int(round(speed * STREAM_INJECT_SECONDS)))


def _arm_stream_injection(kind: str) -> None:
    st.session_state.stream_inject = kind
    st.session_state.stream_inject_left = _stream_burst_windows()
    st.session_state.stream_inject_notice = kind


def _start_stream(n_windows: int) -> None:
    if n_windows <= 0:
        return
    st.session_state.stream_playing = True
    st.session_state.stream_pos = 0
    st.session_state.stream_rows = []
    st.session_state.stream_correct = 0
    st.session_state.stream_reset_history = True


def _reset_stream() -> None:
    st.session_state.stream_playing = False
    st.session_state.stream_pos = 0
    st.session_state.stream_rows = []
    st.session_state.stream_correct = 0
    st.session_state.stream_inject = None
    st.session_state.stream_inject_left = 0
    st.session_state.stream_inject_notice = None
    st.session_state.stream_reset_history = True


def _step_stream(pipeline: Pipeline, stream_X, stream_y, stream_t_index) -> bool:
    """Score the next window, applying an armed fault or attack burst. Returns True when the stream ends."""
    i = int(st.session_state.stream_pos)
    if i >= len(stream_X):
        st.session_state.stream_playing = False
        return True

    window_data = stream_X[i].copy()
    true_label = preprocess.LABELS[int(stream_y[i])]
    injected = ""
    kind = st.session_state.stream_inject
    if st.session_state.stream_inject_left > 0 and kind in ("fault", "attack"):
        if kind == "fault":
            window_data = simulate.inject_fault(window_data, pattern="drift", magnitude=3.5)
            true_label = "fault"
        else:
            window_data = simulate.inject_attack(window_data, pattern="spoofing", spoof_val=10.0)
            true_label = "attack"
        injected = kind
        st.session_state.stream_inject_left -= 1
        if st.session_state.stream_inject_left <= 0:
            st.session_state.stream_inject = None

    res = pipeline.predict_window(
        window_data,
        t_start=int(stream_t_index[i]),
        use_history=True,
        session_id=STREAM_SESSION,
    )
    pred_l = res["label"]
    is_correct = pred_l == true_label
    st.session_state.stream_correct += int(is_correct)
    rows = list(st.session_state.stream_rows)
    rows.append(
        {
            "t_start": res["t_start"],
            "injected": injected,
            "true_label": true_label,
            "predicted_label": pred_l,
            "confidence": round(res["confidence"], 3),
            "stat_score": round(res["component_scores"]["statistical"], 3),
            "rule_score": round(res["component_scores"]["rule"], 3),
            "seq_normal": round(res["component_scores"]["sequence_probs"]["normal"], 3),
            "seq_fault": round(res["component_scores"]["sequence_probs"]["fault"], 3),
            "seq_attack": round(res["component_scores"]["sequence_probs"]["attack"], 3),
            "correct": is_correct,
        }
    )
    st.session_state.stream_rows = rows
    st.session_state.stream_pos = i + 1
    finished = st.session_state.stream_pos >= len(stream_X)
    if finished:
        st.session_state.stream_playing = False
    return finished


def _draw_stream(pipeline: Pipeline, n_windows: int) -> None:
    rows = st.session_state.stream_rows
    kind = st.session_state.stream_inject
    left = int(st.session_state.stream_inject_left)
    if st.session_state.stream_playing and left > 0 and kind in ("fault", "attack"):
        detail = "sensor drift" if kind == "fault" else "spoofing"
        st.warning(f"Injecting {kind} ({detail}) — {left} window(s) remaining in this burst.")

    if not rows:
        if n_windows == 0:
            st.warning("Telemetry is too short for a single window.")
        else:
            st.info(
                f"Ready: {n_windows} windows prepared. Click **▶️ Start Streaming** to start real-time inference. "
                "Inject Fault / Inject Attack apply to the next windows while the stream is running."
            )
        return

    shown = min(len(rows), n_windows) if n_windows else len(rows)
    st.progress(shown / n_windows if n_windows else 1.0, text=f"Streaming Window {shown}/{n_windows}")
    latest = rows[-1]
    metric_grid([
        ("Stream Accuracy", f"{st.session_state.stream_correct / len(rows):.1%}"),
        ("Latest Prediction", str(latest["predicted_label"]).upper()),
        ("Confidence", f"{latest['confidence']:.1%}"),
        ("Stream history (samples)", f"{pipeline.history_info(STREAM_SESSION)['samples']:,}"),
    ])

    hist_frame = pd.DataFrame(rows)
    code_map = {"normal": 0, "fault": 1, "attack": 2}
    chart_df = hist_frame[["t_start"]].copy()
    chart_df["Ground Truth"] = hist_frame["true_label"].map(code_map)
    chart_df["Predicted"] = hist_frame["predicted_label"].map(code_map)
    st.line_chart(chart_df.set_index("t_start"), height=220)
    st.dataframe(hist_frame.iloc[::-1].head(15), width="stretch", hide_index=True)


with tab_stream:
    st.markdown("### 🛰️ Live Telemetry Stream with Real-Time Anomaly Injection")
    st.caption(
        "Run a continuous simulated satellite telemetry stream. While it is playing, "
        "Inject Fault or Inject Attack rewrites the next couple of seconds of windows so you can watch the detector react."
    )

    stream_ctrl_1, stream_ctrl_2, stream_ctrl_3, stream_ctrl_4 = st.columns(4)
    sim_steps = stream_ctrl_1.slider("Stream Length (Steps)", 500, 10000, 2000, step=500)
    sim_fault_ratio = stream_ctrl_2.slider("Background Fault Ratio", 0.0, 0.3, 0.10, step=0.01)
    sim_attack_ratio = stream_ctrl_3.slider("Background Attack Ratio", 0.0, 0.3, 0.10, step=0.01)
    stream_speed = stream_ctrl_4.slider("Stream Speed (Windows/sec)", 1, 25, 8, key="stream_speed")

    stream_config = (int(sim_steps), float(sim_fault_ratio), float(sim_attack_ratio))
    if st.session_state.stream_config != stream_config:
        if st.session_state.stream_config is not None:
            _reset_stream()
        st.session_state.stream_config = stream_config

    _, stream_X, stream_y, stream_t_index = build_dataset(
        n_steps=sim_steps,
        n_channels=pipeline.n_channels,
        fault_ratio=sim_fault_ratio,
        attack_ratio=sim_attack_ratio,
        seed=42,
        window_size=pipeline.window_size,
        stride=pipeline.stride,
    )
    n_stream_windows = len(stream_X)

    if st.session_state.stream_reset_history:
        pipeline.reset_history(STREAM_SESSION)
        st.session_state.stream_reset_history = False

    st.markdown("##### 🕹️ Live In-Stream Injector Controls:")
    inj_col1, inj_col2, inj_col3, inj_col4 = st.columns(4)
    inj_col1.button(
        "💥 Inject Fault Now",
        width="stretch",
        key="stream_inject_fault",
        on_click=_arm_stream_injection,
        args=("fault",),
    )
    inj_col2.button(
        "🚨 Inject Attack Now",
        width="stretch",
        key="stream_inject_attack",
        on_click=_arm_stream_injection,
        args=("attack",),
    )
    inj_col3.button(
        "▶️ Start Streaming",
        type="primary",
        width="stretch",
        key="stream_start",
        on_click=_start_stream,
        args=(n_stream_windows,),
    )
    inj_col4.button(
        "⏹️ Reset Stream",
        width="stretch",
        key="stream_reset",
        on_click=_reset_stream,
    )

    notice = st.session_state.stream_inject_notice
    if notice in ("fault", "attack"):
        st.session_state.stream_inject_notice = None
        detail = "sensor drift" if notice == "fault" else "spoofing"
        left = int(st.session_state.stream_inject_left)
        if st.session_state.stream_playing:
            st.toast(f"{notice.title()} ({detail}) will hit the next {left} windows.")
        else:
            st.toast(f"{notice.title()} armed. Press Start Streaming — it will hit the first {left} windows.")

    armed = st.session_state.stream_inject
    armed_left = int(st.session_state.stream_inject_left)
    if not st.session_state.stream_playing and armed in ("fault", "attack") and armed_left > 0:
        detail = "sensor drift" if armed == "fault" else "spoofing"
        st.info(
            f"**{armed.title()} injection armed** ({detail}) for {armed_left} windows. "
            "Press **▶️ Start Streaming** to run it."
        )

    @st.fragment(run_every=(1.0 / float(stream_speed)) if st.session_state.stream_playing else None)
    def stream_player() -> None:
        finished = False
        if st.session_state.stream_playing and n_stream_windows > 0:
            finished = _step_stream(pipeline, stream_X, stream_y, stream_t_index)
        _draw_stream(pipeline, n_stream_windows)
        if finished:
            st.rerun(scope="app")

    stream_player()


# =============================================================================
# TAB 3: LIVE PARAMETER PLAYGROUND (REAL-TIME SLIDER TUNING)
# =============================================================================
with tab_playground:
    st.markdown("### 🎛️ Live Parameter Playground & Sensitivity Tuning")
    st.caption("Tweak anomaly parameters in real-time to observe the exact boundary where a normal signal turns into a fault, or where a fault turns into a cyber-attack.")

    play_col1, play_col2 = st.columns(2)
    profile_kwargs = {
        "profile_seed": int(pipeline.meta.get("seed", 42)),
        "context_steps": int(pipeline.meta.get("n_steps", 20000)),
        "context_len": 256,
    }

    with play_col1:
        st.subheader("1. Anomaly Synthesis Parameters")
        play_mode = st.segmented_control(
            "Anomaly Class",
            ["Fault: Drift", "Fault: Noise Spike", "Attack: Spoofing", "Attack: High-Frequency Injection"],
            default="Fault: Drift",
            required=True,
        )

        if play_mode == "Fault: Drift":
            drift_mag = st.slider("Drift Magnitude (Ramp height)", 0.0, 8.0, 3.5, step=0.2)
            base_w, mod_w, _, ctx_w = simulate.generate_single_window(
                window_size=pipeline.window_size,
                n_channels=pipeline.n_channels,
                anomaly_type="fault",
                pattern="drift",
                magnitude=drift_mag,
                seed=99,
                **profile_kwargs,
            )
        elif play_mode == "Fault: Noise Spike":
            noise_std = st.slider("Noise Spike Standard Deviation (σ)", 0.1, 10.0, 3.5, step=0.2)
            base_w, mod_w, _, ctx_w = simulate.generate_single_window(
                window_size=pipeline.window_size,
                n_channels=pipeline.n_channels,
                anomaly_type="fault",
                pattern="noise_spike",
                magnitude=noise_std,
                seed=99,
                **profile_kwargs,
            )
        elif play_mode == "Attack: Spoofing":
            spoof_mag = st.slider("Spoofing Override Magnitude (σ)", 1.0, 25.0, 10.0, step=0.5)
            base_w, mod_w, _, ctx_w = simulate.generate_single_window(
                window_size=pipeline.window_size,
                n_channels=pipeline.n_channels,
                anomaly_type="attack",
                pattern="spoofing",
                spoof_val=spoof_mag,
                seed=99,
                **profile_kwargs,
            )
        else:  # Attack: High-Frequency Injection
            inj_freq = st.slider("Injection Frequency", 1.0, 30.0, 15.0, step=1.0)
            inj_amp = st.slider("Injection Amplitude", 0.5, 6.0, 2.5, step=0.2)
            base_w, mod_w, _, ctx_w = simulate.generate_single_window(
                window_size=pipeline.window_size,
                n_channels=pipeline.n_channels,
                anomaly_type="attack",
                pattern="injection",
                inject_freq=inj_freq,
                inject_amp=inj_amp,
                seed=99,
                **profile_kwargs,
            )

    # Run live inference on tuned window
    play_diag = pipeline.diagnose_window(mod_w, already_normalized=False, use_history=False, context=ctx_w)

    with play_col2:
        st.subheader("2. Real-Time Detection Response")
        p_label = play_diag["label"]
        p_conf = play_diag["confidence"]
        p_color = LABEL_COLORS[p_label]

        st.markdown(
            f"""
            <div style="{CARD_STYLE} border-top: 4px solid {p_color}; padding: 1rem; text-align: center; margin-bottom: 1rem;">
                <span style="font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 1px; font-weight: 600;">Real-Time Verdict</span>
                <h3 style="color: {p_color}; margin: 0.2rem 0; padding: 0;">{p_label.upper()}</h3>
                <span style="font-size: 1.1rem; color: #0f172a; font-weight: 700;">Confidence: {p_conf * 100:.1f}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(play_diag["verdict"]["summary"])

        st.write(f"**Statistical Score:** `{play_diag['component_scores']['statistical']:.3f}`")
        st.progress(play_diag["component_scores"]["statistical"])

        st.write(f"**Safety Rule Score:** `{play_diag['component_scores']['rule']:.3f}`")
        st.progress(play_diag["component_scores"]["rule"])

        st.write(f"**Sequence Attack Prob:** `{play_diag['sequence_details']['probs']['attack']:.1%}`")
        st.progress(play_diag["sequence_details"]["probs"]["attack"])

    # Visual waveform comparison
    st.markdown("#### 📊 Real-Time Waveform Output")
    p_df = pd.DataFrame(mod_w, columns=[f"ch_{i}" for i in range(pipeline.n_channels)])
    p_df["t"] = np.arange(len(mod_w))
    st.line_chart(p_df.set_index("t"), height=250)


# =============================================================================
# TAB 4: SYSTEM ARCHITECTURE & EXPLANATION GUIDE
# =============================================================================
with tab_architecture:
    st.markdown("### 📖 System Architecture & Design Rationale")
    st.markdown(
        """
        `telemetry-guard` combines cheap, deterministic statistical/rule checks with a deep temporal sequence model
        to provide robust, explainable anomaly defense for spacecraft ground segments.
        """
    )

    col_arch1, col_arch2 = st.columns(2)

    with col_arch1:
        st.markdown(
            """
            #### 🏗️ The Hybrid Defense Pipeline
            1. **Preprocessing & Standardization:**
               - Z-score normalization fitted only on nominal rows of the *training* period ($z = \\frac{x - \\mu}{\\sigma}$).
               - Missing samples are forward-filled in real time and tracked in a missing-sample mask; clipping at $\\pm 10\\sigma$.
               - Each window is expressed relative to the median of the 256 samples received before it (context baseline).
            2. **Behaviour Analysis (justification layer):**
               - Per-channel signatures: missing/zeroed samples, frozen values, implausible or unnaturally smooth levels,
                 linear ramps, broadband vs. single-tone high-frequency energy, and exact copies of earlier telemetry.
               - Thresholds are calibrated per sensor on normal training data; the measurements also feed the fusion model.
            3. **Statistical Anomaly Detector:**
               - Evaluates mean absolute deviation ($z_{\\text{mean}}$), peak deviation ($z_{\\text{max}}$), and EWMA residual baseline shift.
               - Squashed into $[0, 1]$ via $1 - e^{-\\text{raw} / \\text{scale}}$.
            4. **Rule-Based Safety Layer:**
               - **Hard Range Check:** Detects implausible out-of-range sensor overrides ($> 5.0\\sigma$).
               - **Abrupt Jump Rate:** Catches non-physical step-to-step discontinuities ($> 6.0\\sigma$).
               - **Replay search:** every 8-sample chunk of every channel is compared with all earlier stream positions; exact copies are replays.
            5. **Temporal Sequence Model (LSTM):**
               - Single-layer PyTorch LSTM (64 hidden units) over relative values, first differences and the missing mask.
            6. **Fusion Classifier:**
               - Gradient-boosted trees over detector scores + behaviour features, trained on out-of-fold outputs and
                 probability-calibrated. Its label and probability are the served verdict.
            """
        )

    with col_arch2:
        st.markdown(
            """
            #### 🔬 Fault Patterns vs. Cyber-Attack Signatures
            | Category | Pattern | Signature & Physical Mechanism | Behaviour evidence used |
            |---|---|---|---|
            | **Fault** | **Drift** | Slow sensor calibration decay, gradual ramp | Linear trend, R² ≥ 0.8 |
            | **Fault** | **Stuck-at** | Sensor hardware freeze at static constant | ≥ 80% identical samples |
            | **Fault** | **Dropout** | Signal loss to 0 / NaN packet drop | ≥ 20% missing or zeroed |
            | **Fault** | **Noise Spike** | Severe variance burst (thermal / EMI) | Broadband HF energy |
            | **Attack** | **Spoofing** | Attacker overrides telemetry ($> 8-15\\sigma$) | Implausible / too-smooth level |
            | **Attack** | **Replay** | Attacker copies and replays past telemetry | Exact copy of earlier telemetry |
            | **Attack** | **Injection** | High-frequency unauthorized payload | Single sharp HF tone |
            """
        )
