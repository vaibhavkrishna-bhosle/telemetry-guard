"""Explainable-AI panel: why the model classified a window as it did.

Renders the ``xai`` block produced by ``src/explain.py`` (via
``HybridModel.diagnose`` / ``POST /diagnose``): sensor attribution, the
abnormal values of the affected sensors, detector attribution inside the
fusion model, and the counterfactual.
"""

from __future__ import annotations

from typing import Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

LABEL_COLORS = {"normal": "#15803d", "fault": "#d97706", "attack": "#dc2626"}


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return "missing"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.3g}" if a < 1 else f"{v:.2f}"


def _sensor_chart(xai: dict) -> alt.Chart:
    label = xai["label"]
    df = pd.DataFrame([
        {
            "Sensor": s["channel"],
            "Contribution": s["contribution"],
            "Healed": f"P({label}) {s['p_label_without']:.0%}",
            "Only this abnormal": f"P({label}) {s['p_label_alone']:.0%}",
            "Behaviour": s["behaviour"] or "—",
        }
        for s in xai["sensor_attribution"]
    ])
    color = LABEL_COLORS.get(label, "#2563eb")
    return (
        alt.Chart(df)
        .mark_bar(color=color)
        .encode(
            x=alt.X("Contribution:Q", title=f"Contribution to P({label})", axis=alt.Axis(format="%")),
            y=alt.Y("Sensor:N", sort="-x", title=None),
            tooltip=["Sensor", alt.Tooltip("Contribution:Q", format=".1%"), "Healed", "Only this abnormal", "Behaviour"],
        )
        .properties(height=34 * len(df) + 20)
    )


def _detector_chart(xai: dict) -> alt.Chart:
    df = pd.DataFrame([{"Detector": d["detector"], "Contribution": d["contribution"]}
                       for d in xai["detector_attribution"]])
    return (
        alt.Chart(df)
        .mark_bar(color="#6366f1")
        .encode(
            x=alt.X("Contribution:Q", title=f"Drop in P({xai['label']}) without it", axis=alt.Axis(format="%")),
            y=alt.Y("Detector:N", sort="-x", title=None),
            tooltip=["Detector", alt.Tooltip("Contribution:Q", format=".1%")],
        )
        .properties(height=34 * len(df) + 20)
    )


def _sensor_trace(av: dict, t_start: int) -> alt.Chart:
    """Observed values, the expected healthy band, and the abnormal samples."""
    n = av["n_samples"]
    df = pd.DataFrame({
        "t": np.arange(n) + t_start,
        "value": [np.nan if v is None else v for v in av["values"]],
        "abnormal": av["mask"],
    })
    df["low"], df["high"] = av["expected_low"], av["expected_high"]
    base = alt.Chart(df).encode(x=alt.X("t:Q", title="Timestep"))
    band = base.mark_area(opacity=0.18, color="#15803d").encode(
        y=alt.Y("low:Q", title=f"{av['channel']} ({'sensor units' if av['units'] == 'raw' else 'z'})"),
        y2="high:Q",
    )
    line = base.mark_line(color="#334155").encode(y="value:Q")
    pts = (
        alt.Chart(df[df["abnormal"] & df["value"].notna()])
        .mark_circle(color="#dc2626", size=38)
        .encode(x="t:Q", y="value:Q", tooltip=[alt.Tooltip("t:Q"), alt.Tooltip("value:Q", format=".4g")])
    )
    missing = df[df["abnormal"] & df["value"].isna()]
    layers = [band, line, pts]
    if len(missing):
        layers.append(
            alt.Chart(missing.assign(y=av["expected_value"]))
            .mark_tick(color="#dc2626", thickness=2, size=18)
            .encode(x="t:Q", y="y:Q", tooltip=[alt.Tooltip("t:Q", title="missing at t")])
        )
    return alt.layer(*layers).properties(height=220)


def render_xai(diag: dict) -> None:
    """Draw the explainable-AI section for one diagnosis (JSON form)."""
    xai = diag.get("xai")
    if not xai:
        return
    label = xai["label"]
    color = LABEL_COLORS.get(label, "#2563eb")

    st.markdown("#### 🧠 Explainable AI: why the model decided this")
    st.caption(
        "Sensors are replaced by healthy noise at their baseline and the whole pipeline (all detectors + fusion "
        "model) is re-run. A sensor's contribution averages the probability lost when only it is healed and the "
        "probability gained when only it stays abnormal (an approximate Shapley value)."
    )
    with st.container(border=True):
        for line in xai["narrative"]:
            st.markdown(f"- {line}")

    col_s, col_d = st.columns(2)
    with col_s:
        with st.container(border=True):
            primary = xai.get("primary_sensor")
            st.markdown(
                f"**Affected sensor:** <span style='color:{color}; font-weight:700'>{primary or 'none'}</span>",
                unsafe_allow_html=True,
            )
            st.altair_chart(_sensor_chart(xai), width="stretch")
    with col_d:
        with st.container(border=True):
            st.markdown("**Which detectors drove the fusion model**")
            st.altair_chart(_detector_chart(xai), width="stretch")

    cf = xai.get("counterfactual")
    if cf:
        (st.success if cf["achieved"] else st.info)(f"**Counterfactual:** {cf['text']}", icon=":material/swap_horiz:")

    abnormal = xai.get("abnormal_values") or []
    if abnormal:
        st.markdown("**Abnormal values of the affected sensors**")
        table = pd.DataFrame([
            {
                "Sensor": av["channel"],
                "Behaviour": av["behaviour_title"],
                "Expected range": f"{_fmt(av['expected_low'])} … {_fmt(av['expected_high'])}",
                "Observed range": (f"{_fmt(av['observed_min'])} … {_fmt(av['observed_max'])}"
                                   if av["observed_min"] is not None else "all missing"),
                "Peak value": f"{_fmt(av['peak']['value'])} @ t={av['peak']['t']}",
                "Peak deviation (σ)": (f"{av['peak']['deviation_sigma']:+.1f}"
                                       if av["peak"]["deviation_sigma"] is not None else "—"),
                "Abnormal samples": f"{av['n_abnormal']} / {av['n_samples']}",
                "Missing": av["n_missing"],
                "Abnormal span": (f"t={av['first_t']} … {av['last_t']}" if av["first_t"] is not None else "—"),
            }
            for av in abnormal
        ])
        st.dataframe(table, hide_index=True, width="stretch")
        tabs = st.tabs([av["channel"] for av in abnormal])
        for tab, av in zip(tabs, abnormal):
            with tab:
                st.altair_chart(_sensor_trace(av, int(diag.get("t_start") or 0)), width="stretch")
                st.caption("Green band: expected healthy range (baseline ± 3σ sensor noise). Red: abnormal samples.")
                if av["samples"]:
                    st.dataframe(
                        pd.DataFrame(av["samples"]).rename(columns={
                            "t": "Timestep", "value": "Value", "deviation_sigma": "Deviation (σ)",
                            "missing": "Missing", "index": "Index in window",
                        }),
                        hide_index=True, width="stretch",
                    )

    feats = xai.get("feature_attribution") or []
    if feats:
        with st.expander("Fusion-model feature attribution"):
            st.dataframe(
                pd.DataFrame([{
                    "Feature": f["description"],
                    "Value": f["value"],
                    "Healthy reference": f["reference"],
                    f"Drop in P({label})": f["contribution"],
                } for f in feats]).style.format(precision=3),
                hide_index=True, width="stretch",
            )
            st.caption(
                "Each feature is swapped for its value on the fully healthy version of this window; the change in "
                f"P({label}) is its contribution. Negative values pushed the model away from {label.upper()}."
            )
