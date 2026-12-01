"""Explainable-AI layer: sensor attribution, abnormal values, counterfactuals."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import serve, simulate
from src.explain import healthy_view, noise_sigma


def _window(anomaly="normal", pattern=None, seed=3, channels=None):
    _, w, label, ctx = simulate.generate_single_window(
        anomaly_type=anomaly, pattern=pattern, seed=seed, profile_seed=42, context_steps=4000,
        context_len=256, affected_channels=channels,
    )
    return w, ctx, label


@pytest.mark.parametrize("anomaly,pattern", [
    ("attack", "spoofing"), ("fault", "dropout"), ("fault", "stuck_at"), ("attack", "injection"),
])
def test_affected_sensor_is_identified(small_pipeline, anomaly, pattern):
    w, ctx, _ = _window(anomaly, pattern, channels=[2])
    d = small_pipeline.diagnose_window(w, use_history=False, context=ctx)
    xai = d["xai"]
    assert xai["label"] == d["label"]
    if d["label"] == "normal":
        pytest.skip("tiny test model missed this window")
    assert xai["primary_sensor"] == "ch_2"
    top = xai["sensor_attribution"][0]
    assert top["channel"] == "ch_2" and top["contribution"] > 0.2
    assert xai["counterfactual"]["achieved"]
    assert "ch_2" in xai["counterfactual"]["channels"]
    av = {a["channel"]: a for a in xai["abnormal_values"]}
    assert "ch_2" in av and av["ch_2"]["n_abnormal"] > 0
    assert av["ch_2"]["units"] == "raw"
    assert any("ch_2" in line for line in xai["narrative"])


def test_abnormal_values_are_in_sensor_units(small_pipeline):
    w, ctx, _ = _window("attack", "spoofing", channels=[1])
    d = small_pipeline.diagnose_window(w, use_history=False, context=ctx)
    av = next(a for a in d["xai"]["abnormal_values"] if a["channel"] == "ch_1")
    peak = av["peak"]
    # The reported peak is a real sample of the window that was sent.
    assert peak["value"] == pytest.approx(w[peak["index"], 1], rel=1e-6, abs=1e-6)
    assert not (av["expected_low"] <= peak["value"] <= av["expected_high"])
    assert av["peak"]["t"] == d["t_start"] + peak["index"]


def test_dropout_reports_missing_samples(small_pipeline):
    w, ctx, _ = _window()
    w = w.copy()
    w[10:40, 4] = np.nan
    d = small_pipeline.diagnose_window(w, use_history=False, context=ctx)
    av = next(a for a in d["xai"]["abnormal_values"] if a["channel"] == "ch_4")
    assert av["n_missing"] == 30 and av["behaviour"] == "dropout"
    assert av["first_t"] == d["t_start"] + 10 and av["last_t"] == d["t_start"] + 39


def test_normal_window_has_no_dominant_sensor(small_pipeline):
    w, ctx, _ = _window(seed=11)
    d = small_pipeline.diagnose_window(w, use_history=False, context=ctx)
    if d["label"] != "normal":
        pytest.skip("tiny test model flagged a normal window")
    xai = d["xai"]
    assert xai["primary_sensor"] is None and xai["counterfactual"] is None
    assert max(abs(s["contribution"]) for s in xai["sensor_attribution"]) < 0.2


def test_explanation_is_deterministic_and_json_safe(small_pipeline):
    w, ctx, _ = _window("fault", "drift", channels=[0])
    a = small_pipeline.diagnose_window(w, use_history=False, context=ctx)["xai"]
    b = small_pipeline.diagnose_window(w, use_history=False, context=ctx)["xai"]
    assert a["sensor_attribution"] == b["sensor_attribution"]
    json.dumps(serve._to_jsonable(a), allow_nan=False)


def test_healthy_view_only_touches_selected_channels(small_pipeline):
    w, ctx, _ = _window("attack", "spoofing", channels=[3])
    view = small_pipeline.window_view(w, use_history=False, context=ctx)
    sigma = noise_sigma(small_pipeline.calibration, small_pipeline.n_channels)
    hv = healthy_view(view, [3], sigma)
    others = [c for c in range(small_pipeline.n_channels) if c != 3]
    np.testing.assert_array_equal(hv.z_rel[:, others], view.z_rel[:, others])
    assert np.abs(hv.z_rel[:, 3]).max() < 6 * sigma[3]
    assert not hv.missing[:, 3].any()


def test_explain_endpoint(small_artifacts, monkeypatch):
    monkeypatch.setenv("TG_ARTIFACTS_DIR", str(small_artifacts[0]))
    monkeypatch.delenv("TG_API_KEY", raising=False)
    monkeypatch.setenv("TG_RATE_LIMIT", "0")
    serve._limiter._buckets.clear()
    w, ctx, _ = _window("attack", "spoofing", channels=[2])
    rows = lambda a: [[None if not np.isfinite(v) else float(v) for v in r] for r in a]  # noqa: E731
    with TestClient(serve.app) as c:
        body = c.post("/explain", json={"window": rows(w), "context": rows(ctx), "session_id": "x1"}).json()
        stream = c.post("/stream/x2", json={"samples": rows(w), "diagnose": True}).json()
    assert body["label"] == "attack" and body["xai"]["primary_sensor"] == "ch_2"
    assert body["headline"].startswith("Classified as a CYBER ATTACK")
    assert {"sensor_attribution", "abnormal_values", "counterfactual", "narrative"} <= set(body["xai"])
    # Bulk stream diagnoses skip the (slower) explanation unless asked.
    assert all(win["xai"] is None for win in stream["windows"])
