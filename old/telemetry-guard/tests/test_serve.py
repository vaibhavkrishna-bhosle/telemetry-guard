"""FastAPI service: endpoints, sessions, auth, limits, drift monitor."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import serve, simulate
from src.serve import ArtifactLoadError, Pipeline


def _rows(a):
    return [[None if not np.isfinite(v) else float(v) for v in row] for row in np.asarray(a, dtype=float)]


def _window(anomaly="normal", pattern=None, seed=1, history=None):
    _, w, _, ctx = simulate.generate_single_window(
        anomaly_type=anomaly, pattern=pattern, seed=seed, profile_seed=42, context_steps=4000,
        context_len=256, history_channels=history,
    )
    return w, ctx


@pytest.fixture()
def client(small_artifacts, monkeypatch):
    monkeypatch.setenv("TG_ARTIFACTS_DIR", str(small_artifacts[0]))
    monkeypatch.delenv("TG_API_KEY", raising=False)
    monkeypatch.setenv("TG_RATE_LIMIT", "0")
    serve._limiter._buckets.clear()
    with TestClient(serve.app) as c:
        yield c


def test_health_and_meta(client, small_artifacts):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"]
    assert h["model_version"] == small_artifacts[1]["model_version"]
    meta = client.get("/meta").json()
    assert meta["window_size"] == 64 and meta["labels"] == ["normal", "fault", "attack"]


def test_predict_returns_calibrated_probabilities(client):
    w, ctx = _window()
    r = client.post("/predict", json={"window": _rows(w), "context": _rows(ctx), "session_id": "p1"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in ("normal", "fault", "attack")
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
    assert body["confidence"] == pytest.approx(max(body["probabilities"].values()))
    assert body["has_context"] is True


def test_diagnose_flags_spoofing_and_explains(client):
    w, ctx = _window("attack", "spoofing", seed=3)
    d = client.post("/diagnose", json={"window": _rows(w), "context": _rows(ctx), "session_id": "d1"}).json()
    assert d["label"] == "attack"
    assert d["verdict"]["headline"].startswith("Classified as a CYBER ATTACK")
    assert d["fusion_details"]["feature_names"][0] == "stat_score"
    assert "raw_window" not in d


def test_dropout_sent_as_null_is_detected(client):
    w, ctx = _window()
    w = w.copy()
    w[:, 2] = np.nan
    d = client.post("/diagnose", json={"window": _rows(w), "context": _rows(ctx), "session_id": "d2"}).json()
    assert any(f["behaviour"] == "dropout" for f in d["behaviour"]["findings"])
    assert d["label"] == "fault"


def test_replay_is_per_session(client):
    w, ctx = _window(seed=5)
    payload = {"window": _rows(w), "context": _rows(ctx)}
    client.post("/predict", json={**payload, "session_id": "a"})
    replayed = client.post("/diagnose", json={**payload, "session_id": "a"}).json()
    assert replayed["rule_details"]["replay_triggered"]
    assert replayed["label"] == "attack"
    other = client.post("/diagnose", json={**payload, "session_id": "b"}).json()
    assert not other["rule_details"]["replay_triggered"]
    client.post("/sessions/a/reset")
    again = client.post("/diagnose", json={**payload, "session_id": "a"}).json()
    assert not again["rule_details"]["replay_triggered"]


def test_stream_endpoint_scores_completed_windows(client):
    df = simulate.generate_telemetry(n_steps=600, seed=8)
    raw = df[[c for c in df.columns if c.startswith("ch_")]].to_numpy()
    r1 = client.post("/stream/live", json={"samples": _rows(raw[:100])}).json()
    assert len(r1["windows"]) == (100 - 64) // 16 + 1
    r2 = client.post("/stream/live", json={"samples": _rows(raw[100:200])}).json()
    starts = [w["t_start"] for w in r1["windows"] + r2["windows"]]
    assert starts == list(range(0, starts[-1] + 1, 16))
    assert r2["buffered_samples"] == 200


def test_batch_endpoint(client):
    w1, _ = _window(seed=1)
    w2, _ = _window("attack", "spoofing", seed=3)
    r = client.post("/predict/batch", json={"windows": [_rows(w1), _rows(w2)]}).json()
    assert r["n"] == 2 and len(r["results"]) == 2


def test_validation_errors(client):
    w, _ = _window()
    assert client.post("/predict", json={"window": [[1.0] * 6] * 10}).status_code == 422
    assert client.post("/predict", json={"window": _rows(w), "session_id": "../etc"}).status_code == 422
    assert client.post("/predict", json={"window": [[1.0, 2.0], [1.0]]}).status_code == 422
    too_many = {"windows": [_rows(w)] * (serve.MAX_BATCH + 1)}
    assert client.post("/predict/batch", json=too_many).status_code == 422


def test_monitor_reports_drift_fields(client):
    for s in range(3):
        w, ctx = _window(seed=20 + s)
        client.post("/predict", json={"window": _rows(w), "context": _rows(ctx), "session_id": "m"})
    m = client.get("/monitor").json()
    assert m["windows_scored_total"] >= 3
    assert {"normal_stat_score_psi", "noise_ratio_vs_training", "drift_alert", "alerts"} <= set(m)


def test_api_key_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("TG_API_KEY", "s3cret")
    assert client.get("/health").status_code == 200  # health stays open
    assert client.get("/meta").status_code == 401
    assert client.get("/meta", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/meta", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_rate_limit(client, monkeypatch):
    monkeypatch.setenv("TG_RATE_LIMIT", "3")
    serve._limiter._buckets.clear()
    codes = [client.get("/meta").status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and 429 in codes[3:]


def test_body_size_limit(client, monkeypatch):
    monkeypatch.setenv("TG_MAX_BODY_BYTES", "100")
    w, _ = _window()
    assert client.post("/predict", json={"window": _rows(w)}).status_code == 413


def test_missing_scaler_is_a_hard_error(small_artifacts, tmp_path, monkeypatch):
    import shutil

    for f in small_artifacts[0].iterdir():
        if f.is_file() and f.name != "scaler.json":
            shutil.copy(f, tmp_path / f.name)
    monkeypatch.delenv("TG_ALLOW_REFERENCE_SCALER", raising=False)
    with pytest.raises(ArtifactLoadError, match="scaler"):
        Pipeline(tmp_path)
    monkeypatch.setenv("TG_ALLOW_REFERENCE_SCALER", "1")
    p = Pipeline(tmp_path)
    assert p.warnings  # reported as degraded, not silent


def test_session_cache_is_bounded(small_pipeline):
    small_pipeline.max_sessions = 3
    w, _ = _window()
    for i in range(6):
        small_pipeline.predict_window(w, session_id=f"s{i}")
    assert small_pipeline.history_info("s5")["sessions"] <= 3
