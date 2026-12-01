"""Behaviour of the dashboard API, run against the model in api/model."""

import os

import pytest
from fastapi.testclient import TestClient

from api.main import app

# Version of the model whose measurements the project report quotes.
REPORT_MODEL = "45c2de614d22"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def fresh_sessions(client):
    client.post("/sim/reset/test-console")


def send(client, choice, channels="auto"):
    res = client.post("/sim/request", json={"choice": choice, "channels": channels, "session_id": "test-console"})
    assert res.status_code == 200, res.text
    return res.json()


def test_existing_service_routes_still_work(client):
    health = client.get("/health").json()
    assert health["model_loaded"] is True
    assert client.get("/meta").json()["n_channels"] == 6
    if "TG_ARTIFACTS_DIR" not in os.environ:
        assert health["model_version"] == REPORT_MODEL


def test_request_returns_window_and_justified_verdict(client, monkeypatch):
    # Windows are seeded from the clock, and the detector misses a few percent of
    # random spoofing windows. Fix the seed so this checks the response, not luck.
    monkeypatch.setattr("api.main.time.time_ns", lambda: 3)
    body = send(client, "spoofing", "ch_0")
    assert body["true_label"] == "attack"
    assert body["affected"] == [0]
    assert len(body["window"]) == 64 and len(body["window"][0]) == 6
    diag = body["diagnosis"]
    assert diag["label"] == "attack"
    assert diag["verdict"]["headline"]
    assert diag["xai"]["sensor_attribution"]
    assert "normalized_window" not in diag
    assert body["history"]["samples"] > 0


def test_replay_sends_a_warm_up_when_nothing_was_recorded(client):
    body = send(client, "replay")
    assert body["true_label"] == "attack"
    assert any("warm-up" in note for note in body["notes"])
    assert body["diagnosis"]["rule_details"]["replay_triggered"] is True


def test_replay_reuses_the_last_normal_window(client):
    send(client, "normal")
    body = send(client, "replay")
    assert any("most recent normal window" in note for note in body["notes"])


def test_mystery_hides_nothing_from_the_response_but_flags_it(client):
    body = send(client, "mystery")
    assert body["hidden"] is True
    assert body["choice"] != "mystery"


def test_dropout_missing_samples_are_null(client):
    body = send(client, "dropout", "all")
    flat = [v for row in body["window"] for v in row]
    assert any(v is None or v == 0 for v in flat)


@pytest.mark.parametrize("payload", [
    {"choice": "nonsense"},
    {"choice": "drift", "channels": "ch_99"},
    {"choice": "drift", "session_id": "bad session!"},
])
def test_request_rejects_bad_input(client, payload):
    assert client.post("/sim/request", json=payload).status_code == 422


def test_timelapse_has_frames_with_focus_and_tiles(client):
    body = client.get("/sim/timelapse/drift").json()
    assert body["title"].startswith("Sensor drift")
    assert len(body["stream"]) == len(body["stacked"]) > body["window_size"]
    assert body["incidents"][0]["pattern"] == "drift"
    frame = body["frames"][-1]
    assert frame["verdict"] in {"normal", "fault", "attack"}
    assert frame["focus"]["behaviour"] in body["behaviours"]
    assert frame["tiles"]
    assert set(frame["evidence"]) == set(body["behaviours"])
    assert any(f["focus"]["is_incident"] for f in body["frames"])


def test_timelapse_unknown_scenario_is_404(client):
    assert client.get("/sim/timelapse/nope").status_code == 404


def test_scenario_list(client):
    keys = [s["key"] for s in client.get("/sim/scenarios").json()]
    assert keys[0] == "full_pass" and "replay" in keys


STREAM = {"steps": 600, "fault_ratio": 0.1, "attack_ratio": 0.1, "session_id": "test-stream"}


def test_stream_steps_through_windows_and_finishes(client):
    start = client.post("/sim/stream/start", json=STREAM).json()
    total = start["n_windows"]
    assert total > 10
    first = client.post("/sim/stream/step", json={**STREAM, "position": 0, "count": 4}).json()
    assert [r["index"] for r in first["rows"]] == [0, 1, 2, 3]
    assert first["finished"] is False
    last = client.post("/sim/stream/step", json={**STREAM, "position": total - 2, "count": 10}).json()
    assert len(last["rows"]) == 2 and last["finished"] is True


def test_stream_injection_rewrites_only_the_requested_windows(client):
    client.post("/sim/stream/start", json=STREAM)
    body = client.post(
        "/sim/stream/step",
        json={**STREAM, "position": 0, "count": 4, "inject": "attack", "inject_count": 2},
    ).json()
    assert [r["injected"] for r in body["rows"]] == ["attack", "attack", None, None]
    assert [r["true_label"] for r in body["rows"][:2]] == ["attack", "attack"]


def run_stream(client, **config):
    """Score every window of a stream, as the Live stream screen does."""
    total = client.post("/sim/stream/start", json=config).json()["n_windows"]
    rows = []
    while len(rows) < total:
        body = client.post("/sim/stream/step", json={**config, "position": len(rows), "count": 32})
        rows += body.json()["rows"]
    return rows


@pytest.mark.parametrize("steps", [500, 2000])
def test_short_healthy_streams_raise_few_false_alarms(client, steps):
    rows = run_stream(client, steps=steps, fault_ratio=0.0, attack_ratio=0.0, session_id="test-quiet")
    assert all(r["true_label"] == "normal" for r in rows)
    flagged = sum(r["predicted_label"] != "normal" for r in rows)
    assert flagged <= 0.05 * len(rows), f"{flagged} of {len(rows)} healthy windows flagged"


def test_default_stream_has_both_incident_kinds_and_scores_them(client):
    rows = run_stream(client, steps=2000, fault_ratio=0.1, attack_ratio=0.1, session_id="test-default")
    assert {"normal", "fault", "attack"} == {r["true_label"] for r in rows}
    accuracy = sum(r["correct"] for r in rows) / len(rows)
    assert accuracy >= 0.8, f"accuracy {accuracy:.1%}"


@pytest.mark.parametrize("mode,params", [
    ("drift", {"magnitude": 3.5}),
    ("noise_spike", {"magnitude": 3.5}),
    ("spoofing", {"spoof_val": 10.0}),
    ("injection", {"inject_freq": 15.0, "inject_amp": 2.5}),
])
def test_playground_scores_a_tuned_window(client, mode, params):
    body = client.post("/sim/playground", json={"mode": mode, **params}).json()
    assert body["label"] in {"normal", "fault", "attack"}
    assert 0 <= body["scores"]["statistical"] <= 1
    assert len(body["window"]) == 64


def test_playground_rejects_out_of_range_values(client):
    assert client.post("/sim/playground", json={"mode": "drift", "magnitude": 99}).status_code == 422
