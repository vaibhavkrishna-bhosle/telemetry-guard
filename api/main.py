"""Backend for the Next.js dashboard.

This is the existing FastAPI detection service (``old/telemetry-guard/src/serve.py``,
used unchanged) with ``/sim`` routes added for what the Streamlit dashboard did
inside its own process: generating telemetry windows, playing the scripted
time-lapse scenarios, stepping a continuous stream and tuning a single window.

It serves the model the project report measured, kept in ``api/model``, so
screens and report agree. Set ``TG_ARTIFACTS_DIR`` to serve another one.

Run from the project root:

    npm run api
"""

from __future__ import annotations

import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Literal, Optional

# The Python project lives in old/ and is treated as read-only, so don't
# leave new __pycache__ files in it.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
LEGACY = ROOT / "old" / "telemetry-guard"
if not (LEGACY / "src" / "serve.py").exists():
    raise RuntimeError(f"Detection code not found at {LEGACY}")
sys.path.insert(0, str(LEGACY))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from src.serve import (  # noqa: E402
    SESSION_ID_PATTERN,
    Auth,
    Pipeline,
    _get_pipeline,
    _to_jsonable,
    app,
    diagnosis_to_json,
)

from src import preprocess, serve, simulate  # noqa: E402
from src import timelapse as tl  # noqa: E402

# The service reads this when it starts; TG_ARTIFACTS_DIR still takes priority.
serve.ARTIFACTS_DIR = ROOT / "api" / "model"

# choice -> (anomaly type, pattern, title)
REQUEST_TYPES = {
    "drift": ("fault", "drift", "Sensor drift"),
    "stuck_at": ("fault", "stuck_at", "Stuck-at"),
    "dropout": ("fault", "dropout", "Dropout"),
    "noise_spike": ("fault", "noise_spike", "Noise burst"),
    "spoofing": ("attack", "spoofing", "Spoofing"),
    "replay": ("attack", "replay", "Replay"),
    "injection": ("attack", "injection", "Injection"),
    "normal": ("normal", None, "Normal telemetry"),
}
CONTEXT_LEN = 256

# Last healthy window each console session sent: what a replay attacker records.
_recorded: Dict[str, np.ndarray] = {}
# Scenarios and the stream share session state inside the pipeline.
_timelapse_lock = threading.Lock()
_console_lock = threading.Lock()


def _profile(pipeline: Pipeline) -> dict:
    """Arguments that make generated windows match the satellite the models were trained on."""
    return {
        "profile_seed": int(pipeline.meta.get("seed", 42)),
        "context_steps": int(pipeline.meta.get("n_steps", 20000)),
        "context_len": CONTEXT_LEN,
    }


def _rounded(values: np.ndarray, digits: int = 4) -> list:
    """2-D array as nested lists with NaN as null."""
    arr = np.round(np.asarray(values, dtype=float), digits)
    return [[float(v) if np.isfinite(v) else None for v in row] for row in arr]


def _compact(diag: dict) -> dict:
    body = diagnosis_to_json(diag)
    for key in ("normalized_window", "missing_mask", "baseline"):
        body.pop(key, None)
    return body


# --------------------------------------------------------------------------
# Request console
# --------------------------------------------------------------------------
class SimRequest(BaseModel):
    choice: Literal["drift", "stuck_at", "dropout", "noise_spike", "spoofing", "replay", "injection",
                    "normal", "mystery"]
    channels: str = Field(default="auto", description="'auto', 'all' or one channel name")
    session_id: str = Field(default="web-console", pattern=SESSION_ID_PATTERN)


def _make_window(pipeline: Pipeline, anomaly_type, pattern, affected, history=None):
    _, window, label, context = simulate.generate_single_window(
        window_size=pipeline.window_size,
        n_channels=pipeline.n_channels,
        anomaly_type=anomaly_type,
        pattern=pattern,
        affected_channels=affected,
        history_channels=history,
        seed=int(time.time_ns() % 2_147_483_647),
        **_profile(pipeline),
    )
    return window, label, context


@app.post("/sim/request", dependencies=[Auth])
def sim_request(request: SimRequest) -> dict:
    """Generate one telemetry window with the chosen behaviour and diagnose it."""
    pipeline = _get_pipeline()
    session = request.session_id

    affected: Optional[List[int]] = None
    if request.channels == "all":
        affected = list(range(pipeline.n_channels))
    elif request.channels in pipeline.channel_cols:
        affected = [pipeline.channel_cols.index(request.channels)]
    elif request.channels != "auto":
        raise HTTPException(status_code=422, detail=f"unknown channel '{request.channels}'")

    choice = request.choice
    hidden = choice == "mystery"
    if hidden:
        choice = str(np.random.default_rng().choice(list(REQUEST_TYPES)))
    anomaly_type, pattern, title = REQUEST_TYPES[choice]

    notes: List[str] = []
    with _console_lock:
        history = None
        if pattern == "replay":
            history = _recorded.get(session)
            if history is not None:
                notes.append("Replayed the most recent normal window you sent, as an attacker masking a problem would.")
            else:
                warmup, _, warm_context = _make_window(pipeline, "normal", None, None)
                pipeline.diagnose_window(warmup, session_id=session, context=warm_context)
                _recorded[session] = history = warmup
                notes.append("Sent one normal warm-up request first, so there was recorded healthy telemetry to replay.")

        window, true_label, context = _make_window(pipeline, anomaly_type, pattern, affected, history)
        started = time.perf_counter()
        diag = pipeline.diagnose_window(window, session_id=session, context=context)
        latency_ms = (time.perf_counter() - started) * 1000
        if true_label == "normal":
            _recorded[session] = window

    return {
        "choice": choice,
        "title": title,
        "true_label": true_label,
        "hidden": hidden,
        "affected": affected,
        "notes": notes,
        "latency_ms": latency_ms,
        "window": _rounded(window),
        "diagnosis": _compact(diag),
        "history": pipeline.history_info(session),
    }


@app.post("/sim/reset/{session_id}", dependencies=[Auth])
def sim_reset(session_id: str) -> dict:
    """Forget a console session's stream history and recorded healthy window."""
    pipeline = _get_pipeline()
    with _console_lock:
        pipeline.reset_history(session_id)
        _recorded.pop(session_id, None)
    return {"status": "ok", "history": pipeline.history_info(session_id)}


# --------------------------------------------------------------------------
# Time-lapse
# --------------------------------------------------------------------------
@app.get("/sim/scenarios", dependencies=[Auth])
def sim_scenarios() -> list:
    return [{"key": key, "title": s["title"], "story": s["story"]} for key, s in tl.SCENARIOS.items()]


def _focus(pipeline: Pipeline, row, incidents) -> dict:
    """The behaviour and channel to explain for one frame."""
    behaviour, chans = tl.focus_for_frame(row, incidents, pipeline.channel_cols)
    feats = row["channels"]
    if behaviour and chans:
        best = max(chans, key=lambda c: tl.evidence_ratio(behaviour, feats[c]))
        return {"behaviour": behaviour, "channel": best, "is_incident": True}
    behaviour, best = max(
        ((b, c) for b in tl.CONDITIONS for c in range(len(feats))),
        key=lambda bc: tl.evidence_ratio(bc[0], feats[bc[1]]),
    )
    return {"behaviour": behaviour, "channel": best, "is_incident": False}


@lru_cache(maxsize=16)
def _scenario(key: str) -> dict:
    pipeline = _get_pipeline()
    with _timelapse_lock:
        stream, truth, incidents = tl.build_scenario(pipeline, key)
        frames = tl.run_timelapse(pipeline, stream, truth, context=tl.scenario_context(pipeline))
    z = tl.normalized_stream(pipeline, stream)

    out = []
    for _, row in frames.iterrows():
        focus = _focus(pipeline, row, incidents)
        kind = tl.BEHAVIOUR_KIND[focus["behaviour"]]
        tiles = [
            {**tile, "kind": kind}
            for tile in tl.condition_rows(focus["behaviour"], row["channels"][focus["channel"]])
        ]
        tiles += [{"context": None, "kind": "attack", **tile} for tile in tl.rule_rows(row)]
        frame = row.to_dict()
        frame["evidence"] = {b: frame.pop(f"ev_{b}") for b in tl.CONDITIONS}
        frame["focus"] = focus
        frame["tiles"] = tiles
        out.append(frame)

    return _to_jsonable({
        "key": key,
        "title": tl.SCENARIOS[key]["title"],
        "story": tl.SCENARIOS[key]["story"],
        "window_size": pipeline.window_size,
        "channel_cols": pipeline.channel_cols,
        "behaviours": list(tl.CONDITIONS),
        "behaviour_names": tl.BEHAVIOUR_NAMES,
        "range_threshold": tl.RANGE_THRESHOLD,
        "stream": _rounded(z, 3),
        "stacked": _rounded(tl.stacked_stream(pipeline, z), 3),
        "offsets": tl.channel_offsets(pipeline),
        "incidents": incidents.to_dict(orient="records"),
        "frames": out,
    })


@app.get("/sim/timelapse/{key}", dependencies=[Auth])
def sim_timelapse(key: str) -> dict:
    """Every frame of one scripted pass. Computed once, then cached."""
    if key not in tl.SCENARIOS:
        raise HTTPException(status_code=404, detail=f"unknown scenario '{key}'")
    return _scenario(key)


# --------------------------------------------------------------------------
# Continuous stream
# --------------------------------------------------------------------------
class StreamConfig(BaseModel):
    steps: int = Field(default=2000, ge=500, le=10000)
    fault_ratio: float = Field(default=0.1, ge=0.0, le=0.3)
    attack_ratio: float = Field(default=0.1, ge=0.0, le=0.3)
    session_id: str = Field(default="web-stream", pattern=SESSION_ID_PATTERN)


class StreamStep(StreamConfig):
    position: int = Field(..., ge=0)
    count: int = Field(default=1, ge=1, le=32)
    inject: Optional[Literal["fault", "attack"]] = None
    inject_count: int = Field(default=0, ge=0)


def _stream_telemetry(pipeline: Pipeline, steps: int, fault_ratio: float, attack_ratio: float) -> pd.DataFrame:
    """``steps`` of telemetry that changes at the pace the models were trained on.

    ``simulate.generate_telemetry`` spreads each channel's slow wave over the
    whole series, so asking it for a short stream makes healthy telemetry move
    many times faster than in training and it gets flagged. Here the healthy
    signal is built at the training length and its last ``steps`` are used (the
    part furthest from the training split); incidents are then injected the same
    way ``generate_telemetry`` does it.
    """
    seed = int(pipeline.meta.get("seed", 42))
    rng = np.random.default_rng(seed)
    length = max(int(pipeline.meta.get("n_steps", 20000)), steps)
    channels = simulate._make_base_signal(rng, length, pipeline.n_channels)[-steps:].copy()
    labels = np.full(steps, "normal", dtype=object)
    occupied = np.zeros(steps, dtype=bool)

    # Place every segment before applying any, so faults and attacks never overlap.
    plan = [
        (label, apply, patterns, simulate._place_segments(rng, steps, occupied, int(round(ratio * steps))))
        for label, apply, patterns, ratio in (
            ("fault", simulate._apply_fault, simulate.FAULT_PATTERNS, fault_ratio),
            ("attack", simulate._apply_attack, simulate.ATTACK_PATTERNS, attack_ratio),
        )
    ]
    for label, apply, patterns, segments in plan:
        for start, end in segments:
            apply(rng, channels, start, end, patterns[rng.integers(0, len(patterns))])
            labels[start:end] = label

    df = pd.DataFrame(channels, columns=pipeline.channel_cols)
    df["t"] = np.arange(steps)
    df["label"] = labels.astype(str)
    return df


@lru_cache(maxsize=8)
def _dataset(steps: int, fault_ratio: float, attack_ratio: float):
    pipeline = _get_pipeline()
    df = _stream_telemetry(pipeline, steps, fault_ratio, attack_ratio)
    return preprocess.make_windows(
        df, pipeline.channel_cols, window_size=pipeline.window_size, stride=pipeline.stride,
    )


@app.post("/sim/stream/start", dependencies=[Auth])
def sim_stream_start(config: StreamConfig) -> dict:
    """Prepare a simulated stream and clear the receiver's memory of the last run."""
    pipeline = _get_pipeline()
    X, _, _ = _dataset(config.steps, config.fault_ratio, config.attack_ratio)
    pipeline.reset_history(config.session_id)
    return {"n_windows": len(X), "history": pipeline.history_info(config.session_id)}


@app.post("/sim/stream/step", dependencies=[Auth])
def sim_stream_step(step: StreamStep) -> dict:
    """Score the next ``count`` windows, rewriting the first ``inject_count`` with an incident."""
    pipeline = _get_pipeline()
    X, y, t_index = _dataset(step.steps, step.fault_ratio, step.attack_ratio)
    rows = []
    end = min(step.position + step.count, len(X))
    for offset, i in enumerate(range(step.position, end)):
        window = X[i].copy()
        true_label = preprocess.LABELS[int(y[i])]
        injected = step.inject if step.inject and offset < step.inject_count else None
        if injected == "fault":
            window = simulate.inject_fault(window, pattern="drift", magnitude=3.5)
            true_label = "fault"
        elif injected == "attack":
            window = simulate.inject_attack(window, pattern="spoofing", spoof_val=10.0)
            true_label = "attack"
        res = pipeline.predict_window(window, t_start=int(t_index[i]), session_id=step.session_id)
        scores = res["component_scores"]
        rows.append({
            "index": i,
            "t_start": res["t_start"],
            "injected": injected,
            "true_label": true_label,
            "predicted_label": res["label"],
            "confidence": res["confidence"],
            "statistical": scores["statistical"],
            "rule": scores["rule"],
            "sequence": scores["sequence_probs"],
            "correct": res["label"] == true_label,
        })
    return _to_jsonable({
        "rows": rows,
        "n_windows": len(X),
        "finished": end >= len(X),
        "history": pipeline.history_info(step.session_id),
    })


# --------------------------------------------------------------------------
# Parameter playground
# --------------------------------------------------------------------------
class Playground(BaseModel):
    mode: Literal["drift", "noise_spike", "spoofing", "injection"]
    magnitude: float = Field(default=3.5, ge=0.0, le=10.0)
    spoof_val: float = Field(default=10.0, ge=1.0, le=25.0)
    inject_freq: float = Field(default=15.0, ge=1.0, le=30.0)
    inject_amp: float = Field(default=2.5, ge=0.5, le=6.0)


@app.post("/sim/playground", dependencies=[Auth])
def sim_playground(request: Playground) -> dict:
    """Score one window built from the slider values, judged on its own."""
    pipeline = _get_pipeline()
    anomaly_type = "attack" if request.mode in ("spoofing", "injection") else "fault"
    params = {
        "drift": {"magnitude": request.magnitude},
        "noise_spike": {"magnitude": request.magnitude},
        "spoofing": {"spoof_val": request.spoof_val},
        "injection": {"inject_freq": request.inject_freq, "inject_amp": request.inject_amp},
    }[request.mode]
    _, window, _, context = simulate.generate_single_window(
        window_size=pipeline.window_size,
        n_channels=pipeline.n_channels,
        anomaly_type=anomaly_type,
        pattern=request.mode,
        seed=99,
        **params,
        **_profile(pipeline),
    )
    view = pipeline.window_view(window, use_history=False, context=context)
    diag = pipeline.model.diagnose(view, explain=False)
    return _to_jsonable({
        "label": diag["label"],
        "confidence": diag["confidence"],
        "headline": diag["verdict"]["headline"],
        "summary": diag["verdict"]["summary"],
        "scores": {
            "statistical": diag["component_scores"]["statistical"],
            "rule": diag["component_scores"]["rule"],
            "sequence_attack": diag["sequence_details"]["probs"]["attack"],
        },
        "channel_cols": pipeline.channel_cols,
        "window": _rounded(window),
    })
