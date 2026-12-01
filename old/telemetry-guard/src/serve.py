"""FastAPI inference service (and the ``Pipeline`` the dashboard shares).

Endpoints
---------
GET  /health                  liveness + whether artifacts loaded (no auth)
GET  /meta                    window geometry, labels, model version
POST /predict                 classify one window
POST /diagnose                classify one window and justify the verdict
POST /explain                 explainable-AI report: which sensor drove the
                              verdict, its abnormal values, counterfactual
POST /predict/batch           classify up to MAX_BATCH windows in one call
POST /stream/{session_id}     push raw samples; get a verdict for every window
                              completed by them (stride-spaced)
POST /sessions/{id}/reset     clear one session's stream history
POST /history/reset           same, for ``?session_id=`` (default "default")
GET  /monitor                 input / score drift versus the training reference

Sessions
--------
Replay detection and the context baseline need the stream's history, so each
client stream is a *session* (``session_id``, default ``"default"``) with its
own :class:`~src.stream.StreamBuffer` and lock. Different clients no longer
share or race on one buffer. Sessions are kept in an LRU cache
(``TG_MAX_SESSIONS``).

Security / limits (environment variables)
-----------------------------------------
TG_API_KEY            when set, every endpoint except /health requires the
                      header ``X-API-Key: <key>``.
TG_RATE_LIMIT         requests per minute per client (API key or IP); default 600.
TG_MAX_BODY_BYTES     request body limit; default 2,000,000.
TG_MAX_SESSIONS       sessions kept in memory; default 256.
TG_ARTIFACTS_DIR      where to load artifacts from; default ``artifacts/``.
TG_ALLOW_REFERENCE_SCALER=1
                      allow starting without ``artifacts/scaler.json`` by
                      re-simulating a reference scaler (development only; the
                      service then reports ``degraded``). By default a missing
                      scaler is a hard error rather than a silent fallback.

Artifacts (produced by ``python -m src.train``): statistical_detector.joblib,
sequence_model.joblib, fusion_classifier.joblib, scaler.json,
behaviour_calibration.json, monitor_reference.json, meta.json.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Deque, Dict, List, Optional

import joblib
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from src.behaviour import BehaviourCalibration
from src.hybrid import HybridModel
from src.models.fusion import weighted_fusion
from src.preprocess import LABELS, causal_normalize, fit_stream_scaler, missing_mask
from src.stream import MAX_HISTORY, StreamBuffer

logger = logging.getLogger("telemetry_guard.serve")
logging.basicConfig(level=logging.INFO)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

_STAT_FILENAME = "statistical_detector.joblib"
_SEQ_FILENAME = "sequence_model.joblib"
_FUSION_FILENAME = "fusion_classifier.joblib"
_META_FILENAME = "meta.json"
_SCALER_FILENAME = "scaler.json"
_CALIBRATION_FILENAME = "behaviour_calibration.json"
_MONITOR_FILENAME = "monitor_reference.json"

DEFAULT_SESSION = "default"
MAX_BATCH = 256
MAX_STREAM_SAMPLES = 4096
MAX_CONTEXT_SAMPLES = 2048
SESSION_ID_PATTERN = r"^[A-Za-z0-9_.\-]{1,64}$"
_MONITOR_WINDOW = 500  # recent windows kept for drift statistics
PSI_ALERT = 0.25
NOISE_RATIO_ALERT = (0.5, 2.0)


class ArtifactLoadError(RuntimeError):
    """Raised when required model artifacts cannot be found/loaded."""


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _psi(sample: np.ndarray, ref_quantiles: List[float]) -> Optional[float]:
    """Population stability index of ``sample`` against reference deciles."""
    if len(sample) < 30 or not ref_quantiles:
        return None
    edges = np.unique(np.asarray(ref_quantiles, dtype=float))
    if len(edges) < 3:
        return None
    inner = edges[1:-1]
    expected = np.full(len(inner) + 1, 1.0 / (len(inner) + 1))
    actual = np.bincount(np.searchsorted(inner, sample, side="right"), minlength=len(inner) + 1) / len(sample)
    actual = np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


class _Session:
    def __init__(self, buffer: StreamBuffer) -> None:
        self.buffer = buffer
        self.lock = threading.Lock()
        self.next_window_t: Optional[int] = None  # for /stream ingestion


class Pipeline:
    """Loaded artifacts + per-session stream state. Shared by the FastAPI
    service and the Streamlit dashboard so both stay in lockstep."""

    def __init__(
        self,
        artifacts_dir: Path = ARTIFACTS_DIR,
        history_size: int = MAX_HISTORY,
        max_sessions: Optional[int] = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        meta = _read_json(self.artifacts_dir / _META_FILENAME)
        if meta is None:
            raise ArtifactLoadError(
                f"Missing '{self.artifacts_dir / _META_FILENAME}'. Run `python -m src.train` first."
            )
        self.meta = meta
        self.model_version: Optional[str] = meta.get("model_version")
        self.window_size: int = int(meta["window_size"])
        self.stride: int = int(meta.get("stride", 16))
        self.channel_cols: List[str] = list(meta["channel_cols"])
        self.n_channels: int = len(self.channel_cols)
        self.history_size = int(history_size)
        self.max_sessions = max_sessions or _env_int("TG_MAX_SESSIONS", 256)
        self.warnings: List[str] = []

        self.mean_, self.std_ = self._load_scaler()
        cal = _read_json(self.artifacts_dir / _CALIBRATION_FILENAME)
        if cal is None:
            self.warnings.append("behaviour_calibration.json missing; using default thresholds")
        self.model = HybridModel(
            self.channel_cols,
            statistical=self._load_artifact(_STAT_FILENAME),
            sequence=self._load_artifact(_SEQ_FILENAME),
            fusion=self._load_artifact(_FUSION_FILENAME),
            calibration=BehaviourCalibration.from_dict(cal) if cal else None,
            scaler=(self.mean_, self.std_),
        )
        self.monitor_reference = _read_json(self.artifacts_dir / _MONITOR_FILENAME) or {}

        self._sessions: "OrderedDict[str, _Session]" = OrderedDict()
        self._sessions_lock = threading.Lock()
        self._monitor_lock = threading.Lock()
        self._recent: Deque[dict] = deque(maxlen=_MONITOR_WINDOW)
        self._n_scored = 0

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def _load_artifact(self, filename: str):
        path = self.artifacts_dir / filename
        if not path.exists():
            raise ArtifactLoadError(f"Missing required artifact '{path}'. Run `python -m src.train` first.")
        return joblib.load(path)

    def _load_scaler(self) -> tuple:
        data = _read_json(self.artifacts_dir / _SCALER_FILENAME)
        if data is not None:
            try:
                mean_by_col = dict(zip(data["channel_cols"], data["mean"]))
                # "unit" (noise-based model scale) supersedes the global std.
                std_by_col = dict(zip(data["channel_cols"], data.get("unit", data["std"])))
                mean = np.array([mean_by_col[c] for c in self.channel_cols], dtype=float)
                std = np.array([max(std_by_col[c], 1e-8) for c in self.channel_cols], dtype=float)
                return mean, std
            except KeyError as exc:
                raise ArtifactLoadError(f"scaler.json does not cover channel {exc}") from None
        if os.environ.get("TG_ALLOW_REFERENCE_SCALER") == "1":
            from src.simulate import generate_telemetry

            msg = "scaler.json missing: using a re-simulated reference scaler (TG_ALLOW_REFERENCE_SCALER=1)"
            logger.warning(msg)
            self.warnings.append(msg)
            ref = generate_telemetry(n_steps=4000, n_channels=self.n_channels, seed=int(self.meta.get("seed", 42)))
            _, mean, std = fit_stream_scaler(ref, self.channel_cols)
            return mean, std
        raise ArtifactLoadError(
            f"Missing '{self.artifacts_dir / _SCALER_FILENAME}'. The scaler must come from training; "
            "set TG_ALLOW_REFERENCE_SCALER=1 to fall back to a simulated reference (development only)."
        )

    # ------------------------------------------------------------------ #
    # Backward-compatible attribute access
    # ------------------------------------------------------------------ #
    @property
    def sequence_backend(self) -> Optional[str]:
        return self.model.sequence_backend

    @property
    def statistical(self):
        return self.model.statistical

    @property
    def sequence(self):
        return self.model.sequence

    @property
    def fusion(self):
        return self.model.fusion

    @property
    def rule_layer(self):
        return self.model.rule_layer

    @property
    def calibration(self) -> BehaviourCalibration:
        return self.model.calibration

    # ------------------------------------------------------------------ #
    # Sessions
    # ------------------------------------------------------------------ #
    def _new_buffer(self) -> StreamBuffer:
        return StreamBuffer(self.mean_, self.std_, window_size=self.window_size, max_history=self.history_size)

    def session(self, session_id: str = DEFAULT_SESSION) -> _Session:
        with self._sessions_lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                sess = _Session(self._new_buffer())
                self._sessions[session_id] = sess
                while len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session_id)
            return sess

    def reset_history(self, session_id: Optional[str] = DEFAULT_SESSION) -> None:
        """Clear one session's stream history (or every session when None)."""
        with self._sessions_lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id, None)

    def history_info(self, session_id: str = DEFAULT_SESSION) -> dict:
        with self._sessions_lock:
            sess = self._sessions.get(session_id)
        return {"session_id": session_id, "samples": len(sess.buffer) if sess else 0,
                "capacity": self.history_size, "sessions": len(self._sessions)}

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #
    def _check_window(self, window: np.ndarray) -> np.ndarray:
        window = np.asarray(window, dtype=float)
        if window.shape != (self.window_size, self.n_channels):
            raise ValueError(f"window must have shape ({self.window_size}, {self.n_channels}), got {window.shape}")
        return window

    def _context_baseline(self, context: np.ndarray, already_normalized: bool) -> tuple:
        context = np.asarray(context, dtype=float)
        if context.ndim != 2 or context.shape[1] != self.n_channels:
            raise ValueError(f"context must have shape (n, {self.n_channels}), got {context.shape}")
        if already_normalized:
            miss = ~np.isfinite(context)
            z, _ = causal_normalize(np.where(miss, np.nan, context), np.zeros(self.n_channels), np.ones(self.n_channels))
        else:
            miss = missing_mask(context)
            z, _ = causal_normalize(np.where(miss, np.nan, context), self.mean_, self.std_)
        return StreamBuffer.baseline_from(z, miss)

    def window_view(self, window, t_start=None, already_normalized=False, use_history=True,
                    session_id=DEFAULT_SESSION, context=None):
        """Place a window on its session's stream and return its WindowView."""
        window = self._check_window(window)
        baseline = self._context_baseline(context, already_normalized) if context is not None else None
        if use_history:
            sess = self.session(session_id)
            with sess.lock:
                t = sess.buffer.append(window, t_start=t_start, normalized=already_normalized)
                return sess.buffer.view(t, baseline=baseline)
        buf = self._new_buffer()
        t = buf.append(window, t_start=t_start or 0, normalized=already_normalized)
        return buf.view(t, baseline=baseline, replay=False)

    def _record(self, label: str, stat_score: float, view) -> None:
        typical = self.monitor_reference.get("typical_jitter")
        noise_ratio = None
        if typical:
            jit = np.std(np.diff(view.z_rel, axis=0), axis=0)
            noise_ratio = float(np.median(jit / np.maximum(np.asarray(typical), 1e-9)))
        with self._monitor_lock:
            self._n_scored += 1
            self._recent.append({"label": label, "stat": stat_score, "noise_ratio": noise_ratio,
                                 "has_context": view.has_context, "time": time.time()})

    def predict_window(self, window, t_start=None, already_normalized=False, use_history=True,
                       session_id=DEFAULT_SESSION, context=None) -> dict:
        view = self.window_view(window, t_start, already_normalized, use_history, session_id, context)
        out = self.model.predict([view])
        comp = out["components"]
        proba = out["proba"][0]
        label_id = int(np.argmax(proba))
        seq = comp["seq"][0]
        stat, rule = float(comp["stat"][0]), float(comp["rule"][0])
        self._record(LABELS[label_id], stat, view)
        return {
            "label": LABELS[label_id],
            "label_id": label_id,
            "confidence": float(proba[label_id]),
            "probabilities": {LABELS[i]: float(proba[i]) for i in range(3)},
            "t_start": t_start if t_start is not None else view.t_start,
            "has_context": view.has_context,
            "model_version": self.model_version,
            "component_scores": {
                "statistical": stat,
                "rule": rule,
                "sequence_probs": {LABELS[i]: float(seq[i]) for i in range(3)},
                "sequence_backend": self.sequence_backend,
                "heuristic_fusion_label": weighted_fusion(stat, float(1 - seq[0]), rule),
            },
        }

    def diagnose_window(self, window, t_start=None, already_normalized=False, use_history=True,
                        session_id=DEFAULT_SESSION, context=None) -> dict:
        """Full hybrid pipeline with a step-by-step, justified breakdown."""
        window = self._check_window(window)
        view = self.window_view(window, t_start, already_normalized, use_history, session_id, context)
        diag = self.model.diagnose(view)
        if t_start is not None:
            diag["t_start"] = t_start
        diag["raw_window"] = window
        diag["session_id"] = session_id if use_history else None
        diag["model_version"] = self.model_version
        self._record(diag["label"], diag["component_scores"]["statistical"], view)
        return diag

    def predict_batch(self, windows, already_normalized=False, use_history=False,
                      session_id=DEFAULT_SESSION) -> List[dict]:
        return [self.predict_window(w, None, already_normalized, use_history, session_id) for w in windows]

    def ingest(self, samples, session_id: str = DEFAULT_SESSION, t_start: Optional[int] = None,
               diagnose: bool = False, explain: bool = False) -> List[dict]:
        """Append raw samples to a session and score every window they complete."""
        samples = np.asarray(samples, dtype=float)
        if samples.ndim != 2 or samples.shape[1] != self.n_channels:
            raise ValueError(f"samples must have shape (n, {self.n_channels}), got {samples.shape}")
        sess = self.session(session_id)
        views = []
        with sess.lock:
            buf = sess.buffer
            first = buf.append(samples, t_start=t_start)
            if sess.next_window_t is None or sess.next_window_t < buf.t0:
                sess.next_window_t = max(first, buf.t0)
            while sess.next_window_t + self.window_size <= buf.next_t:
                views.append(buf.view(sess.next_window_t))
                sess.next_window_t += self.stride
        results = []
        for v in views:
            if diagnose:
                d = self.model.diagnose(v, explain=explain)
                self._record(d["label"], d["component_scores"]["statistical"], v)
                results.append(d)
            else:
                out = self.model.predict([v])
                lab = int(out["labels"][0])
                self._record(LABELS[lab], float(out["components"]["stat"][0]), v)
                results.append({"t_start": v.t_start, "label": LABELS[lab],
                                "confidence": float(out["proba"][0, lab]),
                                "probabilities": {LABELS[i]: float(out["proba"][0, i]) for i in range(3)},
                                "has_context": v.has_context})
        return results

    def monitor(self) -> dict:
        """Drift statistics over the most recent windows."""
        with self._monitor_lock:
            recent = list(self._recent)
            n_scored = self._n_scored
        ref = self.monitor_reference
        labels = [r["label"] for r in recent]
        normal_stat = np.array([r["stat"] for r in recent if r["label"] == "normal"])
        ratios = np.array([r["noise_ratio"] for r in recent if r["noise_ratio"] is not None and r["label"] == "normal"])
        psi = _psi(normal_stat, ref.get("stat_score_normal", []))
        noise = float(np.median(ratios)) if len(ratios) else None
        alerts = []
        if psi is not None and psi > PSI_ALERT:
            alerts.append(f"statistical-score distribution of normal windows has shifted (PSI {psi:.2f} > {PSI_ALERT})")
        if noise is not None and not (NOISE_RATIO_ALERT[0] <= noise <= NOISE_RATIO_ALERT[1]):
            alerts.append(f"sensor noise level is {noise:.2f}x the training level")
        dist = {lab: (labels.count(lab) / len(labels) if labels else 0.0) for lab in LABELS}
        return {
            "model_version": self.model_version,
            "windows_scored_total": n_scored,
            "recent_windows": len(recent),
            "recent_label_distribution": dist,
            "reference_label_distribution": ref.get("label_distribution"),
            "normal_stat_score_psi": psi,
            "noise_ratio_vs_training": noise,
            "windows_without_context_frac": float(np.mean([not r["has_context"] for r in recent])) if recent else None,
            "drift_alert": bool(alerts),
            "alerts": alerts,
        }


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def diagnosis_to_json(diag: dict) -> dict:
    """JSON-safe copy of a ``Pipeline.diagnose_window`` result (NaN -> null,
    numpy -> builtins, raw input window omitted)."""
    return _to_jsonable({k: v for k, v in diag.items() if k != "raw_window"})


# --------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------- #

Matrix = List[List[Optional[float]]]


class PredictRequest(BaseModel):
    window: Matrix = Field(..., max_length=4096, description="Telemetry window, shape (window_size, n_channels). "
                           "Use null for missing samples (e.g. a sensor dropout).")
    t_start: Optional[int] = Field(default=None, ge=0, description="Start timestep of this window on the session's "
                                   "stream. Overlapping windows are de-duplicated; omit to append after the last sample.")
    already_normalized: bool = Field(default=False, description="Set true if `window` is already z-score normalized "
                                     "with the training scaler.")
    use_history: bool = Field(default=True, description="Append to the session stream and use its history for the "
                              "context baseline and replay detection. False scores the window in isolation.")
    session_id: str = Field(default=DEFAULT_SESSION, pattern=SESSION_ID_PATTERN,
                            description="Stream this window belongs to; each session has its own history.")
    context: Optional[Matrix] = Field(default=None, max_length=MAX_CONTEXT_SAMPLES,
                                      description="Optional raw samples received just before the window, used as its "
                                      "reference baseline when the session has no history yet.")


class BatchRequest(BaseModel):
    windows: List[Matrix] = Field(..., min_length=1, max_length=MAX_BATCH)
    already_normalized: bool = False
    use_history: bool = Field(default=False, description="True appends the windows, in order, to the session stream.")
    session_id: str = Field(default=DEFAULT_SESSION, pattern=SESSION_ID_PATTERN)


class StreamRequest(BaseModel):
    samples: Matrix = Field(..., min_length=1, max_length=MAX_STREAM_SAMPLES)
    t_start: Optional[int] = Field(default=None, ge=0)
    diagnose: bool = Field(default=False, description="Return full diagnoses instead of compact verdicts.")
    explain: bool = Field(default=False, description="With `diagnose`, also attach the explainable-AI report "
                          "(`xai`) to each window. Slower: the pipeline is re-run once per channel.")


class SequenceProbs(BaseModel):
    normal: float
    fault: float
    attack: float


class ComponentScores(BaseModel):
    statistical: float
    rule: float
    sequence_probs: SequenceProbs
    sequence_backend: Optional[str]
    heuristic_fusion_label: str


class PredictResponse(BaseModel):
    label: str
    label_id: int
    confidence: float
    probabilities: SequenceProbs
    t_start: Optional[int]
    has_context: bool
    model_version: Optional[str]
    component_scores: ComponentScores


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    detail: Optional[str] = None


# --------------------------------------------------------------------- #
# App, auth, limits
# --------------------------------------------------------------------- #


class _RateLimiter:
    """Token bucket per client key; capacity = one minute of requests."""

    def __init__(self) -> None:
        self._buckets: Dict[str, list] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, per_minute: int) -> bool:
        if per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, [float(per_minute), now])
            tokens = min(float(per_minute), tokens + (now - last) * per_minute / 60.0)
            if tokens < 1.0:
                self._buckets[key] = [tokens, now]
                return False
            self._buckets[key] = [tokens - 1.0, now]
            if len(self._buckets) > 10000:
                self._buckets.clear()
            return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.pipeline = Pipeline(Path(os.environ.get("TG_ARTIFACTS_DIR", ARTIFACTS_DIR)))
        app.state.load_error = None
        logger.info("Pipeline ready: model_version=%s window_size=%d n_channels=%d",
                    app.state.pipeline.model_version, app.state.pipeline.window_size, app.state.pipeline.n_channels)
    except ArtifactLoadError as exc:
        app.state.pipeline = None
        app.state.load_error = str(exc)
        logger.error("Pipeline failed to load: %s", exc)
    yield


app = FastAPI(title="telemetry-guard", version="2.0", lifespan=lifespan)
_limiter = _RateLimiter()


@app.middleware("http")
async def _limits(request: Request, call_next):
    max_body = _env_int("TG_MAX_BODY_BYTES", 2_000_000)
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > max_body:
        return JSONResponse(status_code=413, content={"detail": f"request body exceeds {max_body} bytes"})
    if request.url.path not in ("/health", "/", "/docs", "/openapi.json"):
        client = request.headers.get("x-api-key") or (request.client.host if request.client else "unknown")
        if not _limiter.allow(client, _env_int("TG_RATE_LIMIT", 600)):
            return JSONResponse(status_code=429, content={"detail": "rate limit exceeded"}, headers={"Retry-After": "1"})
    return await call_next(request)


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("TG_API_KEY")
    if expected and not (x_api_key and hmac.compare_digest(x_api_key, expected)):
        raise HTTPException(status_code=401, detail="missing or invalid X-API-Key header")


def _get_pipeline(app_: FastAPI = app) -> Pipeline:
    pipeline = getattr(app_.state, "pipeline", None)
    if pipeline is None:
        detail = getattr(app_.state, "load_error", None) or "model artifacts not loaded"
        raise HTTPException(status_code=503, detail=detail)
    return pipeline


def _matrix(rows, name: str) -> np.ndarray:
    try:
        arr = np.asarray([[np.nan if v is None else v for v in row] for row in rows], dtype=float)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid {name}: {exc}") from None
    if arr.ndim != 2:
        raise HTTPException(status_code=422, detail=f"{name} must be a 2-D array (rows of equal length)")
    return arr


Auth = Depends(require_api_key)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    pipeline = getattr(app.state, "pipeline", None)
    if pipeline is None:
        return HealthResponse(status="degraded", model_loaded=False, detail=getattr(app.state, "load_error", None))
    if pipeline.warnings:
        return HealthResponse(status="degraded", model_loaded=True, model_version=pipeline.model_version,
                              detail="; ".join(pipeline.warnings))
    return HealthResponse(status="ok", model_loaded=True, model_version=pipeline.model_version)


@app.get("/meta", dependencies=[Auth])
def meta(session_id: str = DEFAULT_SESSION) -> dict:
    pipeline = _get_pipeline()
    info = pipeline.history_info(session_id)
    return {
        "model_version": pipeline.model_version,
        "created_at": pipeline.meta.get("created_at"),
        "window_size": pipeline.window_size,
        "stride": pipeline.stride,
        "n_channels": pipeline.n_channels,
        "channel_cols": pipeline.channel_cols,
        "labels": LABELS,
        "sequence_backend": pipeline.sequence_backend,
        "history_size": info["samples"],
        "history_capacity": info["capacity"],
        "sessions": info["sessions"],
        "limits": {"max_batch": MAX_BATCH, "max_stream_samples": MAX_STREAM_SAMPLES,
                   "max_context_samples": MAX_CONTEXT_SAMPLES},
    }


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


@app.post("/predict", response_model=PredictResponse, dependencies=[Auth])
def predict(request: PredictRequest) -> PredictResponse:
    pipeline = _get_pipeline()
    ctx = _matrix(request.context, "context") if request.context is not None else None
    result = _run(pipeline.predict_window, _matrix(request.window, "window"), t_start=request.t_start,
                  already_normalized=request.already_normalized, use_history=request.use_history,
                  session_id=request.session_id, context=ctx)
    return PredictResponse(**result)


@app.post("/diagnose", dependencies=[Auth])
def diagnose(request: PredictRequest) -> dict:
    """Classify a window and justify the verdict: behaviour findings per
    channel, why it is not the other classes, and every detector's output."""
    pipeline = _get_pipeline()
    ctx = _matrix(request.context, "context") if request.context is not None else None
    diag = _run(pipeline.diagnose_window, _matrix(request.window, "window"), t_start=request.t_start,
                already_normalized=request.already_normalized, use_history=request.use_history,
                session_id=request.session_id, context=ctx)
    return diagnosis_to_json(diag)


def explanation_to_json(diag: dict) -> dict:
    """Compact explainable-AI report for one diagnosis."""
    verdict = diag["verdict"]
    return _to_jsonable({
        "label": diag["label"],
        "confidence": diag["confidence"],
        "probabilities": diag["probabilities"],
        "t_start": diag["t_start"],
        "model_version": diag.get("model_version"),
        "headline": verdict["headline"],
        "summary": verdict["summary"],
        "why_not": verdict["why_not"],
        "behaviour_findings": [
            {k: f[k] for k in ("channel", "category", "behaviour", "title", "evidence", "why", "strength")}
            for f in diag["behaviour"]["findings"]
        ],
        "xai": diag["xai"],
    })


@app.post("/explain", dependencies=[Auth])
def explain(request: PredictRequest) -> dict:
    """Explain why the window was classified as normal / fault / attack:
    the affected sensors (occlusion attribution), their abnormal values and
    timesteps, which detectors drove the fusion model, and a counterfactual."""
    pipeline = _get_pipeline()
    ctx = _matrix(request.context, "context") if request.context is not None else None
    diag = _run(pipeline.diagnose_window, _matrix(request.window, "window"), t_start=request.t_start,
                already_normalized=request.already_normalized, use_history=request.use_history,
                session_id=request.session_id, context=ctx)
    return explanation_to_json(diag)


@app.post("/predict/batch", dependencies=[Auth])
def predict_batch(request: BatchRequest) -> dict:
    pipeline = _get_pipeline()
    windows = [_matrix(w, f"windows[{i}]") for i, w in enumerate(request.windows)]
    results = _run(pipeline.predict_batch, windows, already_normalized=request.already_normalized,
                   use_history=request.use_history, session_id=request.session_id)
    return {"results": _to_jsonable(results), "n": len(results)}


@app.post("/stream/{session_id}", dependencies=[Auth])
def stream(session_id: str, request: StreamRequest) -> dict:
    if not re.match(SESSION_ID_PATTERN, session_id):
        raise HTTPException(status_code=422, detail="invalid session_id")
    pipeline = _get_pipeline()
    results = _run(pipeline.ingest, _matrix(request.samples, "samples"), session_id=session_id,
                   t_start=request.t_start, diagnose=request.diagnose, explain=request.explain)
    if request.diagnose:
        results = [diagnosis_to_json(r) for r in results]
    info = pipeline.history_info(session_id)
    return {"session_id": session_id, "windows": _to_jsonable(results), "buffered_samples": info["samples"]}


@app.post("/sessions/{session_id}/reset", dependencies=[Auth])
def reset_session(session_id: str) -> dict:
    _get_pipeline().reset_history(session_id)
    return {"status": "ok", "session_id": session_id, "history_size": 0}


@app.post("/history/reset", dependencies=[Auth])
def reset_history(session_id: str = DEFAULT_SESSION) -> dict:
    """Clear the replay-detection history of one session (default: "default")."""
    _get_pipeline().reset_history(session_id)
    return {"status": "ok", "session_id": session_id, "history_size": 0}


@app.get("/monitor", dependencies=[Auth])
def monitor() -> dict:
    return _get_pipeline().monitor()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.serve:app", host="0.0.0.0", port=8000, reload=False)
