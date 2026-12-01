# telemetry-guard

telemetry-guard watches a stream of (simulated) satellite telemetry and
classifies every 64-step window as **Normal**, **Fault** (equipment problem) or
**Cyber Attack**, with a calibrated confidence and a plain-language
justification. It combines:

- a **statistical detector** (deviation, spikes, EWMA residuals),
- a **rule layer** (out-of-range values, impossible jumps, replayed telemetry),
- an **LSTM sequence model** (scikit-learn fallback when PyTorch is missing),
- a **behaviour analyser** that looks for concrete per-channel signatures
  (drift, stuck sensor, dropout, noise burst, spoofing, replay, injection),
- a **calibrated fusion classifier** over all of the above. Its label and
  probability are the served verdict.

Every window is judged *relative to the telemetry received just before it*,
in units of each sensor's own noise, so slow orbital/thermal wander is not
mistaken for an anomaly and the model transfers to satellites it has not seen.

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate    macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Train and evaluate

```bash
python -m src.train       # ~1 min on a laptop CPU; writes artifacts/
python -m src.evaluate    # ~1 min; writes artifacts/reports/
```

Training uses four simulated satellite streams (20,000 steps each). See
[Evaluation protocol](#evaluation-protocol) for how leakage is prevented.

To use your own labelled telemetry (`t`, `ch_0..ch_N`, `label` in
normal/fault/attack), pass `--data-csv path.csv` to both commands. The public
NASA SMAP/MSL anomaly benchmark can be converted after you download it:

```bash
python -m src.datasets smap-msl --root path/to/smap_msl --channels P-1 P-2 P-3 --out data/external/smap.csv
```

(SMAP/MSL label anomalies, not attacks, so they map to `fault`.)

## Results

From `artifacts/reports/metrics.json` (model `90acb7d5f051`). All test data is
unseen and later in time than, or from a different satellite than, the training data.

| Test set | What it checks | Accuracy | Macro F1 | Incidents detected | False alarms / 10k normal steps | Calibration error (ECE) |
|---|---|---|---|---|---|---|
| **future** | last 20% of each training stream | **0.989** | **0.985** | 74 / 74 | 0.0 | 0.010 |
| **new_satellite** | unseen satellite (different signal dynamics) | **0.989** | **0.986** | 72 / 72 | 0.0 | 0.017 |
| **shifted_incidents** | unseen satellite *and* weaker / differently-shaped incidents than training | 0.907 | 0.876 | 71 / 71 | 1.5 | 0.047 |

Window metrics exclude *ambiguous* windows (fewer than 25% anomalous steps).
Counting them with the any-step labeling rule, accuracy is 0.951 / 0.954 / 0.862.
Median detection delay is about 17 steps after an incident starts.

Comparison with simpler approaches (macro F1, clean windows):

| Predictor | future | new_satellite | shifted_incidents |
|---|---|---|---|
| Always "normal" | 0.227 | 0.213 | 0.226 |
| Statistical + rule thresholds ("lean" edge config) | 0.540 | 0.464 | 0.396 |
| Behaviour rules alone | 0.847 | 0.842 | 0.772 |
| Sequence model alone | 0.729 | 0.706 | 0.711 |
| **Served fusion verdict** | **0.985** | **0.986** | **0.876** |

Latency per window, as a live receiver (append samples, search 20k samples of
history for replays, run every detector, build the explanation): **~22 ms** on one
CPU core; the lean statistical + rule path is **~0.8 ms**.

Plots in `artifacts/reports/`: `confusion_matrix.png`, `metrics_bar_chart.png`,
`reliability.png` (calibration), `model_comparison.png`, and timelapse GIFs.

### What changed from the first version, and why the old 78% was wrong

The first version reported 78% accuracy from a random split of *overlapping*
windows (75% overlap), so most of every test window was also in training. The
scaler was also fit on test rows. Re-tested on a time-ordered split, that model
scored **0.216**, worse than always answering "normal" (0.448): it had learned
the baseline level of one stretch of the stream, not what anomalies look like.
The fixes:

| Issue | Fix |
|---|---|
| Overlapping windows split at random | Chronological split per stream with a one-window gap ([preprocess.py](src/preprocess.py) `chronological_split`) |
| Scaler fit on test rows | Scaler and behaviour thresholds fit on training rows only |
| Fixed global baseline | Windows are relative to the median of the preceding 256 samples ([stream.py](src/stream.py)) |
| z-scores mix signal swing with sensor noise | Model units = 15x each channel's robust sensor noise (`fit_stream_scaler`) |
| Fusion trained on in-sample (overconfident) predictions | Fusion trained on out-of-fold, time-blocked predictions with a purge gap ([train.py](src/train.py)) |
| Served verdict (behaviour override) never evaluated | One code path, [hybrid.py](src/hybrid.py), is trained, evaluated and served; behaviour evidence is a fusion *input* and the explanation |
| Replay check compared whole windows only | Every 8-sample chunk of every channel is searched against all earlier history; 0 false alarms on healthy data |
| Noisy window labels | Ambiguous windows excluded from training; event-level metrics added |
| Dropouts interpolated away | Causal forward-fill plus a missing-sample mask fed to the models |
| Thresholds copied from the simulator | Thresholds calibrated per channel on normal training data; shifted-incident test set added |
| Made-up confidence formulas | Isotonic-calibrated fusion probabilities, with ECE and Brier reported |

## Run the API

```bash
uvicorn src.serve:app --reload        # docs at http://127.0.0.1:8000/docs
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness, model loaded, model version (no auth) |
| `GET /meta` | window geometry, labels, model version, limits |
| `POST /predict` | classify one window |
| `POST /diagnose` | classify and justify: per-channel evidence, why not the other classes, every detector's output |
| `POST /predict/batch` | up to 256 windows |
| `POST /stream/{session_id}` | push raw samples; returns a verdict for every completed window |
| `POST /sessions/{id}/reset` | clear one stream's history (`/history/reset` is kept for compatibility) |
| `GET /monitor` | drift check: score distribution (PSI) and sensor-noise level vs training |

Each request belongs to a `session_id` (default `"default"`) with its own stream
history, used for the context baseline and replay search. Clients don't share or
race on one buffer. Send `t_start` to place overlapping windows on the timeline,
`null` for missing samples, and optionally `context` (samples received just
before the window) when a session has no history yet.

Configuration (environment variables): `TG_API_KEY` (require `X-API-Key`),
`TG_RATE_LIMIT` (requests/min per client, default 600), `TG_MAX_BODY_BYTES`
(default 2 MB), `TG_MAX_SESSIONS` (default 256), `TG_ARTIFACTS_DIR`. A missing
`scaler.json` is a hard error unless `TG_ALLOW_REFERENCE_SCALER=1` (development
only; `/health` then reports `degraded`).

### Docker

```bash
docker build -t telemetry-guard .
docker run -p 8000:8000 -e TG_API_KEY=change-me telemetry-guard
```

The image installs CPU-only PyTorch, includes the trained artifacts, and runs as
a non-root user.

## Run the dashboard

```bash
streamlit run dashboard/app.py
```

- **Request console:** one button per behaviour plus a *Mystery* button; each
  window is sent with the healthy telemetry that preceded it to `POST /diagnose`
  (or in-process if the API is down), and the response explains the verdict.
- **Time-lapse:** watch every detector react as a scripted pass slides by.
- **Continuous stream:** a simulated stream with live fault/attack injection.
- **Parameter playground:** find where a signal tips from normal to fault to attack.

## Tests and linting

```bash
pytest          # 109 tests: units, stream parity, API, train+evaluate, dashboard smoke test
ruff check .
```

CI (`.github/workflows/ci.yml`) runs lint and tests, then builds the Docker
image and checks `/health`.

## Evaluation protocol

1. Each stream is split in time: first 80% train, one-window gap, last 20% test.
2. Scaler, sensor-noise units and behaviour thresholds are fit on training rows
   (for a new satellite, on its first 25% "commissioning" period).
3. Windows with 0 < anomalous fraction < 25% are excluded from training and from
   the headline window metrics.
4. The fusion classifier is fit on out-of-fold detector outputs (3 time blocks
   per stream, one-window purge), then probability-calibrated.
5. Reported: window metrics for the served verdict and four baselines; event
   metrics (detection, delay, type, false-alarm episodes); calibration.

## Project structure

```
src/
  simulate.py     simulated telemetry with fault/attack incidents (+ shifted variants)
  preprocess.py   LABELS, scalers, chronological split, label-quality helpers, causal normalization
  stream.py       receiver state: context baseline, missing mask, chunk replay search
  behaviour.py    per-channel signatures, calibrated thresholds, fusion features, verdict text
  hybrid.py       HybridModel: the single scoring path used by train/evaluate/serve
  models/         statistical.py, rule_layer.py, sequence.py (LSTM), fusion.py (calibrated)
  train.py        multi-stream, leakage-free training -> versioned artifacts
  evaluate.py     test sets, baselines, event metrics, calibration, plots
  serve.py        FastAPI service + Pipeline (sessions, auth, limits, drift monitor)
  datasets.py     CSV loader and NASA SMAP/MSL converter
  timelapse.py    scripted scenarios and GIF rendering
dashboard/        Streamlit app
tests/            pytest suite
artifacts/        trained models, scaler, calibration, meta.json (model_version), reports/
```

## Limitations

- **Still simulated.** Every number above is on simulated telemetry. The
  shifted-incident test shows the dependence: on weaker or differently-shaped
  incidents, accuracy drops to 0.91 and weak spoofing is often typed as a fault
  (43% correct type), even though every incident is still detected. Validate on
  real data (`--data-csv`) before trusting the numbers.
- **SMAP/MSL has no attack labels.** Real data can test fault detection and
  false alarms, not attack typing.
- **Replay search needs exact copies.** A replay that is re-quantized or
  perturbed by more than ~6% of the sensor noise (RMS) will not match; replays shorter
  than one 8-sample chunk are missed.
- **Long incidents poison the baseline.** The context baseline is the median of
  the previous 256 samples, so an incident lasting more than ~128 steps
  gradually becomes "the new normal".
- **Drift monitoring is basic:** PSI on statistical scores and the
  sensor-noise ratio, in memory, reset on restart.
