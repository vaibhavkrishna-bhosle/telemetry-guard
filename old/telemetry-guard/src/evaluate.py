"""Evaluation entry point.

Measures the *served* pipeline (``HybridModel`` -- the same code ``serve.py``
runs) on data it never saw, and compares it with simpler baselines.

Test sets
---------
future            last ``test_size`` of every training stream (after the
                  one-window gap). The receiver has seen the earlier part of
                  the stream, exactly as in deployment.
new_satellite     a simulated stream with an unseen seed (different channel
                  dynamics). Its first 25% acts as a commissioning period: the
                  scaler and behaviour thresholds are fitted on its normal rows
                  there, and only later windows are scored.
shifted_incidents like new_satellite, but faults/attacks are weaker or shaped
                  differently from training (``simulate.SHIFTED_PATTERN_PARAMS``)
                  -- measures dependence on the simulator's exact settings.
With ``--data-csv`` only the ``future`` split of that file is evaluated.

Reported per test set
---------------------
* window metrics on "clean" windows (ambiguous ones excluded) and on all
  windows (safety-first labeling), for: majority class, lean stat+rule
  thresholds, behaviour rules alone, sequence model alone, and the served
  fusion verdict;
* calibration of the served confidence (ECE, multi-class Brier score);
* event-level detection: share of incidents caught, detection delay,
  correct type, false-alarm events per 10k normal steps.

Writes ``artifacts/reports/metrics.json`` plus confusion-matrix, per-class,
reliability and model-comparison plots.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support  # noqa: E402

from src import simulate  # noqa: E402
from src.behaviour import BehaviourCalibration  # noqa: E402
from src.hybrid import HybridModel  # noqa: E402
from src.preprocess import LABELS, ambiguous_window_mask, chronological_split, fit_stream_scaler  # noqa: E402
from src.stream import StreamBuffer  # noqa: E402
from src.train import (  # noqa: E402
    _CALIBRATION_FILENAME,
    _FUSION_FILENAME,
    _META_FILENAME,
    _SEQ_FILENAME,
    _STAT_FILENAME,
    MIN_ANOMALY_FRAC,
    fit_calibration,
    load_stream,
    prepare_windows,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("telemetry_guard.evaluate")

PROJECT_ROOT = _PROJECT_ROOT
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = ARTIFACTS_DIR / "reports"

NEW_SATELLITE_SEED = 9001
SHIFTED_SEED = 9002
COMMISSIONING_FRAC = 0.25
PREDICTORS = ["majority", "lean_stat_rule", "behaviour_rules", "sequence_only", "fusion"]


def load_model(artifacts_dir: Path = ARTIFACTS_DIR):
    path = artifacts_dir / _META_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.train` first.")
    meta = json.loads(path.read_text(encoding="utf-8"))
    model = HybridModel(
        meta["channel_cols"],
        statistical=joblib.load(artifacts_dir / _STAT_FILENAME),
        sequence=joblib.load(artifacts_dir / _SEQ_FILENAME),
        fusion=joblib.load(artifacts_dir / _FUSION_FILENAME),
        calibration=BehaviourCalibration.from_dict(
            json.loads((artifacts_dir / _CALIBRATION_FILENAME).read_text(encoding="utf-8"))
        ),
    )
    return model, meta


# --------------------------------------------------------------------------- #
# Metrics helpers
# --------------------------------------------------------------------------- #


def window_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(len(LABELS)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    anomalous_true, anomalous_pred = y_true != 0, y_pred != 0
    detected = int((anomalous_true & anomalous_pred).sum())
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "macro_precision": float(pm),
        "macro_recall": float(rm),
        "macro_f1": float(fm),
        "anomaly_detection_recall": float(detected / max(anomalous_true.sum(), 1)),
        "false_alarm_rate": float((anomalous_pred & ~anomalous_true).sum() / max((~anomalous_true).sum(), 1)),
        "per_class": {
            LABELS[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def calibration_metrics(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> dict:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    ece, table = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            table.append({"bin": [float(edges[b]), float(edges[b + 1])], "n": int(m.sum()),
                          "mean_confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    onehot = np.eye(3)[y_true]
    return {
        "ece": float(ece),
        "brier": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        "mean_confidence": float(conf.mean()) if len(conf) else 0.0,
        "reliability": table,
    }


def _segments(df: pd.DataFrame) -> List[dict]:
    if df.attrs.get("segments"):
        return list(df.attrs["segments"])
    labels = df["label"].to_numpy()
    segs, start = [], None
    for i in range(len(labels) + 1):
        cur = labels[i] if i < len(labels) else "normal"
        prev = labels[i - 1] if i > 0 else "normal"
        if cur != prev:
            if prev != "normal":
                segs.append({"start": start, "end": i, "label": prev, "pattern": prev})
            start = i
    return segs


def event_metrics(segments: List[dict], t_index: np.ndarray, pred: np.ndarray, window_size: int,
                  t_lo: int, t_hi: int) -> dict:
    """Incident-level view: was each incident flagged, how fast, as what; and
    how many alarm episodes fired on healthy telemetry."""
    ends = t_index + window_size
    segs = [s for s in segments if s["start"] >= t_lo and s["end"] <= t_hi]
    rows = []
    for s in segs:
        overlap = np.minimum(ends, s["end"]) - np.maximum(t_index, s["start"])
        cand = np.where((overlap >= min(8, s["end"] - s["start"])) & (pred != 0))[0]
        detected = len(cand) > 0
        first = cand[np.argmin(ends[cand])] if detected else None
        rows.append({
            "label": s["label"], "pattern": s["pattern"], "length": s["end"] - s["start"],
            "detected": detected,
            "delay": float(max(0, ends[first] - s["start"])) if detected else None,
            "type_correct": bool(detected and LABELS[int(pred[first])] == s["label"]),
        })
    # false alarm episodes: runs of anomalous predictions on windows that touch no incident
    touches = np.zeros(len(t_index), dtype=bool)
    for s in segments:
        touches |= (t_index < s["end"]) & (ends > s["start"])
    fa = (pred != 0) & ~touches
    episodes = int(np.sum(fa[1:] & ~fa[:-1]) + (fa[0] if len(fa) else 0))
    normal_steps = max(1, int((~touches).sum()) * int(np.median(np.diff(t_index))) if len(t_index) > 1 else 1)

    def summarize(rs):
        det = [r for r in rs if r["detected"]]
        return {
            "n_incidents": len(rs),
            "detected_frac": float(len(det) / len(rs)) if rs else None,
            "type_correct_frac": float(np.mean([r["type_correct"] for r in rs])) if rs else None,
            "median_delay_steps": float(np.median([r["delay"] for r in det])) if det else None,
        }

    out = {"all": summarize(rows)}
    for key in sorted({r["pattern"] for r in rows}):
        out[key] = summarize([r for r in rows if r["pattern"] == key])
    out["false_alarm_episodes"] = episodes
    out["false_alarms_per_10k_normal_steps"] = float(episodes / normal_steps * 10000)
    return out


# --------------------------------------------------------------------------- #
# Test-set construction and scoring
# --------------------------------------------------------------------------- #


def _commissioned(df: pd.DataFrame, channel_cols: List[str], window_size: int, stride: int) -> dict:
    """Fit scaler + behaviour calibration on the first COMMISSIONING_FRAC of a
    new stream (normal rows), and return the windows after it."""
    cut = int(len(df) * COMMISSIONING_FRAC)
    _, mean, std = fit_stream_scaler(df.iloc[:cut], channel_cols)
    comm = prepare_windows(df.iloc[:cut], channel_cols, mean, std, window_size, stride)
    cal = fit_calibration(comm["views"], comm["y"])
    prep = prepare_windows(df, channel_cols, mean, std, window_size, stride, min_t=cut + window_size)
    return {"prep": prep, "calibration": cal, "t_lo": cut + window_size, "t_hi": len(df), "df": df}


def build_test_sets(model: HybridModel, meta: dict, data_csv: Optional[str] = None,
                    include_shifted: bool = True) -> Dict[str, List[dict]]:
    w, stride, test_size = meta["window_size"], meta["stride"], meta["test_size"]
    cols = meta["channel_cols"]
    sets: Dict[str, List[dict]] = {"future": []}
    seeds = [None] if data_csv else meta.get("stream_seeds", [meta["seed"]])
    for s in seeds:
        df = load_stream(s, meta["n_steps"], meta["n_channels"], meta["fault_ratio"], meta["attack_ratio"], data_csv)
        train_df, _ = chronological_split(df, test_frac=test_size, gap=w)
        cut = len(train_df) + w
        _, mean, std = fit_stream_scaler(train_df, cols)
        train_prep = prepare_windows(train_df, cols, mean, std, w, stride)
        cal = fit_calibration(train_prep["views"], train_prep["y"])
        prep = prepare_windows(df, cols, mean, std, w, stride, min_t=cut)
        sets["future"].append({"prep": prep, "calibration": cal, "t_lo": cut, "t_hi": len(df), "df": df})
    if not data_csv:
        df = load_stream(NEW_SATELLITE_SEED, meta["n_steps"], meta["n_channels"], meta["fault_ratio"], meta["attack_ratio"])
        sets["new_satellite"] = [_commissioned(df, cols, w, stride)]
        if include_shifted:
            df = load_stream(SHIFTED_SEED, meta["n_steps"], meta["n_channels"], meta["fault_ratio"],
                             meta["attack_ratio"], pattern_params=simulate.SHIFTED_PATTERN_PARAMS)
            sets["shifted_incidents"] = [_commissioned(df, cols, w, stride)]
    return sets


def lean_predict(stat: np.ndarray, rule: np.ndarray) -> np.ndarray:
    """Cheap edge configuration: thresholds on statistical + rule scores only."""
    out = np.zeros(len(stat), dtype=int)
    out[stat > 0.5] = LABELS.index("fault")
    out[rule > 0.3] = LABELS.index("attack")
    return out


def score_streams(model: HybridModel, streams: List[dict], window_size: int) -> dict:
    ys, fracs, preds, probas, events = [], [], {k: [] for k in PREDICTORS}, [], []
    majority = 0
    for st in streams:
        prep = st["prep"]
        model.calibration = st["calibration"]
        out = model.predict(prep["views"])
        comp = out["components"]
        p = {
            "majority": np.full(len(prep["y"]), majority),
            "lean_stat_rule": lean_predict(comp["stat"], comp["rule"]),
            "behaviour_rules": np.array([LABELS.index(b["label"]) for b in comp["behaviour"]]),
            "sequence_only": comp["seq"].argmax(axis=1),
            "fusion": out["labels"],
        }
        for k in PREDICTORS:
            preds[k].append(p[k])
        ys.append(prep["y"])
        fracs.append(prep["frac"])
        probas.append(out["proba"])
        events.append((st, prep["t_index"], out["labels"]))
    y = np.concatenate(ys)
    frac = np.concatenate(fracs)
    proba = np.concatenate(probas)
    clean = ~ambiguous_window_mask(frac, MIN_ANOMALY_FRAC)
    result = {"windows": {}, "windows_all": {}, "class_counts_clean": {LABELS[i]: int((y[clean] == i).sum()) for i in range(3)}}
    for k in PREDICTORS:
        yp = np.concatenate(preds[k])
        result["windows"][k] = window_metrics(y[clean], yp[clean])
        result["windows_all"][k] = window_metrics(y, yp)
    result["calibration"] = calibration_metrics(y[clean], proba[clean])
    # event metrics pooled over streams
    ev_parts = [event_metrics(_segments(st["df"]), t, pr, window_size, st["t_lo"], st["t_hi"]) for st, t, pr in events]
    result["events"] = _pool_events(ev_parts)
    result["_y"], result["_proba"], result["_fusion_pred"], result["_clean"] = y, proba, np.concatenate(preds["fusion"]), clean
    return result


def _weighted(items: List[dict], field: str, n: int) -> Optional[float]:
    if not n:
        return None
    return sum(i[field] * i["n_incidents"] for i in items if i[field] is not None) / n


def _pool_events(parts: List[dict]) -> dict:
    if len(parts) == 1:
        return parts[0]
    keys = {k for p in parts for k in p if isinstance(p[k], dict)}
    out = {}
    for k in sorted(keys):
        items = [p[k] for p in parts if k in p and p[k]["n_incidents"]]
        n = sum(i["n_incidents"] for i in items)
        delays = [i["median_delay_steps"] for i in items if i["median_delay_steps"] is not None]
        out[k] = {"n_incidents": n, "detected_frac": _weighted(items, "detected_frac", n),
                  "type_correct_frac": _weighted(items, "type_correct_frac", n),
                  "median_delay_steps": float(np.median(delays)) if delays else None}
    out["false_alarm_episodes"] = int(sum(p["false_alarm_episodes"] for p in parts))
    out["false_alarms_per_10k_normal_steps"] = float(np.mean([p["false_alarms_per_10k_normal_steps"] for p in parts]))
    return out


def measure_latency(model: HybridModel, meta: dict, n_windows: int = 200) -> dict:
    """Wall time per window as a live receiver sees it: append the new
    samples, build the window view (incl. replay search over 20k samples of
    history), run all detectors and the fusion classifier."""
    w, stride, cols = meta["window_size"], meta["stride"], meta["channel_cols"]
    df = simulate.generate_telemetry(n_steps=20000 + n_windows * stride + w, seed=777)
    raw = df[cols].to_numpy(dtype=float)
    _, mean, std = fit_stream_scaler(df.iloc[:20000], cols)
    buf = StreamBuffer(mean, std, window_size=w)
    buf.append(raw[:20000], t_start=0)
    starts = [20000 + i * stride for i in range(n_windows)]
    t0 = time.perf_counter()
    for s in starts:
        buf.append(raw[s:s + w], t_start=s)
        model.diagnose(buf.view(s))
    full = (time.perf_counter() - t0) / n_windows * 1000
    t1 = time.perf_counter()
    for s in starts:
        v = buf.view(s, replay=False)
        model.statistical.score(v.z_rel[None])
        model.rule_layer.score(v.z_rel[None], cols)
    lean = (time.perf_counter() - t1) / n_windows * 1000
    return {"full_pipeline_with_explanation": full, "lean_stat_rule_only": lean,
            "note": "single-window calls on one CPU core, replay search over 20k samples of history"}


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #


def _plot_confusion(cm: np.ndarray, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _plot_per_class(m: dict, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(3)
    for k, (key, color) in enumerate([("precision", "#4C72B0"), ("recall", "#55A868"), ("f1", "#C44E52")]):
        vals = [m["per_class"][lab][key] for lab in LABELS]
        ax.bar(x + (k - 1) * 0.25, vals, 0.25, label=key, color=color)
    ax.axhline(m["accuracy"], color="black", ls="--", lw=1, label=f"accuracy {m['accuracy']:.3f}")
    ax.set_xticks(x, LABELS)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _plot_reliability(cal: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="perfect calibration")
    xs = [b["mean_confidence"] for b in cal["reliability"]]
    ys = [b["accuracy"] for b in cal["reliability"]]
    ax.plot(xs, ys, marker="o", color="#4C72B0", label=f"fusion (ECE {cal['ece']:.3f})")
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Reliability of served confidence (future split)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _plot_comparison(results: dict, out: Path) -> None:
    sets = list(results)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(PREDICTORS)
    colors = ["#cbd5e1", "#94a3b8", "#f59e0b", "#6366f1", "#dc2626"]
    for k, (pred, color) in enumerate(zip(PREDICTORS, colors)):
        vals = [results[s]["windows"][pred]["macro_f1"] for s in sets]
        ax.bar(np.arange(len(sets)) + (k - (len(PREDICTORS) - 1) / 2) * width, vals, width, label=pred, color=color)
    ax.set_xticks(range(len(sets)), sets)
    ax.set_ylabel("Macro F1 (clean windows)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title("Served fusion verdict vs baselines on unseen data", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main(artifacts_dir: Path = ARTIFACTS_DIR, data_csv: Optional[str] = None, include_shifted: bool = True,
         latency: bool = True) -> dict:
    artifacts_dir = Path(artifacts_dir)
    reports_dir = artifacts_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    model, meta = load_model(artifacts_dir)
    served_calibration = model.calibration
    logger.info("Evaluating model_version=%s", meta.get("model_version"))

    if data_csv is None and meta.get("data_source") not in (None, "simulated"):
        data_csv = meta["data_source"]
    sets = build_test_sets(model, meta, data_csv, include_shifted=include_shifted)
    results = {}
    for name, streams in sets.items():
        logger.info("Scoring test set %s (%d stream(s))", name, len(streams))
        results[name] = score_streams(model, streams, meta["window_size"])
        f = results[name]["windows"]["fusion"]
        logger.info("  %s fusion: acc=%.3f macro_f1=%.3f  (majority acc=%.3f)", name, f["accuracy"], f["macro_f1"],
                    results[name]["windows"]["majority"]["accuracy"])
    model.calibration = served_calibration

    head = results["future"]
    _plot_confusion(np.array(head["windows"]["fusion"]["confusion_matrix"]),
                    "Served verdict, future split (clean windows)", reports_dir / "confusion_matrix.png")
    _plot_per_class(head["windows"]["fusion"], "Served verdict per class, future split", reports_dir / "metrics_bar_chart.png")
    _plot_reliability(head["calibration"], reports_dir / "reliability.png")
    _plot_comparison(results, reports_dir / "model_comparison.png")

    for r in results.values():
        for k in [k for k in r if k.startswith("_")]:
            r.pop(k)
    hw = head["windows"]["fusion"]
    metrics = {
        "model_version": meta.get("model_version"),
        "protocol": {
            "split": meta.get("split"),
            "window_size": meta["window_size"],
            "stride": meta["stride"],
            "test_size": meta["test_size"],
            "ambiguous_window_rule": f"0 < anomalous fraction < {MIN_ANOMALY_FRAC} excluded from 'windows' metrics; "
                                     "'windows_all' keeps them with the any-step labeling rule",
            "test_sets": list(results),
        },
        "sequence_backend": meta.get("sequence_backend"),
        # Headline numbers = served verdict on the future split, clean windows.
        "accuracy": hw["accuracy"],
        "macro_f1": hw["macro_f1"],
        "per_class": hw["per_class"],
        "confusion_matrix": hw["confusion_matrix"],
        "confusion_matrix_labels": LABELS,
        "mean_confidence": head["calibration"]["mean_confidence"],
        "test_sets": results,
    }
    if latency:
        metrics["latency_ms_per_window"] = measure_latency(model, meta)
    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Wrote %s", reports_dir / "metrics.json")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the trained telemetry-guard pipeline.")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--data-csv", type=str, default=None)
    parser.add_argument("--no-shifted", action="store_true", help="skip the shifted-incident robustness set")
    args = parser.parse_args()
    main(artifacts_dir=args.artifacts_dir, data_csv=args.data_csv, include_shifted=not args.no_shifted)
