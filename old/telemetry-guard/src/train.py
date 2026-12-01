"""Training entry point.

Pipeline: simulate (or load) telemetry streams -> chronological split ->
fit scaler + behaviour calibration on the *training* part of each stream ->
stream the data through the receiver (``src/stream.py``) -> fit the
statistical detector and sequence model -> fit the calibrated fusion
classifier on *out-of-fold* detector outputs -> persist versioned artifacts.

Leakage controls (see README "Evaluation protocol"):
  * Each stream is split in time (train = first 80%, test = last 20%) with a
    one-window gap, so no sample appears on both sides. Windows overlap
    75%, so the old random window-level split leaked most of every test
    window into training.
  * Scaler and behaviour-calibration statistics come from training rows only.
  * Ambiguous windows (some, but < 25%, anomalous steps) are excluded from
    training.
  * The fusion classifier is trained on out-of-fold statistical/sequence
    outputs (time-blocked folds with a purge gap); in-sample outputs are
    overconfident.

Artifacts written to ``artifacts/``:
  statistical_detector.joblib, sequence_model.joblib, fusion_classifier.joblib
  scaler.json                 -- primary stream's training scaler (served)
  behaviour_calibration.json  -- primary stream's behaviour thresholds (served)
  monitor_reference.json      -- reference distributions for drift monitoring
  meta.json                   -- run config, model_version, data hash, versions

``data/telemetry_raw.csv`` caches the primary simulated stream.

Usage:
  python -m src.train                       # simulated streams (default)
  python -m src.train --data-csv my.csv     # your own labelled telemetry
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import simulate  # noqa: E402
from src.behaviour import BehaviourCalibration  # noqa: E402
from src.hybrid import FUSION_FEATURE_NAMES, HybridModel, sequence_input  # noqa: E402
from src.models.fusion import FusionClassifier  # noqa: E402
from src.models.sequence import SequenceModel  # noqa: E402
from src.models.statistical import StatisticalDetector  # noqa: E402
from src.preprocess import (  # noqa: E402
    LABELS,
    ambiguous_window_mask,
    chronological_split,
    fit_channel_scaler,
    fit_stream_scaler,
    make_windows,
    window_anomaly_fraction,
)
from src.stream import CONTEXT_LEN, stream_views  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("telemetry_guard.train")

PROJECT_ROOT = _PROJECT_ROOT
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"

_STAT_FILENAME = "statistical_detector.joblib"
_SEQ_FILENAME = "sequence_model.joblib"
_FUSION_FILENAME = "fusion_classifier.joblib"
_META_FILENAME = "meta.json"
_SCALER_FILENAME = "scaler.json"
_CALIBRATION_FILENAME = "behaviour_calibration.json"
_MONITOR_FILENAME = "monitor_reference.json"

DEFAULT_STREAM_SEEDS = [42, 1042, 2042, 3042]
MIN_ANOMALY_FRAC = 0.25
N_OOF_FOLDS = 3


# --------------------------------------------------------------------------- #
# Stream preparation (shared with evaluate.py)
# --------------------------------------------------------------------------- #


def load_stream(
    seed: Optional[int] = None,
    n_steps: int = 20000,
    n_channels: int = 6,
    fault_ratio: float = 0.15,
    attack_ratio: float = 0.15,
    data_csv: Optional[str] = None,
    pattern_params: Optional[dict] = None,
) -> pd.DataFrame:
    if data_csv is not None:
        from src.datasets import load_telemetry_csv

        return load_telemetry_csv(data_csv)
    return simulate.generate_telemetry(
        n_steps=n_steps, n_channels=n_channels, fault_ratio=fault_ratio,
        attack_ratio=attack_ratio, seed=seed, pattern_params=pattern_params,
    )


def prepare_windows(
    df: pd.DataFrame,
    channel_cols: List[str],
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    window_size: int,
    stride: int,
    min_t: int = 0,
) -> dict:
    """Stream ``df`` through a receiver and return windows starting >= min_t."""
    views = stream_views(df[channel_cols].to_numpy(dtype=float), scaler_mean, scaler_std,
                         window_size=window_size, stride=stride)
    _, y, t_index = make_windows(df, channel_cols, window_size=window_size, stride=stride)
    frac = window_anomaly_fraction(df, window_size=window_size, stride=stride)
    keep = np.asarray(t_index) >= min_t
    return {
        "views": [v for v, k in zip(views, keep) if k],
        "y": y[keep],
        "frac": frac[keep],
        "t_index": np.asarray(t_index)[keep],
    }


def fit_calibration(views, y) -> BehaviourCalibration:
    normal = [v.z_rel for v, lab in zip(views, y) if lab == 0]
    if not normal:
        raise RuntimeError("no normal windows available to calibrate behaviour thresholds")
    return BehaviourCalibration.fit(np.stack(normal))


def _time_block_folds(stream_ids: np.ndarray, t_index: np.ndarray, n_folds: int, purge: int):
    """Yield (fit_idx, holdout_idx): fold k holds out the k-th time block of
    every stream; fit windows within ``purge`` steps of a held-out block are
    dropped so no sample is shared."""
    n = len(t_index)
    block = np.zeros(n, dtype=int)
    for sid in np.unique(stream_ids):
        m = stream_ids == sid
        lo, hi = t_index[m].min(), t_index[m].max() + 1
        edges = np.linspace(lo, hi, n_folds + 1)
        block[m] = np.clip(np.searchsorted(edges, t_index[m], side="right") - 1, 0, n_folds - 1)
    for k in range(n_folds):
        hold = np.where(block == k)[0]
        fit_mask = block != k
        for sid in np.unique(stream_ids[hold]):
            hm = hold[stream_ids[hold] == sid]
            lo, hi = t_index[hm].min(), t_index[hm].max()
            near = (stream_ids == sid) & (t_index > lo - purge) & (t_index < hi + purge)
            fit_mask &= ~near
        yield np.where(fit_mask)[0], hold


def _data_hash(frames: List[pd.DataFrame]) -> str:
    h = hashlib.sha256()
    for df in frames:
        h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def _library_versions() -> Dict[str, str]:
    import sklearn

    out = {"python": platform.python_version(), "numpy": np.__version__,
           "pandas": pd.__version__, "scikit-learn": sklearn.__version__}
    try:
        import torch

        out["torch"] = torch.__version__
    except ImportError:
        pass
    return out


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #


def main(
    n_steps: int = 20000,
    n_channels: int = 6,
    fault_ratio: float = 0.15,
    attack_ratio: float = 0.15,
    seed: int = 42,
    window_size: int = 64,
    stride: int = 16,
    test_size: float = 0.2,
    stream_seeds: Optional[List[int]] = None,
    data_csv: Optional[str] = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    data_dir: Path = DATA_DIR,
) -> dict:
    artifacts_dir = Path(artifacts_dir)
    data_dir = Path(data_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if data_csv is not None:
        stream_seeds = [None]
    elif stream_seeds is None:
        stream_seeds = [seed] + [s for s in DEFAULT_STREAM_SEEDS if s != seed][:3]

    all_views, all_y, all_t, all_sid = [], [], [], []
    calibrations, scalers, frames = [], [], []
    channel_cols: List[str] = []
    for sid, s in enumerate(stream_seeds):
        df = load_stream(s, n_steps, n_channels, fault_ratio, attack_ratio, data_csv)
        frames.append(df)
        channel_cols = [c for c in df.columns if c.startswith("ch_")]
        if sid == 0 and data_csv is None:
            df.to_csv(data_dir / "telemetry_raw.csv", index=False)
        train_df, _ = chronological_split(df, test_frac=test_size, gap=window_size)
        _, mean, std = fit_stream_scaler(train_df, channel_cols)
        prep = prepare_windows(train_df, channel_cols, mean, std, window_size, stride)
        amb = ambiguous_window_mask(prep["frac"], MIN_ANOMALY_FRAC)
        cal = fit_calibration(prep["views"], prep["y"])
        keep = ~amb
        logger.info(
            "stream %d (seed=%s): %d train windows, %d ambiguous excluded, labels %s",
            sid, s, len(prep["y"]), int(amb.sum()),
            {LABELS[i]: int((prep["y"][keep] == i).sum()) for i in range(3)},
        )
        all_views += [v for v, k in zip(prep["views"], keep) if k]
        all_y.append(prep["y"][keep])
        all_t.append(prep["t_index"][keep])
        all_sid.append(np.full(int(keep.sum()), sid))
        calibrations.append(cal)
        scalers.append((mean, std, fit_channel_scaler(train_df, channel_cols)[2]))

    y = np.concatenate(all_y)
    t_index = np.concatenate(all_t)
    sids = np.concatenate(all_sid)
    if len(np.unique(y)) < 2:
        raise RuntimeError("training data has a single class; cannot train a classifier")

    model = HybridModel(channel_cols)
    # Behaviour scan per stream with that stream's own calibration.
    behaviours = []
    for sid, cal in enumerate(calibrations):
        model.calibration = cal
        idx = np.where(sids == sid)[0]
        behaviours += model.behaviours([all_views[i] for i in idx])
    extra = HybridModel.extra_features(all_views, behaviours)
    X_rel = np.stack([v.z_rel for v in all_views])
    X_seq = sequence_input(all_views)
    replay = np.array([v.replay_frac for v in all_views])
    rule_scores = model.rule_layer.score(X_rel, channel_cols, replay_scores=replay)

    # ---- out-of-fold statistical + sequence outputs for the fusion layer ----
    oof_stat = np.zeros(len(y))
    oof_seq = np.zeros((len(y), 3))
    covered = np.zeros(len(y), dtype=bool)
    for k, (fit_idx, hold_idx) in enumerate(_time_block_folds(sids, t_index, N_OOF_FOLDS, window_size)):
        normal_fit = fit_idx[y[fit_idx] == 0]
        logger.info("OOF fold %d/%d: fit on %d windows, predict %d", k + 1, N_OOF_FOLDS, len(fit_idx), len(hold_idx))
        sd = StatisticalDetector().fit(X_rel[normal_fit])
        sm = SequenceModel().fit(X_seq[fit_idx], y[fit_idx])
        oof_stat[hold_idx] = sd.score(X_rel[hold_idx])
        oof_seq[hold_idx] = sm.predict_proba(X_seq[hold_idx])
        covered[hold_idx] = True

    logger.info("Fitting final statistical detector and sequence model on all %d windows", len(y))
    model.statistical = StatisticalDetector().fit(X_rel[y == 0])
    model.sequence = SequenceModel().fit(X_seq, y)

    logger.info("Fitting calibrated fusion classifier on %d out-of-fold rows", int(covered.sum()))
    order = np.lexsort((t_index, sids))  # contiguous calibration folds = time blocks
    order = order[covered[order]]
    model.fusion = FusionClassifier().fit(
        oof_stat[order], oof_seq[order], rule_scores[order], y[order], extra=extra[order]
    )

    # ---- persist ----
    primary_mean, primary_unit, primary_std = scalers[0]
    model.calibration = calibrations[0]
    joblib.dump(model.statistical, artifacts_dir / _STAT_FILENAME)
    joblib.dump(model.sequence, artifacts_dir / _SEQ_FILENAME)
    joblib.dump(model.fusion, artifacts_dir / _FUSION_FILENAME)
    with open(artifacts_dir / _SCALER_FILENAME, "w", encoding="utf-8") as f:
        json.dump({"channel_cols": channel_cols, "mean": primary_mean.tolist(), "std": primary_std.tolist(),
                   "unit": primary_unit.tolist(),
                   "unit_definition": "NOISE_UNITS x robust sensor-noise std; the stream/model scale",
                   "fitted_on": "training portion of the primary stream (normal rows only)"}, f, indent=2)
    with open(artifacts_dir / _CALIBRATION_FILENAME, "w", encoding="utf-8") as f:
        json.dump(calibrations[0].to_dict(), f, indent=2)

    primary = sids == 0
    normal_primary = primary & (y == 0)
    monitor_ref = {
        "stat_score_normal": np.quantile(oof_stat[normal_primary & covered], np.linspace(0, 1, 11)).tolist(),
        "label_distribution": {LABELS[i]: float((y[primary] == i).mean()) for i in range(3)},
        "typical_jitter": calibrations[0].reference.get("typical_jitter"),
    }
    with open(artifacts_dir / _MONITOR_FILENAME, "w", encoding="utf-8") as f:
        json.dump(monitor_ref, f, indent=2)

    digest = hashlib.sha256()
    for name in (_STAT_FILENAME, _SEQ_FILENAME, _FUSION_FILENAME, _SCALER_FILENAME, _CALIBRATION_FILENAME):
        digest.update((artifacts_dir / name).read_bytes())
    meta = {
        "model_version": digest.hexdigest()[:12],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": data_csv or "simulated",
        "training_data_hash": _data_hash(frames),
        "n_steps": n_steps,
        "n_channels": len(channel_cols),
        "channel_cols": channel_cols,
        "fault_ratio": fault_ratio,
        "attack_ratio": attack_ratio,
        "seed": stream_seeds[0] if stream_seeds[0] is not None else seed,
        "stream_seeds": stream_seeds,
        "window_size": window_size,
        "stride": stride,
        "context_len": CONTEXT_LEN,
        "test_size": test_size,
        "split": "chronological per stream, gap = window_size",
        "min_anomaly_frac": MIN_ANOMALY_FRAC,
        "oof_folds": N_OOF_FOLDS,
        "sequence_backend": model.sequence_backend,
        "fusion_features": FUSION_FEATURE_NAMES,
        "n_train_windows": int(len(y)),
        "train_label_counts": {LABELS[i]: int((y == i).sum()) for i in range(3)},
        "library_versions": _library_versions(),
        "train_seconds": round(time.perf_counter() - t_start, 1),
    }
    with open(artifacts_dir / _META_FILENAME, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info("Artifacts written to %s (model_version=%s, %.0fs)", artifacts_dir, meta["model_version"],
                meta["train_seconds"])
    return meta


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the telemetry-guard hybrid detector.")
    parser.add_argument("--n-steps", type=int, default=20000)
    parser.add_argument("--n-channels", type=int, default=6)
    parser.add_argument("--fault-ratio", type=float, default=0.15)
    parser.add_argument("--attack-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42, help="primary (served) stream seed")
    parser.add_argument("--stream-seeds", type=int, nargs="+", default=None,
                        help="simulated streams to train on (first one is served)")
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--data-csv", type=str, default=None,
                        help="train on a labelled telemetry CSV (t, ch_0..ch_N, label) instead of simulation")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        n_steps=args.n_steps, n_channels=args.n_channels, fault_ratio=args.fault_ratio,
        attack_ratio=args.attack_ratio, seed=args.seed, window_size=args.window_size,
        stride=args.stride, test_size=args.test_size, stream_seeds=args.stream_seeds,
        data_csv=args.data_csv, artifacts_dir=args.artifacts_dir,
    )
