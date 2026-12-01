"""End-to-end: training artifacts, leakage-free split, evaluation report."""

import json

import numpy as np
import pytest

from src import evaluate, simulate
from src.preprocess import chronological_split
from src.train import _time_block_folds


def test_artifacts_and_meta(small_artifacts):
    out, meta = small_artifacts
    for name in ("statistical_detector.joblib", "sequence_model.joblib", "fusion_classifier.joblib",
                 "scaler.json", "behaviour_calibration.json", "monitor_reference.json", "meta.json"):
        assert (out / name).exists(), name
    assert len(meta["model_version"]) == 12
    assert meta["split"].startswith("chronological")
    scaler = json.loads((out / "scaler.json").read_text())
    assert len(scaler["unit"]) == meta["n_channels"]


def test_chronological_split_shares_no_samples():
    df = simulate.generate_telemetry(n_steps=2000, seed=1)
    train, test = chronological_split(df, test_frac=0.2, gap=64)
    assert train["t"].max() + 64 < test["t"].min()
    assert len(set(train["t"]) & set(test["t"])) == 0


def test_oof_folds_hold_out_time_blocks_with_purge():
    sids = np.repeat([0, 1], 100)
    t = np.tile(np.arange(100) * 16, 2)
    seen = np.zeros(200, dtype=int)
    for fit_idx, hold_idx in _time_block_folds(sids, t, 3, purge=64):
        seen[hold_idx] += 1
        for sid in (0, 1):
            h = hold_idx[sids[hold_idx] == sid]
            f = fit_idx[sids[fit_idx] == sid]
            lo, hi = t[h].min(), t[h].max()
            assert not np.any((t[f] > lo - 64) & (t[f] < hi + 64))
    assert np.all(seen == 1)


def test_evaluation_report(small_artifacts):
    out, _ = small_artifacts
    metrics = evaluate.main(artifacts_dir=out, include_shifted=False, latency=False)
    assert set(metrics["test_sets"]) == {"future", "new_satellite"}
    fut = metrics["test_sets"]["future"]
    assert set(fut["windows"]) == set(evaluate.PREDICTORS)
    # Even a tiny model trained on 2x4000 steps must beat always-normal on unseen future data.
    assert fut["windows"]["fusion"]["macro_f1"] > fut["windows"]["majority"]["macro_f1"] + 0.3
    assert 0.0 <= fut["calibration"]["ece"] <= 1.0
    assert fut["events"]["all"]["n_incidents"] > 0
    for plot in ("confusion_matrix.png", "metrics_bar_chart.png", "reliability.png", "model_comparison.png"):
        assert (out / "reports" / plot).exists()


def test_event_metrics_counts_detection_and_false_alarms():
    segs = [{"start": 100, "end": 160, "label": "fault", "pattern": "drift"}]
    t_index = np.arange(0, 400, 16)
    pred = np.zeros(len(t_index), dtype=int)
    pred[(t_index + 64 > 100) & (t_index < 160)] = 1  # flagged during the incident
    pred[t_index == 320] = 2  # one isolated false alarm
    ev = evaluate.event_metrics(segs, t_index, pred, 64, 0, 464)
    assert ev["all"]["detected_frac"] == 1.0
    assert ev["all"]["type_correct_frac"] == 1.0
    assert ev["false_alarm_episodes"] == 1


def test_calibration_metrics_perfect_and_bad():
    y = np.array([0, 1, 2, 0])
    perfect = np.eye(3)[y]
    assert evaluate.calibration_metrics(y, perfect)["ece"] == pytest.approx(0.0)
    wrong = np.eye(3)[(y + 1) % 3]
    assert evaluate.calibration_metrics(y, wrong)["ece"] == pytest.approx(1.0)
