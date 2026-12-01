"""The hybrid detector as one object: detectors + calibration + fusion.

``HybridModel`` is the single code path that turns :class:`WindowView`
objects (from ``src/stream.py``) into verdicts. ``train.py`` fits it,
``evaluate.py`` measures it, and ``serve.py`` / the dashboard serve it, so
the numbers in the metrics report are the numbers users see.

Per window it runs:
  1. statistical detector on the context-relative window,
  2. rule layer (range / jump on the relative window + stream replay score),
  3. sequence model on [relative window, first differences, missing mask],
  4. behaviour scan (per-channel signatures, calibrated thresholds),
  5. calibrated fusion classifier over 1-3 plus the behaviour features.

``diagnose`` additionally explains the verdict with ``src/explain.py``
(sensor attribution, counterfactual, detector attribution, abnormal values).
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from src.behaviour import (
    BEHAVIOUR_FEATURE_NAMES,
    BehaviourCalibration,
    analyze_behaviour,
    behaviour_features,
    build_verdict,
)
from src.explain import explain_window
from src.models.fusion import FusionClassifier, weighted_fusion
from src.models.rule_layer import RuleLayer
from src.models.sequence import SequenceModel
from src.models.statistical import StatisticalDetector
from src.preprocess import LABELS
from src.stream import WindowView

FUSION_BASE_FEATURES = ["stat_score", "seq_p_normal", "seq_p_fault", "seq_p_attack", "rule_score"]
FUSION_FEATURE_NAMES = FUSION_BASE_FEATURES + ["has_context"] + BEHAVIOUR_FEATURE_NAMES


def sequence_input(views: Sequence[WindowView]) -> np.ndarray:
    """(n, w, 3c) tensor: relative values, first differences, missing mask."""
    rel = np.stack([v.z_rel for v in views])
    diff = np.diff(rel, axis=1, prepend=rel[:, :1, :])
    miss = np.stack([v.missing for v in views]).astype(float)
    return np.concatenate([rel, diff, miss], axis=2)


class HybridModel:
    def __init__(
        self,
        channel_cols: List[str],
        statistical: Optional[StatisticalDetector] = None,
        sequence: Optional[SequenceModel] = None,
        fusion: Optional[FusionClassifier] = None,
        calibration: Optional[BehaviourCalibration] = None,
        scaler: Optional[tuple] = None,
    ) -> None:
        self.channel_cols = list(channel_cols)
        self.statistical = statistical
        self.sequence = sequence
        self.fusion = fusion
        self.rule_layer = RuleLayer()
        self.calibration = calibration or BehaviourCalibration.default(len(self.channel_cols))
        # (mean, unit) of the stream scaler; lets explanations quote raw sensor values.
        self.scaler = scaler

    @property
    def sequence_backend(self) -> Optional[str]:
        return getattr(self.sequence, "backend", None)

    # ------------------------------------------------------------------ #
    # Component scores (batched)
    # ------------------------------------------------------------------ #
    def behaviours(self, views: Sequence[WindowView]) -> List[dict]:
        return [
            analyze_behaviour(
                v.z_rel, self.channel_cols, missing=v.missing, replay=v.replay, calibration=self.calibration
            )
            for v in views
        ]

    def components(self, views: Sequence[WindowView], behaviours: Optional[List[dict]] = None) -> dict:
        """Every detector's output for a batch of windows (no fusion)."""
        X_rel = np.stack([v.z_rel for v in views])
        replay = np.array([v.replay_frac for v in views])
        behaviours = behaviours if behaviours is not None else self.behaviours(views)
        return {
            "stat": self.statistical.score(X_rel),
            "rule": self.rule_layer.score(X_rel, self.channel_cols, replay_scores=replay),
            "seq": self.sequence.predict_proba(sequence_input(views)),
            "behaviour": behaviours,
            "extra": self.extra_features(views, behaviours),
        }

    @staticmethod
    def extra_features(views: Sequence[WindowView], behaviours: List[dict]) -> np.ndarray:
        has_ctx = np.array([[float(v.has_context)] for v in views])
        bh = np.stack([behaviour_features(b) for b in behaviours])
        return np.hstack([has_ctx, bh])

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #
    def predict_proba_from(self, comp: dict) -> np.ndarray:
        return self.fusion.predict_proba(comp["stat"], comp["seq"], comp["rule"], comp["extra"])

    def predict(self, views: Sequence[WindowView]) -> dict:
        """Batch prediction: labels, calibrated probabilities, components."""
        comp = self.components(views)
        proba = self.predict_proba_from(comp)
        return {"labels": proba.argmax(axis=1), "proba": proba, "components": comp}

    def diagnose(self, view: WindowView, explain: bool = True) -> dict:
        """Full per-window breakdown used by the API and dashboard.

        ``explain`` adds the model-level explanation (``"xai"``); it re-runs the
        pipeline once per channel, so bulk callers may switch it off.
        """
        comp = self.components([view])
        proba = self.predict_proba_from(comp)[0]
        label_id = int(np.argmax(proba))
        label = LABELS[label_id]
        confidence = float(proba[label_id])
        stat_score = float(comp["stat"][0])
        rule_score = float(comp["rule"][0])
        seq_probs = comp["seq"][0]
        seq_score = float(1.0 - seq_probs[0])
        behaviour = comp["behaviour"][0]
        verdict = build_verdict(behaviour, label, confidence)
        heuristic = weighted_fusion(stat_score, seq_score, rule_score)
        stat_diag = self.statistical.diagnose(view.z_rel)
        rule_diag = self.rule_layer.diagnose(view.z_rel, self.channel_cols, replay=view.replay)
        fv = np.concatenate([[stat_score], seq_probs, [rule_score], comp["extra"][0]])
        probs = {LABELS[i]: float(proba[i]) for i in range(3)}
        xai = explain_window(self, view, comp, proba, scaler=self.scaler) if explain else None
        seq_dict = {LABELS[i]: float(seq_probs[i]) for i in range(3)}
        return {
            "label": label,
            "label_id": label_id,
            "confidence": confidence,
            "probabilities": probs,
            "verdict": verdict,
            "behaviour": behaviour,
            # The served verdict *is* the fusion model's; kept for API compatibility.
            "model_label": label,
            "model_confidence": confidence,
            "model_explanation": verdict["model_note"],
            "t_start": view.t_start,
            "has_context": view.has_context,
            "baseline": view.baseline,
            "normalized_window": view.z_rel,
            "missing_mask": view.missing,
            "component_scores": {
                "statistical": stat_score,
                "rule": rule_score,
                "sequence_probs": seq_dict,
                "sequence_backend": self.sequence_backend,
                "heuristic_fusion_label": heuristic,
            },
            "statistical_details": stat_diag,
            "rule_details": rule_diag,
            "sequence_details": {"probs": seq_dict, "backend": self.sequence_backend, "anomaly_prob": seq_score},
            "fusion_details": {
                "feature_names": FUSION_FEATURE_NAMES,
                "feature_vector": [float(x) for x in fv],
                "probabilities": probs,
                "predicted_label": label,
                "confidence": confidence,
                "calibrated": bool(getattr(self.fusion, "calibrate", False)),
                "heuristic_fusion_label": heuristic,
            },
            "explanation": f"{verdict['headline']}. {verdict['summary']}",
            "xai": xai,
        }
