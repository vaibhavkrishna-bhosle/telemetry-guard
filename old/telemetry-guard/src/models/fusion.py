"""Fusion classifier combining statistical, sequence-model, and rule-layer
scores into a final 3-class prediction, plus a standalone heuristic fusion
function.

See DESIGN.md (project root) for the full contract this module must satisfy.

Label encoding (must match src/preprocess.LABELS): 0=normal, 1=fault, 2=attack.
"""

import logging
from typing import Optional, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import KFold

logger = logging.getLogger(__name__)


def _build_feature_matrix(
    stat_scores: np.ndarray,
    seq_probs: np.ndarray,
    proto_scores: np.ndarray,
    extra: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Concatenate [stat_score, seq_probs(3), proto_score, *extra] into one
    (n, 5 + n_extra) feature matrix, validating shapes along the way.
    """
    stat_scores = np.asarray(stat_scores, dtype=float).reshape(-1)
    seq_probs = np.asarray(seq_probs, dtype=float)
    proto_scores = np.asarray(proto_scores, dtype=float).reshape(-1)

    if seq_probs.ndim != 2 or seq_probs.shape[1] != 3:
        raise ValueError(f"seq_probs must have shape (n, 3), got {seq_probs.shape}")

    n = stat_scores.shape[0]
    if seq_probs.shape[0] != n or proto_scores.shape[0] != n:
        raise ValueError(
            "stat_scores, seq_probs, and proto_scores must share the same "
            f"leading dimension (got {stat_scores.shape[0]}, "
            f"{seq_probs.shape[0]}, {proto_scores.shape[0]})"
        )

    cols = [stat_scores, seq_probs, proto_scores]
    if extra is not None:
        extra = np.asarray(extra, dtype=float)
        if extra.ndim == 1:
            extra = extra[:, None]
        if extra.shape[0] != n:
            raise ValueError(f"extra has {extra.shape[0]} rows, expected {n}")
        cols.append(extra)
    return np.column_stack(cols)


class FusionClassifier:
    """Learns to combine the statistical detector, sequence model, and rule
    layer outputs into a final 3-class prediction (0=normal, 1=fault,
    2=attack) with a per-window confidence score.

    Feature vector per window: [stat_score, seq_prob_normal, seq_prob_fault,
    seq_prob_attack, proto_score] plus optional ``extra`` columns (the
    behaviour-scan summary from ``src.behaviour.behaviour_features``).

    Uses gradient-boosted trees (``HistGradientBoostingClassifier``) so it
    can pick up the same kind of threshold/interaction structure as the
    heuristic `weighted_fusion` below, without being locked to fixed
    weights; ``base="forest"`` selects a RandomForest instead. With
    ``calibrate=True`` (default) the model is wrapped in
    ``CalibratedClassifierCV`` (calibrator fitted on contiguous, unshuffled
    folds; one final model kept for fast inference), so the reported
    confidence is a calibrated probability rather than a raw vote share.

    Train it on *out-of-fold* sequence-model probabilities (see train.py):
    in-sample probabilities are overconfident, and a fusion layer trained on
    them learns to trust the sequence model far more than it deserves.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        random_state: int = 42,
        calibrate: bool = True,
        base: str = "boosting",
    ) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.calibrate = calibrate
        self.base = base
        self.model = self._make_forest()
        self.n_extra_ = 0
        self._fitted = False

    def _make_forest(self):
        if self.base == "boosting":
            return HistGradientBoostingClassifier(
                max_iter=self.n_estimators,
                learning_rate=0.06,
                max_depth=4,
                min_samples_leaf=10,
                l2_regularization=1.0,
                class_weight="balanced",
                random_state=self.random_state,
            )
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )

    def fit(
        self,
        stat_scores: np.ndarray,
        seq_probs: np.ndarray,
        proto_scores: np.ndarray,
        y: np.ndarray,
        extra: Optional[np.ndarray] = None,
    ) -> "FusionClassifier":
        X = _build_feature_matrix(stat_scores, seq_probs, proto_scores, extra)
        y = np.asarray(y).reshape(-1)
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"Feature matrix has {X.shape[0]} rows but y has {y.shape[0]} labels"
            )

        self.n_extra_ = X.shape[1] - 5
        _, counts = np.unique(y, return_counts=True)
        if self.calibrate and len(counts) >= 2 and counts.min() >= 10:
            n_splits = 5 if counts.min() >= 25 else 3
            method = "isotonic" if len(y) >= 1000 else "sigmoid"
            self.model = CalibratedClassifierCV(
                self._make_forest(), method=method, cv=KFold(n_splits=n_splits, shuffle=False), ensemble=False
            )
        else:
            self.model = self._make_forest()
        self.model.fit(X, y)
        self._single_threaded()
        self._fitted = True
        logger.info(
            "FusionClassifier fitted on %d samples; classes seen: %s",
            X.shape[0],
            self.model.classes_,
        )
        return self

    def _single_threaded(self) -> None:
        """Fit in parallel, predict on one thread: inference is typically one
        window at a time, where thread start-up costs far more than the trees."""
        forests = [self.model] if isinstance(self.model, RandomForestClassifier) else [
            cc.estimator for cc in getattr(self.model, "calibrated_classifiers_", [])
        ]
        for forest in forests:
            if isinstance(forest, RandomForestClassifier):
                forest.set_params(n_jobs=1)

    def predict(
        self,
        stat_scores: np.ndarray,
        seq_probs: np.ndarray,
        proto_scores: np.ndarray,
        extra: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (labels: np.ndarray[n] int, confidence: np.ndarray[n] float)."""
        proba = self.predict_proba(stat_scores, seq_probs, proto_scores, extra)
        best_idx = np.argmax(proba, axis=1)
        labels = best_idx.astype(int)
        confidence = proba[np.arange(proba.shape[0]), best_idx].astype(float)
        return labels, confidence

    def predict_proba(
        self,
        stat_scores: np.ndarray,
        seq_probs: np.ndarray,
        proto_scores: np.ndarray,
        extra: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calibrated class probabilities, shape (n, 3) in LABELS order."""
        if not self._fitted:
            raise RuntimeError("FusionClassifier.predict called before fit()")
        X = _build_feature_matrix(stat_scores, seq_probs, proto_scores, extra)
        if X.shape[1] - 5 != self.n_extra_:
            raise ValueError(f"expected {self.n_extra_} extra feature columns, got {X.shape[1] - 5}")
        partial = self.model.predict_proba(X)
        full = np.zeros((X.shape[0], 3), dtype=float)
        for col, cls in enumerate(self.model.classes_):
            full[:, int(cls)] = partial[:, col]
        return full


def weighted_fusion(stat_score: float, seq_score: float, proto_score: float) -> str:
    """Heuristic fusion matching the original project report:

    fused = 0.35*stat_score + 0.45*seq_score + 0.20*proto_score
    if fused < 0.35: return "normal"
    elif proto_score > 0.60 and seq_score > 0.50: return "attack"
    else: return "fault"

    seq_score here = 1 - seq_probs[:, 0], i.e. P(not normal). This function
    is a standalone reference/fallback; train.py/evaluate.py/serve.py use
    the trained FusionClassifier above.
    """
    fused = 0.35 * stat_score + 0.45 * seq_score + 0.20 * proto_score
    if fused < 0.35:
        return "normal"
    elif proto_score > 0.60 and seq_score > 0.50:
        return "attack"
    else:
        return "fault"
