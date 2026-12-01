"""Sequence classifier: LSTM (torch) with a scikit-learn fallback.

See DESIGN.md (project root) for the full contract this module must satisfy.

The local dev interpreter is Python 3.14, where torch wheels may not yet be
available -- torch import failures are caught and this module falls back to
a scikit-learn model (GradientBoostingClassifier over hand-rolled per-window
summary features) trained purely with numpy/pandas/scikit-learn. The public
API (`SequenceModel.fit` / `SequenceModel.predict_proba`) is identical
regardless of which backend is active.

Label encoding (must match src/preprocess.LABELS): columns of
`predict_proba` are ordered [normal, fault, attack] == indices [0, 1, 2].
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

if _TORCH_AVAILABLE:

    class _LSTMClassifier(nn.Module):
        """Small LSTM sequence classifier: (batch, window_size, n_channels)
        -> 3 class logits, using the final hidden state as the window
        summary representation.
        """

        def __init__(
            self,
            n_channels: int,
            hidden_size: int = 64,
            num_layers: int = 1,
            num_classes: int = 3,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_channels,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, num_classes),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            _out, (h_n, _c_n) = self.lstm(x)
            last_layer_hidden = h_n[-1]  # (batch, hidden_size)
            return self.head(last_layer_hidden)


class SequenceModel:
    """ML sequence model over telemetry windows.

    Backend selection happens once, at construction time: torch (a small
    LSTM classifier) if importable, else a scikit-learn
    GradientBoostingClassifier trained on hand-rolled per-window summary
    features. Both backends expose the same fit/predict_proba signatures.
    """

    NUM_CLASSES = 3
    SEED = 42

    def __init__(self) -> None:
        self.backend = "torch" if _TORCH_AVAILABLE else "sklearn"
        self._fitted = False
        self.n_channels_ = None
        logger.info("SequenceModel backend: %s", self.backend)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "SequenceModel":
        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64).reshape(-1)

        if X_train.ndim != 3:
            raise ValueError(
                f"X_train must have shape (n_windows, window_size, n_channels), "
                f"got {X_train.shape}"
            )
        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError(
                f"X_train has {X_train.shape[0]} windows but y_train has "
                f"{y_train.shape[0]} labels"
            )

        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        self.n_channels_ = X_train.shape[2]

        if self.backend == "torch":
            self._fit_torch(X_train, y_train)
        else:
            self._fit_sklearn(X_train, y_train)

        self._fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns np.ndarray[n, 3] with columns matching LABELS order
        (normal, fault, attack).
        """
        if not self._fitted:
            raise RuntimeError("SequenceModel.predict_proba called before fit()")

        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 3:
            raise ValueError(
                f"X must have shape (n_windows, window_size, n_channels), got {X.shape}"
            )
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if self.backend == "torch":
            probs = self._predict_proba_torch(X)
        else:
            probs = self._predict_proba_sklearn(X)

        # Defensive renormalization in case of tiny float drift.
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return probs / row_sums

    # ------------------------------------------------------------------ #
    # Torch backend
    # ------------------------------------------------------------------ #
    def _fit_torch(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        torch.manual_seed(self.SEED)
        np.random.seed(self.SEED)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n_channels = X_train.shape[2]
        model = _LSTMClassifier(n_channels=n_channels)
        model.to(device)

        n = X_train.shape[0]
        # Carve a small internal validation split for early stopping /
        # best-epoch selection. Fall back to using the train set itself
        # when there are too few windows to split sensibly.
        rng = np.random.RandomState(self.SEED)
        idx = rng.permutation(n)
        if n >= 20:
            n_val = max(1, int(0.15 * n))
            val_idx, train_idx = idx[:n_val], idx[n_val:]
        else:
            train_idx, val_idx = idx, idx

        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]

        class_weights = self._compute_class_weights(y_tr)
        class_weights_t = torch.tensor(class_weights, dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=class_weights_t)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

        X_tr_t = torch.from_numpy(X_tr).float()
        y_tr_t = torch.from_numpy(y_tr).long()
        X_val_t = torch.from_numpy(X_val).float().to(device)
        y_val_t = torch.from_numpy(y_val).long().to(device)

        n_tr = X_tr_t.shape[0]
        batch_size = min(64, max(1, n_tr))
        max_epochs = 30
        patience = 6

        best_val_loss = float("inf")
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        epochs_no_improve = 0

        for epoch in range(max_epochs):
            model.train()
            perm = torch.randperm(n_tr)
            epoch_loss = 0.0
            for start in range(0, n_tr, batch_size):
                batch_idx = perm[start : start + batch_size]
                xb = X_tr_t[batch_idx].to(device)
                yb = y_tr_t[batch_idx].to(device)

                optimizer.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * xb.shape[0]
            epoch_loss /= n_tr

            model.eval()
            with torch.no_grad():
                val_logits = model(X_val_t)
                val_loss = loss_fn(val_logits, y_val_t).item()
                val_acc = (val_logits.argmax(dim=1) == y_val_t).float().mean().item()

            logger.debug(
                "epoch %d/%d train_loss=%.4f val_loss=%.4f val_acc=%.4f",
                epoch + 1,
                max_epochs,
                epoch_loss,
                val_loss,
                val_acc,
            )

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    logger.info("SequenceModel (torch): early stopping at epoch %d", epoch + 1)
                    break

        model.load_state_dict(best_state)
        model.eval()

        self.model = model
        self.device = device
        logger.info(
            "SequenceModel (torch) fit complete: %d windows, best_val_loss=%.4f",
            n,
            best_val_loss,
        )

    def _predict_proba_torch(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        batch_size = 256
        chunks = []
        with torch.no_grad():
            for start in range(0, X.shape[0], batch_size):
                xb = torch.from_numpy(X[start : start + batch_size]).float().to(self.device)
                logits = self.model(xb)
                probs = torch.softmax(logits, dim=1)
                chunks.append(probs.cpu().numpy())
        if not chunks:
            return np.zeros((0, self.NUM_CLASSES), dtype=float)
        return np.concatenate(chunks, axis=0).astype(float)

    # ------------------------------------------------------------------ #
    # Scikit-learn fallback backend
    # ------------------------------------------------------------------ #
    def _fit_sklearn(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.utils.class_weight import compute_sample_weight

        feats = self._summary_features(X_train)
        scaler = StandardScaler()
        feats_scaled = scaler.fit_transform(feats)

        # GradientBoostingClassifier requires >= 2 classes. Guard against
        # degenerate training splits (e.g. an all-normal fold) by storing a
        # constant predictor instead of crashing.
        unique_classes = np.unique(y_train)
        if unique_classes.size < 2:
            self.scaler = scaler
            self.clf = None
            self._constant_class = int(unique_classes[0])
            logger.warning(
                "SequenceModel (sklearn): only one class (%d) present in "
                "y_train; falling back to a constant predictor.",
                self._constant_class,
            )
            return
        self._constant_class = None

        sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)

        clf = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.1,
            subsample=0.9,
            random_state=self.SEED,
        )
        clf.fit(feats_scaled, y_train, sample_weight=sample_weight)

        self.scaler = scaler
        self.clf = clf
        logger.info(
            "SequenceModel (sklearn/GradientBoostingClassifier) fit complete: "
            "%d windows, classes seen: %s",
            X_train.shape[0],
            clf.classes_,
        )

    def _predict_proba_sklearn(self, X: np.ndarray) -> np.ndarray:
        full = np.zeros((X.shape[0], self.NUM_CLASSES), dtype=float)

        if self.clf is None:
            # Degenerate single-class fit: constant prediction.
            full[:, self._constant_class] = 1.0
            return full

        feats = self._summary_features(X)
        feats_scaled = self.scaler.transform(feats)
        partial_proba = self.clf.predict_proba(feats_scaled)

        for col, cls in enumerate(self.clf.classes_):
            full[:, int(cls)] = partial_proba[:, col]
        return full

    @staticmethod
    def _summary_features(X: np.ndarray) -> np.ndarray:
        """Cheap per-window, per-channel summary features (no external
        module dependency): mean, std, min, max, trend (last-first), rms.
        Shape: (n_windows, n_channels * 6).
        """
        mean = X.mean(axis=1)
        std = X.std(axis=1)
        vmin = X.min(axis=1)
        vmax = X.max(axis=1)
        trend = X[:, -1, :] - X[:, 0, :]
        rms = np.sqrt(np.mean(np.square(X), axis=1))
        feats = np.concatenate([mean, std, vmin, vmax, trend, rms], axis=1)
        return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _compute_class_weights(y: np.ndarray, num_classes: int = 3) -> np.ndarray:
        """Inverse-frequency class weights over the fixed label set
        [0, 1, 2]; classes absent from `y` get weight 0.
        """
        counts = np.bincount(y, minlength=num_classes).astype(float)
        total = counts.sum()
        weights = np.zeros(num_classes, dtype=float)
        present = counts > 0
        weights[present] = total / (num_classes * counts[present])
        return weights
