"""Reusable scikit-learn compatible estimator wrappers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from src.config import CSAT_CLASSES


class ZeroIndexedEstimatorWrapper(BaseEstimator, ClassifierMixin):
    """Wrap 0-indexed classifiers (e.g. XGBoost/LightGBM) to accept/predict 1..5 CSAT labels.

    Supports optional held-out multinomial calibration (`calibrator` applied on
    clipped log-probabilities) and ordinal prior/utility decision re-weighting
    (`decision_weights` applied at `predict()` without distorting `predict_proba()`).
    """

    def __init__(
        self,
        estimator: Any,
        calibrator: Any = None,
        decision_weights: Any = None,
    ) -> None:
        self.estimator = estimator
        self.calibrator = calibrator
        self.decision_weights = decision_weights

    def fit(self, X: Any, y: np.ndarray, **fit_params: Any) -> "ZeroIndexedEstimatorWrapper":
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.array(CSAT_CLASSES, dtype=int)
        y_zero = y_arr - 1
        self.estimator.fit(X, y_zero, **fit_params)
        return self

    def predict(self, X: Any) -> np.ndarray:
        if self.calibrator is None and self.decision_weights is None:
            return np.asarray(self.estimator.predict(X), dtype=int) + 1
        proba = self.predict_proba(X)
        if self.decision_weights is not None:
            weights = np.asarray(self.decision_weights, dtype=np.float64)
            scores = proba * weights[np.newaxis, :]
            return np.argmax(scores, axis=1) + 1
        return np.argmax(proba, axis=1) + 1

    def predict_proba(self, X: Any) -> np.ndarray:
        raw_proba = np.asarray(self.estimator.predict_proba(X), dtype=np.float64)
        if self.calibrator is not None:
            log_proba = np.log(np.clip(raw_proba, 1e-12, 1.0))
            return np.asarray(self.calibrator.predict_proba(log_proba), dtype=np.float64)
        return raw_proba
