"""Reusable scikit-learn compatible estimator wrappers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from src.config import CSAT_CLASSES


class ZeroIndexedEstimatorWrapper(BaseEstimator, ClassifierMixin):
    """Wrap 0-indexed classifiers (e.g. XGBoost/LightGBM) to accept/predict 1..5 CSAT labels.

    Supports optional held-out multinomial calibration (`calibrator` applied on
    clipped log-probabilities) and ordinal prior/utility decision re-weighting
    (`decision_weights` applied at `predict()` without distorting `predict_proba()`).
    If `fit()` is called on an instance (e.g. during sklearn cloning or CV refits),
    active calibration/weight overrides are safely cleared so stale pre-fit calibrators
    are never applied to a newly trained estimator.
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
        self.active_calibrator_ = None
        self.active_decision_weights_ = None
        y_zero = y_arr - 1
        self.estimator.fit(X, y_zero, **fit_params)
        return self

    def _get_calibrator(self) -> Any:
        return self.active_calibrator_ if hasattr(self, "active_calibrator_") else self.calibrator

    def _get_decision_weights(self) -> Any:
        weights = (
            self.active_decision_weights_
            if hasattr(self, "active_decision_weights_")
            else self.decision_weights
        )
        if weights is not None:
            w_arr = np.asarray(weights, dtype=np.float64)
            if w_arr.shape != (len(CSAT_CLASSES),):
                raise ValueError(
                    f"decision_weights must have shape ({len(CSAT_CLASSES)},), got {w_arr.shape}"
                )
            return w_arr
        return None

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["classes_"])
        calibrator = self._get_calibrator()
        weights = self._get_decision_weights()
        if calibrator is None and weights is None:
            return np.asarray(self.estimator.predict(X), dtype=int) + 1
        proba = self.predict_proba(X)
        if weights is not None:
            scores = proba * weights[np.newaxis, :]
            return np.argmax(scores, axis=1) + 1
        return np.argmax(proba, axis=1) + 1

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["classes_"])
        raw_proba = np.asarray(self.estimator.predict_proba(X), dtype=np.float64)
        calibrator = self._get_calibrator()
        if calibrator is not None:
            log_proba = np.log(np.clip(raw_proba, 1e-12, 1.0))
            return np.asarray(calibrator.predict_proba(log_proba), dtype=np.float64)
        return raw_proba
