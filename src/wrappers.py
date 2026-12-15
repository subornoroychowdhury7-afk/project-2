"""Reusable scikit-learn compatible estimator wrappers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from src.config import CSAT_CLASSES


class ZeroIndexedEstimatorWrapper(BaseEstimator, ClassifierMixin):
    """Wrap 0-indexed classifiers (e.g. XGBoost/LightGBM) to accept/predict 1..5 CSAT labels."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, X: Any, y: np.ndarray, **fit_params: Any) -> "ZeroIndexedEstimatorWrapper":
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.array(CSAT_CLASSES, dtype=int)
        y_zero = y_arr - 1
        self.estimator.fit(X, y_zero, **fit_params)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator.predict(X), dtype=int) + 1

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator.predict_proba(X)
