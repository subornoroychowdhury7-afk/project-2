"""Evaluation metrics, bootstrap CIs, slice error analysis, and native TreeSHAP explainability."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import CSAT_CLASSES, RANDOM_STATE


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    labels: List[int] = CSAT_CLASSES,
) -> Dict[str, float]:
    """Compute comprehensive multiclass + business risk metrics for CSAT (1-5)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "quadratic_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "mae_csat": float(np.mean(np.abs(y_true - y_pred))),
    }

    # Business risk metrics: Dissatisfied = CSAT 1-3 vs Satisfied = CSAT 4-5
    y_true_dissat = (y_true <= 3).astype(int)
    y_pred_dissat = (y_pred <= 3).astype(int)
    metrics["dissat_f1"] = float(f1_score(y_true_dissat, y_pred_dissat, zero_division=0))
    metrics["dissat_recall"] = float(recall_score(y_true_dissat, y_pred_dissat, zero_division=0))
    metrics["dissat_precision"] = float(precision_score(y_true_dissat, y_pred_dissat, zero_division=0))

    if y_proba is not None:
        y_proba = np.asarray(y_proba, dtype=np.float64)
        # Clip probabilities strictly to avoid log(0)
        proba_safe = np.clip(y_proba, 1e-15, 1.0)
        proba_safe = proba_safe / proba_safe.sum(axis=1, keepdims=True)
        metrics["log_loss"] = float(log_loss(y_true, proba_safe, labels=labels))
        try:
            metrics["macro_roc_auc_ovr"] = float(
                roc_auc_score(y_true, proba_safe, multi_class="ovr", average="macro", labels=labels)
            )
        except ValueError:
            metrics["macro_roc_auc_ovr"] = float("nan")

        # Probability of dissatisfaction (classes 1, 2, 3 correspond to indices 0, 1, 2)
        p_dissat = proba_safe[:, :3].sum(axis=1)
        metrics["dissat_roc_auc"] = float(roc_auc_score(y_true_dissat, p_dissat))
        metrics["dissat_pr_auc"] = float(average_precision_score(y_true_dissat, p_dissat))
        metrics["dissat_brier_score"] = float(brier_score_loss(y_true_dissat, p_dissat))

    return metrics


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    n_bootstrap: int = 500,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute 95% stratified bootstrap confidence intervals for key evaluation metrics."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    class_indices = [np.flatnonzero(y_true == cls) for cls in CSAT_CLASSES]
    class_indices = [idxs for idxs in class_indices if len(idxs) > 0]

    records: List[Dict[str, float]] = []
    for _ in range(n_bootstrap):
        idx = np.concatenate([rng.choice(idxs, size=len(idxs), replace=True) for idxs in class_indices])
        yt = y_true[idx]
        yp = y_pred[idx]
        row: Dict[str, float] = {
            "accuracy": accuracy_score(yt, yp),
            "balanced_accuracy": balanced_accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, average="macro", zero_division=0),
            "weighted_f1": f1_score(yt, yp, average="weighted", zero_division=0),
            "quadratic_kappa": cohen_kappa_score(yt, yp, weights="quadratic"),
        }
        if y_proba is not None:
            yt_dissat = (yt <= 3).astype(int)
            if len(np.unique(yt_dissat)) == 2:
                p_dissat = y_proba[idx, :3].sum(axis=1)
                row["dissat_roc_auc"] = roc_auc_score(yt_dissat, p_dissat)
            else:
                row["dissat_roc_auc"] = float("nan")
        records.append(row)

    boot_df = pd.DataFrame(records)
    summary = pd.DataFrame(
        {
            "mean": boot_df.mean(),
            "std": boot_df.std(),
            "ci_lower_95": boot_df.quantile(0.025),
            "ci_upper_95": boot_df.quantile(0.975),
        }
    ).round(4)
    return summary


def slice_error_analysis(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    slice_cols: List[str],
) -> pd.DataFrame:
    """Evaluate model metrics across operational slices to detect bias or failure modes."""
    rows: List[Dict[str, Any]] = []
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    for col in slice_cols:
        if col not in df_test.columns:
            continue
        series = df_test[col].fillna("Missing").astype(str)
        for val in series.value_counts().head(12).index:
            mask = (series == val).to_numpy()
            if mask.sum() < 25:
                continue
            yt = y_true[mask]
            yp = y_pred[mask]
            row: Dict[str, Any] = {
                "slice_feature": col,
                "slice_value": val,
                "n_samples": int(mask.sum()),
                "actual_sat_rate": float((yt >= 4).mean()),
                "accuracy": float(accuracy_score(yt, yp)),
                "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(yt, yp, average="weighted", zero_division=0)),
                "quadratic_kappa": float(cohen_kappa_score(yt, yp, weights="quadratic")),
            }
            if y_proba is not None and len(np.unique((yt <= 3).astype(int))) == 2:
                p_dissat = y_proba[mask, :3].sum(axis=1)
                row["dissat_roc_auc"] = float(roc_auc_score((yt <= 3).astype(int), p_dissat))
            else:
                row["dissat_roc_auc"] = float("nan")
            rows.append(row)

    return pd.DataFrame(rows)


def compute_native_treeshap_importance(
    model: Any,
    X_sample: Any,
    feature_names: List[str],
) -> pd.DataFrame:
    """Compute exact native TreeSHAP attributions for LightGBM or XGBoost without external `shap`.

    Handles both dense arrays and LightGBM sparse list/object-array `pred_contrib=True` outputs
    as well as XGBoost `(n_samples, n_classes, n_features + 1)` arrays.
    Averages `|SHAP|` across all samples and all 5 classes, preserving per-class mean |SHAP|.
    """
    n_features = len(feature_names)
    model_name = type(model).__name__

    if "LGBM" in model_name:
        from scipy import sparse as sp

        contribs = model.predict(X_sample, pred_contrib=True)
        n_classes = 5
        if isinstance(contribs, list):
            per_class = [
                c.toarray() if sp.issparse(c) else np.asarray(c) for c in contribs
            ]
            contribs_3d = np.stack(per_class, axis=1)
        elif isinstance(contribs, np.ndarray) and contribs.dtype == object:
            per_class = [
                c.toarray() if sp.issparse(c) else np.asarray(c) for c in contribs.ravel()
            ]
            contribs_3d = np.stack(per_class, axis=1)
        else:
            arr = contribs.toarray() if sp.issparse(contribs) else np.asarray(contribs)
            contribs_3d = arr.reshape(X_sample.shape[0], n_classes, n_features + 1)
        shap_vals = contribs_3d[:, :, :n_features]
    elif "XGB" in model_name:
        import xgboost as xgb

        booster = model.get_booster()
        dmat = xgb.DMatrix(X_sample)
        contribs = booster.predict(dmat, pred_contribs=True)
        shap_vals = np.asarray(contribs)[:, :, :n_features]
    else:
        raise ValueError(f"Native TreeSHAP not supported for {model_name}")

    mean_abs_per_class = np.mean(np.abs(shap_vals), axis=0)  # (n_classes, n_features)
    overall_importance = mean_abs_per_class.mean(axis=0)

    df_imp = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": overall_importance,
            "shap_csat_1": mean_abs_per_class[0],
            "shap_csat_5": mean_abs_per_class[4],
        }
    ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)
    return df_imp


def format_classification_summary(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Return formatted classification report and confusion matrix text."""
    rep = classification_report(y_true, y_pred, labels=CSAT_CLASSES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CSAT_CLASSES)
    return f"{rep}\nConfusion Matrix (rows=true 1..5, cols=pred 1..5):\n{cm}"
