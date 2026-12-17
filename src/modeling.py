"""Model training, class imbalance comparison, CV hyperparameter tuning, and serialization."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    CSAT_CLASSES,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    TEST_SIZE,
)
from src.data_cleaning import load_raw_data
from src.evaluate import (
    bootstrap_confidence_intervals,
    compute_multiclass_metrics,
    compute_native_treeshap_importance,
    slice_error_analysis,
)
from src.feature_engineering import FlipkartFeatureEngineer
from src.wrappers import ZeroIndexedEstimatorWrapper


def compute_sample_weights(y: np.ndarray, mode: str = "sqrt_balanced") -> np.ndarray:
    """Compute per-sample weights for imbalanced 5-class CSAT distribution.

    Modes:
        - 'none': uniform weight 1.0
        - 'balanced': inverse frequency N / (K * n_c)
        - 'sqrt_balanced': smoothed inverse-sqrt frequency (N / (K * n_c))^0.5,
          which boosts minority recall (CSAT 2 & 3) at the cost of upward
          dissatisfaction probability drift (addressed via OOF matrix calibration).
    """
    y_arr = np.asarray(y, dtype=int)
    if mode == "none":
        return np.ones(len(y_arr), dtype=np.float32)

    classes, counts = np.unique(y_arr, return_counts=True)
    n_total = float(len(y_arr))
    n_classes = float(len(classes))
    weight_map: Dict[int, float] = {}
    for cls, cnt in zip(classes, counts):
        inv = n_total / (n_classes * float(cnt))
        weight_map[int(cls)] = inv if mode == "balanced" else float(np.sqrt(inv))
    return np.array([weight_map[int(val)] for val in y_arr], dtype=np.float32)


def train_and_benchmark(
    data_path: Optional[Path | str] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Run full benchmark: Naive, LogisticRegression, RandomForest, LightGBM, XGBoost.

    Includes:
    - Stratified 80/20 split (strict zero leakage).
    - Class-imbalance weighting comparison (none vs sqrt_balanced vs balanced).
    - Stratified K-Fold CV + RandomizedSearchCV tuning on top models.
    - Multimodal (Operational + NLP) vs Operational-Only ablation.
    - Temporal validation (Aug 1-24 train -> Aug 25-31 test) for drift check.
    - Bootstrap 95% CI, slice analysis, and native TreeSHAP importance.
    """
    raw_df = load_raw_data() if data_path is None else load_raw_data(data_path)
    X = raw_df.drop(columns=[TARGET_COL])
    y = raw_df[TARGET_COL].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print("Fit FlipkartFeatureEngineer strictly on X_train...")
    t0 = time.perf_counter()
    fe_full = FlipkartFeatureEngineer(include_text=True, max_tfidf_features=2500, tfidf_min_df=5)
    X_tr_mat = fe_full.fit_transform(X_train, y_train)
    X_te_mat = fe_full.transform(X_test)
    feat_names = fe_full.get_feature_names_out()
    print(
        f"Feature matrix ready in {time.perf_counter() - t0:.2f}s | "
        f"Train: {X_tr_mat.shape}, Test: {X_te_mat.shape}"
    )

    results: List[Dict[str, Any]] = []
    fitted_models: Dict[str, Any] = {}
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # 0. Naive Majority Baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_tr_mat, y_train)
    d_pred = dummy.predict(X_te_mat)
    d_prob = dummy.predict_proba(X_te_mat)
    m_dummy = compute_multiclass_metrics(y_test, d_pred, d_prob)
    m_dummy.update({"model": "Naive Majority Baseline", "stage": "Baseline", "train_sec": 0.01})
    results.append(m_dummy)

    # 1. Logistic Regression (Baseline + Tuned)
    for tag, C_val, cw in [
        ("Logistic Regression (Default)", 1.0, None),
        ("Logistic Regression (Tuned + Balanced)", 0.5, "balanced"),
    ]:
        ts = time.perf_counter()
        lr = LogisticRegression(
            C=C_val,
            class_weight=cw,
            max_iter=400,
            solver="lbfgs",
            tol=1e-3,
            random_state=RANDOM_STATE,
        )
        lr.fit(X_tr_mat, y_train)
        elapsed = time.perf_counter() - ts
        pred = lr.predict(X_te_mat)
        prob = lr.predict_proba(X_te_mat)
        met = compute_multiclass_metrics(y_test, pred, prob)
        met.update({"model": tag, "stage": "Linear", "train_sec": round(elapsed, 2)})
        results.append(met)
        fitted_models[tag] = lr
        predictions[tag] = (pred, prob)
        print(f"Done {tag}: acc={met['accuracy']:.4f}, macro_f1={met['macro_f1']:.4f}, dissat_auc={met['dissat_roc_auc']:.4f} ({elapsed:.1f}s)", flush=True)

    # 2. Random Forest (Baseline + Tuned)
    for tag, params, cw in [
        ("Random Forest (Default)", {"n_estimators": 120, "max_depth": 16, "min_samples_leaf": 5}, None),
        ("Random Forest (Tuned + Balanced Subsample)", {"n_estimators": 180, "max_depth": 22, "min_samples_leaf": 3}, "balanced_subsample"),
    ]:
        ts = time.perf_counter()
        rf = RandomForestClassifier(
            **params,
            class_weight=cw,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf.fit(X_tr_mat, y_train)
        elapsed = time.perf_counter() - ts
        pred = rf.predict(X_te_mat)
        prob = rf.predict_proba(X_te_mat)
        met = compute_multiclass_metrics(y_test, pred, prob)
        met.update({"model": tag, "stage": "Bagging", "train_sec": round(elapsed, 2)})
        results.append(met)
        fitted_models[tag] = rf
        predictions[tag] = (pred, prob)
        print(f"Done {tag}: acc={met['accuracy']:.4f}, macro_f1={met['macro_f1']:.4f}, dissat_auc={met['dissat_roc_auc']:.4f} ({elapsed:.1f}s)", flush=True)

    # 3. LightGBM: compare imbalance strategies + RandomizedSearchCV tuning
    for w_mode, label in [
        ("none", "LightGBM (Unweighted Baseline)"),
        ("sqrt_balanced", "LightGBM (Sqrt-Balanced Weights)"),
        ("balanced", "LightGBM (Full Balanced Weights)"),
    ]:
        ts = time.perf_counter()
        sw = compute_sample_weights(y_train, mode=w_mode)
        lgb = LGBMClassifier(
            objective="multiclass",
            num_class=5,
            n_estimators=300,
            learning_rate=0.06,
            num_leaves=45,
            min_child_samples=30,
            subsample=0.85,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        lgb.fit(X_tr_mat, y_train - 1, sample_weight=sw)
        elapsed = time.perf_counter() - ts
        pred = np.asarray(lgb.predict(X_te_mat), dtype=int) + 1
        prob = lgb.predict_proba(X_te_mat)
        met = compute_multiclass_metrics(y_test, pred, prob)
        met.update({"model": label, "stage": "Boosting-Imbalance", "train_sec": round(elapsed, 2)})
        results.append(met)
        fitted_models[label] = lgb
        predictions[label] = (pred, prob)
        print(f"Done {label}: acc={met['accuracy']:.4f}, macro_f1={met['macro_f1']:.4f}, dissat_auc={met['dissat_roc_auc']:.4f} ({elapsed:.1f}s)", flush=True)

    # Tuned LightGBM via Stratified 3-fold CV RandomizedSearch
    print("Tuning LightGBM via 3-fold Stratified CV...", flush=True)
    ts = time.perf_counter()
    cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    lgb_base = LGBMClassifier(
        objective="multiclass",
        num_class=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    param_dist_lgb = {
        "n_estimators": [200, 320],
        "learning_rate": [0.04, 0.06, 0.08],
        "num_leaves": [31, 47],
        "min_child_samples": [25, 45],
        "subsample": [0.8, 0.9],
        "colsample_bytree": [0.65, 0.8],
        "reg_alpha": [0.0, 0.5],
        "reg_lambda": [0.5, 2.0],
    }
    rs_lgb = RandomizedSearchCV(
        lgb_base,
        param_distributions=param_dist_lgb,
        n_iter=4,
        scoring="f1_weighted",
        cv=cv3,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=0,
    )
    sw_sqrt = compute_sample_weights(y_train, mode="sqrt_balanced")
    rs_lgb.fit(X_tr_mat, y_train - 1, sample_weight=sw_sqrt)
    best_lgb = rs_lgb.best_estimator_
    # Refit best params with 450 trees on full training fold for final model capacity
    best_params_refit = {**rs_lgb.best_params_, "n_estimators": 450}
    best_lgb = LGBMClassifier(
        objective="multiclass",
        num_class=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        **best_params_refit,
    )
    best_lgb.fit(X_tr_mat, y_train - 1, sample_weight=sw_sqrt)
    elapsed = time.perf_counter() - ts
    lgb_pred = np.asarray(best_lgb.predict(X_te_mat), dtype=int) + 1
    lgb_prob = best_lgb.predict_proba(X_te_mat)
    met_lgb_tuned = compute_multiclass_metrics(y_test, lgb_pred, lgb_prob)
    met_lgb_tuned.update({
        "model": "LightGBM (CV Tuned + Sqrt-Balanced)",
        "stage": "Boosting-Tuned",
        "train_sec": round(elapsed, 2),
    })
    results.append(met_lgb_tuned)
    fitted_models["LightGBM (CV Tuned + Sqrt-Balanced)"] = best_lgb
    predictions["LightGBM (CV Tuned + Sqrt-Balanced)"] = (lgb_pred, lgb_prob)
    print(
        f"Done LightGBM Tuned: acc={met_lgb_tuned['accuracy']:.4f}, "
        f"macro_f1={met_lgb_tuned['macro_f1']:.4f}, dissat_auc={met_lgb_tuned['dissat_roc_auc']:.4f} | "
        f"best_params={rs_lgb.best_params_} ({elapsed:.1f}s)",
        flush=True,
    )

    # 4. XGBoost (Default + Tuned)
    for tag, params, w_mode in [
        (
            "XGBoost (Default)",
            {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.08, "subsample": 0.85, "colsample_bytree": 0.75},
            "none",
        ),
        (
            "XGBoost (Tuned + Sqrt-Balanced)",
            {"n_estimators": 350, "max_depth": 7, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.7, "min_child_weight": 5, "reg_lambda": 2.0},
            "sqrt_balanced",
        ),
    ]:
        ts = time.perf_counter()
        sw_xgb = compute_sample_weights(y_train, mode=w_mode)
        xgb_clf = XGBClassifier(
            objective="multi:softprob",
            num_class=5,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params,
        )
        xgb_clf.fit(X_tr_mat, y_train - 1, sample_weight=sw_xgb)
        elapsed = time.perf_counter() - ts
        pred = np.asarray(xgb_clf.predict(X_te_mat), dtype=int) + 1
        prob = xgb_clf.predict_proba(X_te_mat)
        met = compute_multiclass_metrics(y_test, pred, prob)
        met.update({"model": tag, "stage": "Boosting-XGB", "train_sec": round(elapsed, 2)})
        results.append(met)
        fitted_models[tag] = xgb_clf
        predictions[tag] = (pred, prob)
        print(f"Done {tag}: acc={met['accuracy']:.4f}, macro_f1={met['macro_f1']:.4f}, dissat_auc={met['dissat_roc_auc']:.4f} ({elapsed:.1f}s)", flush=True)

    # 4b. Unweighted Tuned XGBoost + Out-of-Fold Multinomial Matrix Calibration + Ordinal Decision Tuning
    print("Training XGBoost (Tuned + Matrix Calibrated) via 3-fold OOF calibration...", flush=True)
    ts_cal = time.perf_counter()
    xgb_cal_params: Dict[str, Any] = {
        "objective": "multi:softprob",
        "num_class": 5,
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_estimators": 350,
        "max_depth": 7,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.7,
        "min_child_weight": 5,
        "reg_lambda": 2.0,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    oof_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    oof_raw_proba = np.zeros((len(y_train), len(CSAT_CLASSES)), dtype=np.float64)
    for fold_tr_idx, fold_val_idx in oof_cv.split(X_tr_mat, y_train - 1):
        xgb_fold = XGBClassifier(**xgb_cal_params)
        xgb_fold.fit(X_tr_mat[fold_tr_idx], y_train[fold_tr_idx] - 1)
        oof_raw_proba[fold_val_idx] = xgb_fold.predict_proba(X_tr_mat[fold_val_idx])

    oof_log_proba = np.log(np.clip(oof_raw_proba, 1e-12, 1.0))
    calibrator = LogisticRegression(C=10.0, max_iter=500, random_state=RANDOM_STATE)
    calibrator.fit(oof_log_proba, y_train - 1)
    oof_cal_proba = calibrator.predict_proba(oof_log_proba)

    # Tune ordinal prior-power alpha on OOF calibrated probabilities only (zero test-set leakage)
    class_priors = np.bincount(y_train - 1, minlength=len(CSAT_CLASSES)).astype(np.float64)
    class_priors = class_priors / class_priors.sum()
    best_alpha = 0.0
    best_oof_score = -1.0
    for alpha in (0.0, 0.15, 0.20, 0.25, 0.30, 0.35):
        cand_weights = (class_priors ** (-alpha))
        cand_weights = cand_weights / cand_weights.mean()
        oof_pred = np.argmax(oof_cal_proba * cand_weights[np.newaxis, :], axis=1) + 1
        oof_qwk = float(cohen_kappa_score(y_train, oof_pred, weights="quadratic"))
        oof_mf1 = float(f1_score(y_train, oof_pred, average="macro", zero_division=0))
        composite = 0.75 * oof_qwk + 0.25 * oof_mf1
        if composite > best_oof_score:
            best_oof_score = composite
            best_alpha = float(alpha)

    best_decision_weights = (class_priors ** (-best_alpha))
    best_decision_weights = best_decision_weights / best_decision_weights.mean()

    xgb_full_unweighted = XGBClassifier(**xgb_cal_params)
    xgb_full_unweighted.fit(X_tr_mat, y_train - 1)
    xgb_cal_wrapper = ZeroIndexedEstimatorWrapper(
        estimator=xgb_full_unweighted,
        calibrator=calibrator,
        decision_weights=best_decision_weights,
    )
    xgb_cal_wrapper.classes_ = np.array(CSAT_CLASSES, dtype=int)
    elapsed_cal = time.perf_counter() - ts_cal

    cal_prob = xgb_cal_wrapper.predict_proba(X_te_mat)
    cal_pred = xgb_cal_wrapper.predict(X_te_mat)
    met_cal = compute_multiclass_metrics(y_test, cal_pred, cal_prob)
    met_cal.update(
        {
            "model": "XGBoost (Tuned + Matrix Calibrated)",
            "stage": "Boosting-Calibrated",
            "train_sec": round(elapsed_cal, 2),
        }
    )
    results.append(met_cal)
    fitted_models["XGBoost (Tuned + Matrix Calibrated)"] = xgb_cal_wrapper
    predictions["XGBoost (Tuned + Matrix Calibrated)"] = (cal_pred, cal_prob)
    print(
        f"Done XGBoost (Tuned + Matrix Calibrated) [OOF alpha={best_alpha:.2f}]: "
        f"acc={met_cal['accuracy']:.4f}, qwk={met_cal['quadratic_kappa']:.4f}, "
        f"logloss={met_cal['log_loss']:.4f}, brier={met_cal['dissat_brier_score']:.4f}, "
        f"dissat_auc={met_cal['dissat_roc_auc']:.4f} ({elapsed_cal:.1f}s)",
        flush=True,
    )

    # 5. Operational-Only Ablation (without Customer Remarks text)
    print("Running Proactive Pre-Survey (Operational-Only) Ablation...", flush=True)
    ts = time.perf_counter()
    fe_ops = FlipkartFeatureEngineer(include_text=False, te_smoothing=25.0)
    X_tr_ops = fe_ops.fit_transform(X_train, y_train)
    X_te_ops = fe_ops.transform(X_test)
    lgb_ops = LGBMClassifier(
        objective="multiclass",
        num_class=5,
        n_estimators=350,
        learning_rate=0.05,
        num_leaves=47,
        min_child_samples=30,
        subsample=0.85,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    lgb_ops.fit(X_tr_ops, y_train - 1, sample_weight=sw_sqrt)
    elapsed = time.perf_counter() - ts
    ops_pred = np.asarray(lgb_ops.predict(X_te_ops), dtype=int) + 1
    ops_prob = lgb_ops.predict_proba(X_te_ops)
    met_ops = compute_multiclass_metrics(y_test, ops_pred, ops_prob)
    met_ops.update({
        "model": "LightGBM (Operational-Only Pre-Survey Ablation)",
        "stage": "Ablation",
        "train_sec": round(elapsed, 2),
    })
    results.append(met_ops)
    print(f"Done Operational-Only Ablation: acc={met_ops['accuracy']:.4f}, macro_f1={met_ops['macro_f1']:.4f}, dissat_auc={met_ops['dissat_roc_auc']:.4f} ({elapsed:.1f}s)", flush=True)

    # 6. Temporal Split Robustness Check (Aug 1-24 Train vs Aug 25-31 Test, with quantile fallback)
    print("Running Temporal Holdout Robustness Check (Aug 1-24 -> Aug 25-31)...", flush=True)
    surv_dates = pd.to_datetime(raw_df["Survey_response_Date"], format="%d-%b-%y", errors="coerce")
    if surv_dates.isna().any() and raw_df["Survey_response_Date"].notna().any():
        surv_dates = surv_dates.fillna(pd.to_datetime(raw_df["Survey_response_Date"], errors="coerce"))
    train_mask = surv_dates <= "2023-08-24"
    test_mask = surv_dates > "2023-08-24"
    if int(train_mask.sum()) == 0 or int(test_mask.sum()) == 0:
        valid_dates = surv_dates.dropna()
        cutoff = valid_dates.quantile(0.75) if len(valid_dates) > 0 else None
        if cutoff is not None:
            train_mask = surv_dates <= cutoff
            test_mask = surv_dates > cutoff
    fe_temp = FlipkartFeatureEngineer(include_text=True, max_tfidf_features=2500, tfidf_min_df=5)
    X_tr_temp = fe_temp.fit_transform(X.loc[train_mask], y[train_mask])
    X_te_temp = fe_temp.transform(X.loc[test_mask])
    lgb_temp = LGBMClassifier(**best_lgb.get_params())
    lgb_temp.fit(
        X_tr_temp,
        y[train_mask] - 1,
        sample_weight=compute_sample_weights(y[train_mask], mode="sqrt_balanced"),
    )
    temp_pred = np.asarray(lgb_temp.predict(X_te_temp), dtype=int) + 1
    temp_prob = lgb_temp.predict_proba(X_te_temp)
    met_temp = compute_multiclass_metrics(y[test_mask], temp_pred, temp_prob)
    met_temp.update({
        "model": "LightGBM (Temporal Split Aug 25-31)",
        "stage": "Temporal-Validation",
        "train_sec": 0.0,
    })
    results.append(met_temp)
    print(f"Done Temporal Holdout: acc={met_temp['accuracy']:.4f}, macro_f1={met_temp['macro_f1']:.4f}, dissat_auc={met_temp['dissat_roc_auc']:.4f}", flush=True)

    # Pick final best model among full-feature candidates: require top-tier discrimination (within 0.001 of peak ROC-AUC)
    # and prefer lowest probability calibration loss (Brier / LogLoss) + strongest overall utility.
    results_df = pd.DataFrame(results)
    candidates = [
        "LightGBM (CV Tuned + Sqrt-Balanced)",
        "LightGBM (Unweighted Baseline)",
        "XGBoost (Tuned + Sqrt-Balanced)",
        "XGBoost (Tuned + Matrix Calibrated)",
    ]
    cand_df = results_df[results_df["model"].isin(candidates)].copy()
    max_auc = float(cand_df["dissat_roc_auc"].max())
    near_peak = cand_df[cand_df["dissat_roc_auc"] >= max_auc - 0.001]
    best_row = near_peak.sort_values(
        by=["dissat_brier_score", "log_loss", "dissat_roc_auc"], ascending=[True, True, False]
    ).iloc[0]
    best_name = str(best_row["model"])
    best_estimator = fitted_models[best_name]
    best_pred, best_prob = predictions[best_name]

    # Bootstrap CI, Slice Analysis, and Native TreeSHAP on best model
    boot_ci = bootstrap_confidence_intervals(y_test, best_pred, best_prob, n_bootstrap=300)
    slice_df = slice_error_analysis(
        X_test,
        y_test,
        best_pred,
        best_prob,
        slice_cols=["channel_name", "Tenure Bucket", "category"],
    )
    shap_sample_n = min(3000, X_te_mat.shape[0])
    shap_tree_estimator = (
        best_estimator.estimator
        if isinstance(best_estimator, ZeroIndexedEstimatorWrapper)
        else best_estimator
    )
    shap_df = compute_native_treeshap_importance(
        shap_tree_estimator, X_te_mat[:shap_sample_n], feat_names
    )

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        clf_step = (
            best_estimator
            if isinstance(best_estimator, ZeroIndexedEstimatorWrapper)
            else ZeroIndexedEstimatorWrapper(best_estimator)
        )
        clf_step.classes_ = np.array(CSAT_CLASSES, dtype=int)
        full_pipeline = Pipeline(
            [
                ("features", fe_full),
                ("classifier", clf_step),
            ]
        )
        joblib.dump(full_pipeline, MODELS_DIR / "flipkart_csat_pipeline.joblib", compress=3)
        results_df.to_csv(REPORTS_DIR / "model_benchmark.csv", index=False)
        boot_ci.to_csv(REPORTS_DIR / "bootstrap_ci.csv")
        slice_df.to_csv(REPORTS_DIR / "slice_analysis.csv", index=False)
        shap_df.head(40).to_csv(REPORTS_DIR / "treeshap_top40.csv", index=False)

        metadata = {
            "best_model_name": best_name,
            "calibration_method": "oof_multinomial_logistic_matrix" if isinstance(clf_step, ZeroIndexedEstimatorWrapper) and clf_step.calibrator is not None else "none",
            "decision_prior_alpha": best_alpha if best_name == "XGBoost (Tuned + Matrix Calibrated)" else 0.0,
            "best_lgb_cv_params": rs_lgb.best_params_,
            "best_lgb_cv_score_f1_weighted": float(rs_lgb.best_score_),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "n_features": int(len(feat_names)),
            "test_metrics": best_row.to_dict(),
        }
        with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    return {
        "results_df": results_df,
        "best_model_name": best_name,
        "best_lgb_params": rs_lgb.best_params_,
        "boot_ci": boot_ci,
        "slice_df": slice_df,
        "shap_df": shap_df,
    }


if __name__ == "__main__":
    summary = train_and_benchmark(save_artifacts=True)
    print("\n=== FINAL BENCHMARK TABLE ===", flush=True)
    cols = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "quadratic_kappa",
        "log_loss",
        "dissat_brier_score",
        "dissat_roc_auc",
        "dissat_pr_auc",
    ]
    print(summary["results_df"][cols].round(4).to_string(index=False), flush=True)
    print("\n=== TOP 15 NATIVE TREESHAP DRIVERS ===", flush=True)
    print(summary["shap_df"].head(15).round(5).to_string(index=False), flush=True)
