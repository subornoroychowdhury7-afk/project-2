"""Zero-leakage feature engineering, OOF Bayesian target encoding, and sklearn pipeline."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.config import (
    HIGH_CARDINALITY_NOMINALS,
    LOW_CARDINALITY_NOMINALS,
    RANDOM_STATE,
    TENURE_ORDER,
)
from src.data_cleaning import clean_base_dataframe
from src.text_preprocessing import extract_text_meta_features


class OutOfFoldBayesianEncoder(BaseEstimator, TransformerMixin):
    """Leakage-free smoothed target and frequency encoder for high-cardinality columns.

    During `fit_transform(X, y)`:
    - Computes out-of-fold smoothed mean CSAT and smoothed satisfaction rate (CSAT >= 4)
      using internal StratifiedKFold so each training row only sees statistics from the
      other folds.
    - Stores global smoothed maps learned across all training rows for `transform(X_test)`.
    """

    def __init__(
        self,
        cols: List[str],
        smoothing: float = 25.0,
        n_splits: int = 5,
        random_state: int = RANDOM_STATE,
        sat_threshold: float = 4.0,
    ) -> None:
        self.cols = cols
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state
        self.sat_threshold = sat_threshold

    @staticmethod
    def _normalize_key_series(series: pd.Series) -> pd.Series:
        """Normalize categorical keys consistently across fit, OOF, and inference."""
        return (
            series.astype("string")
            .fillna("Missing")
            .str.strip()
            .replace(
                {
                    "": "Missing",
                    "nan": "Missing",
                    "NaN": "Missing",
                    "None": "Missing",
                    "none": "Missing",
                    "NA": "Missing",
                    "N/A": "Missing",
                    "NULL": "Missing",
                    "null": "Missing",
                }
            )
            .astype(str)
        )

    def _validate_columns(self, X: pd.DataFrame) -> None:
        missing = [c for c in self.cols if c not in X.columns]
        if missing:
            raise ValueError(
                f"OutOfFoldBayesianEncoder missing required column(s): {missing}"
            )

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "OutOfFoldBayesianEncoder":
        if y is None:
            raise ValueError("Target y is required to fit OutOfFoldBayesianEncoder.")
        if len(X) == 0:
            raise ValueError("Input X must be non-empty when fitting OutOfFoldBayesianEncoder.")
        y_arr = np.asarray(y, dtype=np.float64)
        if len(X) != len(y_arr):
            raise ValueError(
                f"X and y length mismatch: len(X)={len(X)} vs len(y)={len(y_arr)}."
            )
        self._validate_columns(X)

        # Support 1-5 CSAT scale cleanly without failing when class 5 is absent in a fold/subset;
        # only shift threshold to 3.0 if target is explicitly 0-indexed (contains 0).
        sat_cutoff = float(self.sat_threshold - 1.0) if np.any(y_arr == 0) else float(self.sat_threshold)
        y_sat = (y_arr >= sat_cutoff).astype(np.float64)
        self.sat_cutoff_ = sat_cutoff
        self.global_mean_ = float(np.mean(y_arr))
        self.global_sat_ = float(np.mean(y_sat))
        self.n_rows_ = float(len(X))

        self.mean_maps_: Dict[str, Dict[str, float]] = {}
        self.sat_maps_: Dict[str, Dict[str, float]] = {}
        self.freq_maps_: Dict[str, Dict[str, float]] = {}

        for col in self.cols:
            s = self._normalize_key_series(X[col])
            stats = (
                pd.DataFrame({"key": s, "y": y_arr, "sat": y_sat})
                .groupby("key", sort=False)
                .agg(cnt=("y", "count"), mean_y=("y", "mean"), mean_sat=("sat", "mean"))
            )
            w = stats["cnt"] / (stats["cnt"] + self.smoothing)
            smooth_mean = w * stats["mean_y"] + (1.0 - w) * self.global_mean_
            smooth_sat = w * stats["mean_sat"] + (1.0 - w) * self.global_sat_
            self.mean_maps_[col] = smooth_mean.to_dict()
            self.sat_maps_[col] = smooth_sat.to_dict()
            self.freq_maps_[col] = (stats["cnt"] / self.n_rows_).to_dict()
        return self

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        self.fit(X, y)
        y_arr = np.asarray(y, dtype=np.float64)
        y_sat = (y_arr >= self.sat_cutoff_).astype(np.float64)

        out = pd.DataFrame(index=X.index)
        y_strat = np.asarray(y, dtype=np.int64)
        _, counts = np.unique(y_strat, return_counts=True)
        effective_splits = min(self.n_splits, int(counts.min()))
        if effective_splits < 2:
            return self.transform(X)

        skf = StratifiedKFold(
            n_splits=effective_splits, shuffle=True, random_state=self.random_state
        )

        for col in self.cols:
            s = self._normalize_key_series(X[col])
            oof_mean = np.full(len(X), self.global_mean_, dtype=np.float32)
            oof_sat = np.full(len(X), self.global_sat_, dtype=np.float32)

            for tr_idx, val_idx in skf.split(np.zeros(len(X)), y_strat):
                tr_df = pd.DataFrame(
                    {"key": s.iloc[tr_idx].to_numpy(), "y": y_arr[tr_idx], "sat": y_sat[tr_idx]}
                )
                stats = tr_df.groupby("key", sort=False).agg(
                    cnt=("y", "count"), mean_y=("y", "mean"), mean_sat=("sat", "mean")
                )
                w = stats["cnt"] / (stats["cnt"] + self.smoothing)
                tr_prior_m = float(y_arr[tr_idx].mean())
                tr_prior_s = float(y_sat[tr_idx].mean())
                m_map = (w * stats["mean_y"] + (1.0 - w) * tr_prior_m).to_dict()
                s_map = (w * stats["mean_sat"] + (1.0 - w) * tr_prior_s).to_dict()

                val_keys = s.iloc[val_idx]
                oof_mean[val_idx] = val_keys.map(m_map).fillna(tr_prior_m).to_numpy()
                oof_sat[val_idx] = val_keys.map(s_map).fillna(tr_prior_s).to_numpy()

            out[f"{col}_te_mean"] = oof_mean
            out[f"{col}_te_sat"] = oof_sat
            out[f"{col}_freq"] = (
                s.map(self.freq_maps_[col]).fillna(0.0).astype(np.float32).to_numpy()
            )
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(
            self, ["mean_maps_", "sat_maps_", "freq_maps_", "global_mean_", "global_sat_"]
        )
        self._validate_columns(X)
        out = pd.DataFrame(index=X.index)
        for col in self.cols:
            s = self._normalize_key_series(X[col])
            out[f"{col}_te_mean"] = (
                s.map(self.mean_maps_[col]).fillna(self.global_mean_).astype(np.float32)
            )
            out[f"{col}_te_sat"] = (
                s.map(self.sat_maps_[col]).fillna(self.global_sat_).astype(np.float32)
            )
            out[f"{col}_freq"] = (
                s.map(self.freq_maps_[col]).fillna(0.0).astype(np.float32)
            )
        return out


class FlipkartFeatureEngineer(BaseEstimator, TransformerMixin):
    """End-to-end leakage-free feature transformer combining operational + NLP features.

    Parameters:
        include_text: Whether to include Customer Remarks NLP + TF-IDF features.
            Set False for the Proactive Pre-Survey Operational-Only ablation benchmark.
        max_tfidf_features: Maximum vocabulary size for unigram+bigram TF-IDF.
        tfidf_min_df: Minimum document frequency for TF-IDF terms.
        te_smoothing: Bayesian smoothing weight for high-cardinality target encoding.
    """

    NUMERIC_BASE_COLS = [
        "Item_price",
        "log1p_item_price",
        "response_time_minutes",
        "log1p_response_time",
        "order_to_issue_hours",
        "log1p_order_to_issue_hours",
        "reported_hour",
        "reported_dayofweek",
        "reported_is_weekend",
        "reported_day",
        "responded_hour",
        "is_responded_midnight",
        "is_negative_response_artifact",
        "is_fast_response_5m",
        "is_slow_response_60m",
        "has_order_id",
        "has_order_metadata",
        "has_connected_handling_time",
    ]

    TEXT_META_COLS = [
        "has_customer_remarks",
        "remarks_char_len",
        "remarks_log1p_len",
        "remarks_word_count",
        "remarks_avg_word_len",
        "remarks_qmark_count",
        "remarks_excl_count",
        "remarks_digit_flag",
        "remarks_upper_ratio",
        "lex_pos_count",
        "lex_neg_count",
        "lex_negation_count",
        "lex_polarity_score",
    ]

    def __init__(
        self,
        include_text: bool = True,
        max_tfidf_features: int = 2500,
        tfidf_min_df: int = 5,
        te_smoothing: float = 25.0,
        te_n_splits: int = 5,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.include_text = include_text
        self.max_tfidf_features = max_tfidf_features
        self.tfidf_min_df = tfidf_min_df
        self.te_smoothing = te_smoothing
        self.te_n_splits = te_n_splits
        self.random_state = random_state

    def _prepare_clean(self, X: pd.DataFrame) -> pd.DataFrame:
        # Reset temporary index so duplicate/misaligned caller indices never raise InvalidIndexError,
        # and drop any pre-existing derived text columns to guarantee no duplicate column names.
        cleaned = clean_base_dataframe(X).reset_index(drop=True)
        if self.include_text:
            text_meta = extract_text_meta_features(cleaned["Customer Remarks"]).reset_index(drop=True)
            overlap = [c for c in text_meta.columns if c in cleaned.columns]
            if overlap:
                cleaned = cleaned.drop(columns=overlap)
            cleaned = pd.concat([cleaned, text_meta], axis=1)
        return cleaned

    def _assemble_dense_matrix(
        self,
        cleaned: pd.DataFrame,
        te_df: pd.DataFrame,
        fit: bool,
    ) -> Tuple[np.ndarray, List[str]]:
        num_cols = list(self.NUMERIC_BASE_COLS)
        if self.include_text:
            num_cols.extend(self.TEXT_META_COLS)

        base_num = cleaned[num_cols].reset_index(drop=True)
        te_clean = te_df.reset_index(drop=True)
        num_df = pd.concat([base_num, te_clean], axis=1)
        # Add missingness flags for imputed continuous features
        num_df["item_price_was_missing"] = cleaned["Item_price"].isna().astype(np.int8)
        num_df["response_time_was_missing"] = cleaned["response_time_minutes"].isna().astype(np.int8)
        num_df["order_lag_was_missing"] = cleaned["order_to_issue_hours"].isna().astype(np.int8)

        # Winsorize continuous raw outliers using training 1st-99th percentiles
        clip_cols = ["Item_price", "response_time_minutes", "order_to_issue_hours"]
        if fit:
            self.clip_bounds_: Dict[str, Tuple[float, float]] = {}
            for col in clip_cols:
                valid = num_df[col].dropna()
                if len(valid) > 0:
                    lo, hi = float(np.percentile(valid, 1)), float(np.percentile(valid, 99))
                else:
                    lo, hi = 0.0, 0.0
                self.clip_bounds_[col] = (lo, hi)

        for col, (lo, hi) in self.clip_bounds_.items():
            num_df[col] = num_df[col].clip(lower=lo, upper=hi)

        # Recompute log1p columns consistently after clipping
        num_df["log1p_item_price"] = np.log1p(np.clip(num_df["Item_price"], 0, None))
        num_df["log1p_response_time"] = np.log1p(
            np.clip(num_df["response_time_minutes"], 0, None)
        )
        num_df["log1p_order_to_issue_hours"] = np.log1p(
            np.clip(num_df["order_to_issue_hours"], 0, None)
        )

        # Ordinal encoding for Tenure Bucket
        tenure_vals = cleaned[["Tenure Bucket"]].copy()
        if fit:
            self.ordinal_enc_ = OrdinalEncoder(
                categories=[TENURE_ORDER],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            tenure_enc = self.ordinal_enc_.fit_transform(tenure_vals)
        else:
            tenure_enc = self.ordinal_enc_.transform(tenure_vals)
        num_df["tenure_ordinal"] = tenure_enc.ravel().astype(np.float32)

        # Impute & scale numerical + TE + ordinal block
        num_feature_names = list(num_df.columns)
        if fit:
            self.num_imputer_ = SimpleImputer(strategy="median")
            self.num_scaler_ = StandardScaler()
            num_imp = self.num_imputer_.fit_transform(num_df)
            num_scaled = self.num_scaler_.fit_transform(num_imp)
        else:
            num_imp = self.num_imputer_.transform(num_df)
            num_scaled = self.num_scaler_.transform(num_imp)

        # One-hot encode low-cardinality nominals
        nom_df = cleaned[LOW_CARDINALITY_NOMINALS]
        if fit:
            self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            ohe_arr = self.ohe_.fit_transform(nom_df)
        else:
            ohe_arr = self.ohe_.transform(nom_df)

        ohe_names = list(self.ohe_.get_feature_names_out(LOW_CARDINALITY_NOMINALS))
        dense_arr = np.hstack([num_scaled, ohe_arr]).astype(np.float32)
        dense_names = num_feature_names + ohe_names
        return dense_arr, dense_names

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FlipkartFeatureEngineer":
        if y is None:
            raise ValueError("Target y is required to fit FlipkartFeatureEngineer.")
        self.fit_transform(X, y)
        return self

    def fit_transform(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> sparse.csr_matrix:
        if y is None:
            raise ValueError("Target y is required for fit_transform.")
        cleaned = self._prepare_clean(X)
        self.target_encoder_ = OutOfFoldBayesianEncoder(
            cols=HIGH_CARDINALITY_NOMINALS,
            smoothing=self.te_smoothing,
            n_splits=getattr(self, "te_n_splits", 5),
            random_state=getattr(self, "random_state", RANDOM_STATE),
        )
        te_df = self.target_encoder_.fit_transform(cleaned, y)
        dense_arr, dense_names = self._assemble_dense_matrix(cleaned, te_df, fit=True)
        self.dense_feature_names_ = dense_names

        if self.include_text:
            self.tfidf_ = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=self.tfidf_min_df,
                max_features=self.max_tfidf_features,
                sublinear_tf=True,
                dtype=np.float32,
            )
            tfidf_mat = self.tfidf_.fit_transform(cleaned["cleaned_remarks"])
            tfidf_names = [f"tfidf_{t}" for t in self.tfidf_.get_feature_names_out()]
            self.feature_names_ = dense_names + tfidf_names
            return sparse.hstack([sparse.csr_matrix(dense_arr), tfidf_mat], format="csr")

        self.tfidf_ = None
        self.feature_names_ = dense_names
        return sparse.csr_matrix(dense_arr)

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        check_is_fitted(
            self,
            ["target_encoder_", "num_imputer_", "num_scaler_", "ohe_", "feature_names_"],
        )
        cleaned = self._prepare_clean(X)
        te_df = self.target_encoder_.transform(cleaned)
        dense_arr, _ = self._assemble_dense_matrix(cleaned, te_df, fit=False)

        if self.include_text and self.tfidf_ is not None:
            tfidf_mat = self.tfidf_.transform(cleaned["cleaned_remarks"])
            return sparse.hstack([sparse.csr_matrix(dense_arr), tfidf_mat], format="csr")

        return sparse.csr_matrix(dense_arr)

    def get_feature_names_out(self) -> List[str]:
        """Return ordered feature names matching transformed matrix columns."""
        check_is_fitted(self, ["feature_names_"])
        return list(self.feature_names_)
