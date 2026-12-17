"""Data ingestion, validation, datetime anomaly repair, and base cleaning."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import DATA_PATH, REQUIRED_COLUMNS, TARGET_COL

logger = logging.getLogger(__name__)


def load_raw_data(
    filepath: Path | str = DATA_PATH,
    require_target: bool = True,
) -> pd.DataFrame:
    """Load Customer_support_data.csv with schema validation.

    Args:
        filepath: Path to the CSV file.
        require_target: Whether to enforce presence of CSAT Score column.

    Returns:
        Validated raw DataFrame.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    df = pd.read_csv(path, low_memory=False)
    expected = REQUIRED_COLUMNS if require_target else [
        c for c in REQUIRED_COLUMNS if c != TARGET_COL
    ]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        logger.info("Dropping %d exact duplicate rows.", dup_count)
        df = df.drop_duplicates().reset_index(drop=True)

    return df


def _parse_datetime_series(series: pd.Series, dayfirst: bool = True) -> pd.Series:
    """Parse datetime series safely across pandas 2.x/3.x and mixed ISO/DD-MM inputs."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    s = series.astype("string")
    if dayfirst:
        iso_mask = s.str.match(r"^\s*\d{4}-\d{2}-\d{2}", na=False)
        if iso_mask.any():
            parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
            parsed.loc[iso_mask] = pd.to_datetime(s.loc[iso_mask], format="mixed", dayfirst=False, errors="coerce")
            non_iso = ~iso_mask
            if non_iso.any():
                parsed.loc[non_iso] = pd.to_datetime(s.loc[non_iso], dayfirst=True, errors="coerce")
            return parsed
    return pd.to_datetime(s, dayfirst=dayfirst, errors="coerce")


def _nonempty_string_mask(series: pd.Series) -> pd.Series:
    """Return boolean mask identifying non-null, non-whitespace strings."""
    cleaned = series.astype("string").str.strip()
    return cleaned.notna() & (cleaned != "") & (~cleaned.str.lower().isin({"nan", "none", "null"}))


def repair_and_extract_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps, repair mixed MM/DD order dates, and handle midnight artifacts.

    Key data-quality findings encoded here:
    1. ~58 rows in `order_date_time` (e.g., '08/11/2023 18:20' for an Aug 27 ticket)
       use MM/DD/YYYY instead of DD/MM/YYYY, causing dayfirst=True to place orders in
       the future relative to `Issue_reported at`. We detect `order_dt > reported_dt`
       and re-parse those entries with `dayfirst=False`.
    2. ~3,442 rows (predominantly 2023-08-28) have `issue_responded` ending in `00:00`
       without a clock timestamp, producing artificial negative response durations on
       3,128 rows. We preserve `is_responded_midnight` and `is_negative_response_artifact`
       flags and mask negative durations to NaN rather than distorting numeric features.
    """
    out = df.copy()

    rep_dt = _parse_datetime_series(out["Issue_reported at"], dayfirst=True)
    res_dt = _parse_datetime_series(out["issue_responded"], dayfirst=True)
    surv_raw = (
        out["Survey_response_Date"]
        if "Survey_response_Date" in out.columns
        else pd.Series(pd.NA, index=out.index, dtype="string")
    )
    surv_dt = pd.to_datetime(surv_raw, format="%d-%b-%y", errors="coerce")
    if surv_dt.isna().any() and surv_raw.notna().any():
        fallback_surv = pd.to_datetime(surv_raw, errors="coerce")
        surv_dt = surv_dt.fillna(fallback_surv)

    ord_raw = (
        out["order_date_time"]
        if "order_date_time" in out.columns
        else pd.Series(pd.NA, index=out.index, dtype="string")
    )
    ord_dt = _parse_datetime_series(ord_raw, dayfirst=True)
    future_ord_mask = ord_dt.notna() & rep_dt.notna() & (ord_dt > rep_dt)
    if future_ord_mask.any() and "order_date_time" in out.columns:
        reparsed_mmdd = _parse_datetime_series(
            out.loc[future_ord_mask, "order_date_time"], dayfirst=False
        )
        ord_dt.loc[future_ord_mask] = reparsed_mmdd
        still_future = ord_dt.notna() & rep_dt.notna() & (ord_dt > rep_dt)
        if still_future.any():
            ord_dt.loc[still_future] = pd.NaT

    raw_resp_min = (res_dt - rep_dt).dt.total_seconds() / 60.0
    is_resp_midnight = (
        res_dt.notna() & (res_dt.dt.hour == 0) & (res_dt.dt.minute == 0)
    ).astype(np.int8)
    is_neg_resp_artifact = (raw_resp_min < 0).fillna(False).astype(np.int8)

    valid_resp_min = np.where(raw_resp_min >= 0, raw_resp_min, np.nan)
    order_to_issue_hrs = (rep_dt - ord_dt).dt.total_seconds() / 3600.0
    order_to_issue_hrs = np.where(order_to_issue_hrs >= 0, order_to_issue_hrs, np.nan)

    out["reported_dt"] = rep_dt
    out["responded_dt"] = res_dt
    out["survey_dt"] = surv_dt
    out["order_dt"] = ord_dt

    out["reported_hour"] = rep_dt.dt.hour.fillna(12).astype(np.int16)
    out["reported_dayofweek"] = rep_dt.dt.day_of_week.fillna(0).astype(np.int8)
    out["reported_is_weekend"] = (out["reported_dayofweek"] >= 5).astype(np.int8)
    out["reported_day"] = rep_dt.dt.day.fillna(15).astype(np.int16)
    out["responded_hour"] = res_dt.dt.hour.fillna(12).astype(np.int16)

    out["is_responded_midnight"] = is_resp_midnight
    out["is_negative_response_artifact"] = is_neg_resp_artifact
    out["response_time_minutes"] = valid_resp_min.astype(np.float64)
    out["log1p_response_time"] = np.log1p(
        np.clip(out["response_time_minutes"], a_min=0, a_max=None)
    )
    out["order_to_issue_hours"] = order_to_issue_hrs.astype(np.float64)
    out["log1p_order_to_issue_hours"] = np.log1p(
        np.clip(out["order_to_issue_hours"], a_min=0, a_max=None)
    )

    return out


def clean_base_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean strings, encode missingness flags, normalize item prices, and parse dates.

    Missingness itself is highly informative in this dataset (e.g., non-order tickets
    lack order metadata, and dissatisfied customers leave remarks at nearly 2x the rate).
    We preserve explicit binary missingness indicators before downstream imputation.
    """
    out = repair_and_extract_datetimes(df)

    # Explicit structural missingness indicators (computed before filling)
    remarks_s = (
        out["Customer Remarks"]
        if "Customer Remarks" in out.columns
        else pd.Series(pd.NA, index=out.index, dtype="string")
    )
    order_id_s = (
        out["Order_id"]
        if "Order_id" in out.columns
        else pd.Series(pd.NA, index=out.index, dtype="string")
    )
    order_dt_s = (
        out["order_date_time"]
        if "order_date_time" in out.columns
        else pd.Series(pd.NA, index=out.index, dtype="string")
    )
    handle_s = (
        out["connected_handling_time"]
        if "connected_handling_time" in out.columns
        else pd.Series(np.nan, index=out.index, dtype="float64")
    )

    out["has_customer_remarks"] = _nonempty_string_mask(remarks_s).astype(np.int8)
    out["has_order_id"] = _nonempty_string_mask(order_id_s).astype(np.int8)
    out["has_order_metadata"] = _nonempty_string_mask(order_dt_s).astype(np.int8)
    out["has_connected_handling_time"] = handle_s.notna().astype(np.int8)
    if "Customer Remarks" not in out.columns:
        out["Customer Remarks"] = remarks_s
    if "connected_handling_time" not in out.columns:
        out["connected_handling_time"] = handle_s

    # Clean string columns safely (cast via pandas StringDtype first to avoid object/NaN coercion warnings)
    str_cols: Iterable[str] = [
        "channel_name",
        "category",
        "Sub-category",
        "Product_category",
        "Agent_name",
        "Supervisor",
        "Manager",
        "Tenure Bucket",
        "Agent Shift",
    ]
    null_tokens = {
        "": "Missing",
        "nan": "Missing",
        "NaN": "Missing",
        "None": "Missing",
        "none": "Missing",
        "NA": "Missing",
        "na": "Missing",
        "N/A": "Missing",
        "n/a": "Missing",
        "NULL": "Missing",
        "null": "Missing",
        "missing": "Missing",
    }
    for col in str_cols:
        if col in out.columns:
            out[col] = (
                out[col]
                .astype("string")
                .fillna("Missing")
                .str.strip()
                .replace(null_tokens)
                .astype(str)
            )
        else:
            out[col] = "Missing"

    if "Customer_City" in out.columns:
        out["Customer_City"] = (
            out["Customer_City"]
            .astype("string")
            .fillna("Missing")
            .str.strip()
            .str.upper()
            .replace(
                {
                    "": "Missing",
                    "NAN": "Missing",
                    "NONE": "Missing",
                    "NA": "Missing",
                    "N/A": "Missing",
                    "NULL": "Missing",
                    "MISSING": "Missing",
                }
            )
            .astype(str)
        )
    else:
        out["Customer_City"] = "Missing"

    out["Customer Remarks"] = out["Customer Remarks"].astype("string").fillna("").astype(str)

    # Item price cleanup: coerce numeric, keep non-negative, add log1p feature
    price_s = (
        out["Item_price"]
        if "Item_price" in out.columns
        else pd.Series(np.nan, index=out.index, dtype="float64")
    )
    out["Item_price"] = pd.to_numeric(price_s, errors="coerce")
    out.loc[out["Item_price"] < 0, "Item_price"] = np.nan
    out["log1p_item_price"] = np.log1p(out["Item_price"])

    # SLA response tier indicators (NaN preserves missingness during EDA; 0 during ML)
    out["is_fast_response_5m"] = (out["response_time_minutes"] <= 5).astype(np.int8)
    out["is_slow_response_60m"] = (out["response_time_minutes"] > 60).astype(np.int8)

    return out
