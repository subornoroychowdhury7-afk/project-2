"""Unit and integration tests for Flipkart CSAT cleaning, NLP, feature engineering, and inference."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression

from src.config import MODELS_DIR
from src.data_cleaning import clean_base_dataframe, repair_and_extract_datetimes
from src.evaluate import bootstrap_confidence_intervals
from src.feature_engineering import FlipkartFeatureEngineer, OutOfFoldBayesianEncoder
from src.predict import CSATPredictor
from src.text_preprocessing import extract_text_meta_features, normalize_token, preprocess_remark
from src.wrappers import ZeroIndexedEstimatorWrapper


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Unique id": "id-1",
                "channel_name": "Inbound",
                "category": "Returns",
                "Sub-category": "Reverse Pickup Enquiry",
                "Customer Remarks": "Very good service!!",
                "Order_id": "ord-1",
                "order_date_time": "08/11/2023 18:20",  # MM/DD artifact relative to 27/08
                "Issue_reported at": "27/08/2023 17:48",
                "issue_responded": "27/08/2023 17:52",
                "Survey_response_Date": "27-Aug-23",
                "Customer_City": "Mumbai",
                "Product_category": "Electronics",
                "Item_price": 1299.0,
                "connected_handling_time": np.nan,
                "Agent_name": "Agent Alpha",
                "Supervisor": "Sup One",
                "Manager": "John Smith",
                "Tenure Bucket": ">90",
                "Agent Shift": "Morning",
                "CSAT Score": 5,
            },
            {
                "Unique id": "id-2",
                "channel_name": "Email",
                "category": "Order Related",
                "Sub-category": "Delayed",
                "Customer Remarks": "It's not good, pathetic delay http://x.in 999",
                "Order_id": np.nan,
                "order_date_time": np.nan,
                "Issue_reported at": "28/08/2023 16:07",
                "issue_responded": "28/08/2023 00:00",  # Midnight truncation artifact
                "Survey_response_Date": "28-Aug-23",
                "Customer_City": np.nan,
                "Product_category": np.nan,
                "Item_price": np.nan,
                "connected_handling_time": np.nan,
                "Agent_name": "Agent Beta",
                "Supervisor": "Sup Two",
                "Manager": "Emily Chen",
                "Tenure Bucket": "On Job Training",
                "Agent Shift": "Evening",
                "CSAT Score": 1,
            },
            {
                "Unique id": "id-3",
                "channel_name": "Outcall",
                "category": "Product Queries",
                "Sub-category": "Product Specific Information",
                "Customer Remarks": np.nan,
                "Order_id": "ord-3",
                "order_date_time": "15/08/2023 10:00",
                "Issue_reported at": "20/08/2023 10:00",
                "issue_responded": "20/08/2023 10:25",
                "Survey_response_Date": "20-Aug-23",
                "Customer_City": "Pune",
                "Product_category": "Mobile",
                "Item_price": 15999.0,
                "connected_handling_time": 320.0,
                "Agent_name": "Agent Alpha",
                "Supervisor": "Sup One",
                "Manager": "John Smith",
                "Tenure Bucket": "31-60",
                "Agent Shift": "Split",
                "CSAT Score": 4,
            },
            {
                "Unique id": "id-4",
                "channel_name": "Inbound",
                "category": "Cancellation",
                "Sub-category": "Seller Cancelled Order",
                "Customer Remarks": "Worst experience ever??",
                "Order_id": "ord-4",
                "order_date_time": "14/08/2023 09:00",
                "Issue_reported at": "19/08/2023 11:00",
                "issue_responded": "19/08/2023 14:30",
                "Survey_response_Date": "19-Aug-23",
                "Customer_City": "Delhi",
                "Product_category": "Furniture",
                "Item_price": 8499.0,
                "connected_handling_time": np.nan,
                "Agent_name": "Agent Gamma",
                "Supervisor": "Sup Two",
                "Manager": "Emily Chen",
                "Tenure Bucket": "0-30",
                "Agent Shift": "Afternoon",
                "CSAT Score": 2,
            },
            {
                "Unique id": "id-5",
                "channel_name": "Inbound",
                "category": "Refund Related",
                "Sub-category": "Refund Enquiry",
                "Customer Remarks": "ok fine",
                "Order_id": np.nan,
                "order_date_time": np.nan,
                "Issue_reported at": "21/08/2023 12:00",
                "issue_responded": "21/08/2023 12:15",
                "Survey_response_Date": "21-Aug-23",
                "Customer_City": np.nan,
                "Product_category": np.nan,
                "Item_price": np.nan,
                "connected_handling_time": np.nan,
                "Agent_name": "Agent Beta",
                "Supervisor": "Sup Two",
                "Manager": "Emily Chen",
                "Tenure Bucket": "61-90",
                "Agent Shift": "Night",
                "CSAT Score": 3,
            },
        ]
    )


def test_datetime_repair_and_midnight_artifact() -> None:
    df = _make_sample_df()
    repaired = repair_and_extract_datetimes(df)

    # Row 0 had '08/11/2023 18:20' with reported '27/08/2023 17:48' -> Aug 11, not Nov 8
    assert repaired.loc[0, "order_dt"].month == 8
    assert repaired.loc[0, "order_dt"].day == 11
    assert repaired.loc[0, "order_to_issue_hours"] > 0

    # Row 1 had midnight-truncated issue_responded yielding negative raw duration
    assert repaired.loc[1, "is_responded_midnight"] == 1
    assert repaired.loc[1, "is_negative_response_artifact"] == 1
    assert np.isnan(repaired.loc[1, "response_time_minutes"])


def test_negation_aware_text_preprocessing() -> None:
    cleaned = preprocess_remark("It's not good, pathetic delay http://x.in 999 goooood thnx")
    assert "not" in cleaned.split()
    assert "good" in cleaned.split()
    assert "thank" in cleaned.split()
    assert "http" not in cleaned
    assert "999" not in cleaned

    # Morphological safety guards on -ly, -ed, and doubled consonants
    assert normalize_token("reply") == "reply"
    assert normalize_token("speed") == "speed"
    assert normalize_token("exceed") == "exceed"
    assert normalize_token("early") == "early"
    assert normalize_token("called") == "call"
    assert normalize_token("missed") == "miss"
    assert normalize_token("cancelled") == "cancel"
    assert normalize_token("shipping") == "ship"
    assert normalize_token("happily") == "happy"

    meta = extract_text_meta_features(
        pd.Series(["It's not good!!", "Very good helpful??"])
    )
    assert meta.loc[0, "lex_neg_count"] >= 2  # "not good" flips negative
    assert meta.loc[0, "lex_negation_count"] == 1
    assert meta.loc[1, "lex_pos_count"] >= 2
    assert meta.loc[1, "remarks_qmark_count"] == 2

    # All-NaN float64 Series edge case
    nan_meta = extract_text_meta_features(pd.Series([np.nan, np.nan], dtype="float64"))
    assert len(nan_meta) == 2
    assert (nan_meta["remarks_char_len"] == 0).all()

    # Mobile curly-apostrophe contractions preserve negation words
    curly = preprocess_remark("It\u2019s not resolved and don\u2019t delay")
    assert "not" in curly.split()
    curly_meta = extract_text_meta_features(pd.Series(["It\u2019s not good"]))
    assert curly_meta.loc[0, "lex_negation_count"] == 1
    assert curly_meta.loc[0, "lex_neg_count"] >= 2


def test_clean_base_dataframe_minimal_schema_and_all_nan_cols() -> None:
    minimal = pd.DataFrame(
        [
            {
                "channel_name": "Inbound",
                "category": "Returns",
                "Sub-category": "Reverse Pickup Enquiry",
                "Issue_reported at": "27/08/2023 17:48",
                "issue_responded": "27/08/2023 17:52",
                "Customer_City": np.nan,
                "Product_category": np.nan,
                "Agent_name": "Agent Alpha",
                "Supervisor": "Sup One",
                "Manager": "John Smith",
                "Tenure Bucket": ">90",
                "Agent Shift": "Morning",
            }
        ]
    )
    cleaned = clean_base_dataframe(minimal)
    assert cleaned.loc[0, "Customer_City"] == "Missing"
    assert cleaned.loc[0, "Product_category"] == "Missing"
    assert cleaned.loc[0, "has_order_id"] == 0
    assert cleaned.loc[0, "has_customer_remarks"] == 0
    assert np.isnan(cleaned.loc[0, "Item_price"])

    # Whitespace-only remarks/order metadata must produce 0 indicators just like NaN,
    # and ISO-8601 dates must parse without pandas UserWarning
    ws_iso = minimal.copy()
    ws_iso["Customer Remarks"] = "   "
    ws_iso["Order_id"] = "  "
    ws_iso["Issue_reported at"] = "2023-08-27 17:48:00"
    ws_iso["issue_responded"] = "2023-08-27 17:52:00"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error", UserWarning)
        cleaned_ws = clean_base_dataframe(ws_iso)
    assert len(caught) == 0
    assert cleaned_ws.loc[0, "has_customer_remarks"] == 0
    assert cleaned_ws.loc[0, "has_order_id"] == 0
    assert cleaned_ws.loc[0, "response_time_minutes"] == pytest.approx(4.0)


def test_oof_encoder_sat_cutoff_and_wrapper_decision_weights() -> None:
    df_small = _make_sample_df().iloc[[0, 1, 3, 4]].copy()  # classes {5, 1, 2, 3} -> drop row 0 for {1,2,3,4}
    df_no5 = _make_sample_df().iloc[[1, 2, 3, 4]].copy()
    train_no5 = pd.concat([df_no5] * 2, ignore_index=True)
    enc = OutOfFoldBayesianEncoder(cols=["Agent_name"], n_splits=2)
    enc.fit(train_no5.drop(columns=["CSAT Score"]), train_no5["CSAT Score"])
    assert enc.sat_cutoff_ == 4.0

    # Wrapper calibration + decision weights unit check
    rng = np.random.default_rng(42)
    X_dummy = rng.normal(size=(40, 4))
    y_dummy = np.tile(np.array([1, 2, 3, 4, 5]), 8)
    base_lr = LogisticRegression(max_iter=200, random_state=42)
    base_lr.fit(X_dummy, y_dummy - 1)
    cal = LogisticRegression(max_iter=200, random_state=42)
    cal.fit(np.log(np.clip(base_lr.predict_proba(X_dummy), 1e-12, 1.0)), y_dummy - 1)
    wrapper = ZeroIndexedEstimatorWrapper(
        estimator=base_lr,
        calibrator=cal,
        decision_weights=np.array([2.0, 1.0, 1.0, 1.0, 0.5]),
    )
    wrapper.classes_ = np.array([1, 2, 3, 4, 5])
    probs = wrapper.predict_proba(X_dummy[:5])
    preds = wrapper.predict(X_dummy[:5])
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert set(preds).issubset({1, 2, 3, 4, 5})

    # Re-fitting wrapper must clear stale pre-fit calibrator & decision_weights
    wrapper.fit(X_dummy, y_dummy)
    assert np.allclose(wrapper.predict_proba(X_dummy[:5]), base_lr.predict_proba(X_dummy[:5]), atol=1e-6)

    # Invalid decision_weights shape raises ValueError cleanly
    bad_wrap = ZeroIndexedEstimatorWrapper(base_lr, decision_weights=np.array([1.0, 2.0]))
    bad_wrap.classes_ = np.array([1, 2, 3, 4, 5])
    with pytest.raises(ValueError, match="decision_weights must have shape"):
        bad_wrap.predict(X_dummy[:3])

    # Unfitted checks raise NotFittedError cleanly
    with pytest.raises(NotFittedError):
        OutOfFoldBayesianEncoder(cols=["Agent_name"]).transform(train_no5.drop(columns=["CSAT Score"]))
    with pytest.raises(NotFittedError):
        FlipkartFeatureEngineer().transform(train_no5.drop(columns=["CSAT Score"]))

    # OutOfFoldBayesianEncoder normalizes whitespace and NaN consistently
    df_dirty_keys = pd.DataFrame({"Agent_name": ["  Agent A ", "Agent A", np.nan, ""]})
    y_dirty = pd.Series([5, 5, 1, 1])
    enc_k = OutOfFoldBayesianEncoder(cols=["Agent_name"], smoothing=1.0, n_splits=2)
    enc_k.fit(df_dirty_keys, y_dirty)
    t_k = enc_k.transform(pd.DataFrame({"Agent_name": ["Agent A", None]}))
    assert t_k.loc[0, "Agent_name_te_mean"] > t_k.loc[1, "Agent_name_te_mean"]

    # Stratified bootstrap handles valid and degenerate targets cleanly
    ci_df = bootstrap_confidence_intervals(
        np.array([1, 1, 5, 5, 5, 5]),
        np.array([1, 5, 5, 5, 5, 5]),
        y_proba=np.tile([0.4, 0.05, 0.05, 0.1, 0.4], (6, 1)),
        n_bootstrap=10,
    )
    assert "dissat_roc_auc" in ci_df.index


def test_native_treeshap_handles_sparse_lgbm_and_xgb() -> None:
    from lightgbm import LGBMClassifier
    from scipy import sparse
    from xgboost import XGBClassifier

    from src.evaluate import compute_native_treeshap_importance

    rng = np.random.default_rng(7)
    X_sp = sparse.csr_matrix(rng.normal(size=(50, 6)))
    y = np.tile(np.array([0, 1, 2, 3, 4]), 10)
    feat_names = [f"f_{i}" for i in range(6)]

    lgb = LGBMClassifier(n_estimators=5, verbose=-1, random_state=42).fit(X_sp, y)
    xgb = XGBClassifier(n_estimators=5, random_state=42).fit(X_sp, y)

    df_lgb = compute_native_treeshap_importance(lgb, X_sp[:10], feat_names)
    df_xgb = compute_native_treeshap_importance(xgb, X_sp[:10], feat_names)
    assert df_lgb.shape == (6, 4)
    assert df_xgb.shape == (6, 4)
    assert (df_lgb["mean_abs_shap"] >= 0).all()
    assert (df_xgb["mean_abs_shap"] >= 0).all()


def test_feature_engineer_handles_unseen_categories_and_nulls() -> None:
    df = _make_sample_df()
    # Repeat rows so StratifiedKFold inside OOF encoder has >=2 samples per class
    train_df = pd.concat([df] * 3, ignore_index=True)
    X_train = train_df.drop(columns=["CSAT Score"])
    y_train = train_df["CSAT Score"]

    fe = FlipkartFeatureEngineer(include_text=True, max_tfidf_features=50, tfidf_min_df=1)
    X_tr = fe.fit_transform(X_train, y_train)
    assert X_tr.shape[0] == len(train_df)
    assert X_tr.shape[1] == len(fe.get_feature_names_out())
    assert not np.isnan(X_tr.toarray()).any()

    # Unseen agent, unseen city, unseen sub-category, missing remarks & prices
    unseen = X_train.iloc[[0]].copy()
    unseen["Agent_name"] = "Brand New Unseen Agent"
    unseen["Customer_City"] = "UNKNOWN_CITY_XYZ"
    unseen["Sub-category"] = "Brand New Subcat"
    unseen["Customer Remarks"] = np.nan
    unseen["Item_price"] = np.nan
    X_te = fe.transform(unseen)
    assert X_te.shape == (1, X_tr.shape[1])
    assert not np.isnan(X_te.toarray()).any()

    # Duplicate non-unique index + pre-existing colliding derived column must not raise InvalidIndexError
    dup_df = pd.concat([unseen, unseen], ignore_index=False)
    dup_df["remarks_char_len"] = 999
    X_dup = fe.transform(dup_df)
    assert X_dup.shape == (2, X_tr.shape[1])
    assert np.allclose(X_dup[0].toarray(), X_dup[1].toarray())


def test_saved_pipeline_inference_sanity() -> None:
    for fname in ("flipkart_csat_pipeline.joblib", "notebook_csat_pipeline.joblib"):
        model_path = MODELS_DIR / fname
        if not model_path.exists():
            pytest.skip(f"Saved model artifact not yet generated: {fname}")

        predictor = CSATPredictor(model_path)
        df = _make_sample_df().drop(columns=["CSAT Score"])
        preds = predictor.predict_df(df)

        assert len(preds) == len(df)
        assert set(preds["predicted_csat"].unique()).issubset({1, 2, 3, 4, 5})
        prob_sum = preds[[f"prob_csat_{i}" for i in range(1, 6)]].sum(axis=1)
        assert np.allclose(prob_sum, 1.0, atol=1e-3)
        # Dissatisfied ticket ("not good, pathetic delay") should have higher risk than "Very good service!!"
        assert preds.loc[1, "dissatisfaction_risk_prob"] > preds.loc[0, "dissatisfaction_risk_prob"]

        # Single-ticket dict API sanity check & whitespace vs NaN remarks parity
        t_nan = df.iloc[2].to_dict()
        t_ws = {**t_nan, "Customer Remarks": "   "}
        single_out = predictor.predict_single(t_nan)
        ws_out = predictor.predict_single(t_ws)
        assert single_out["predicted_csat"] in {1, 2, 3, 4, 5}
        assert 1.0 <= single_out["expected_csat"] <= 5.0
        assert single_out["dissatisfaction_risk_prob"] == pytest.approx(ws_out["dissatisfaction_risk_prob"])

        # UTF-8 BOM + padded column headers succeed cleanly
        bom_df = df.iloc[[0]].rename(columns={"channel_name": "\ufeff channel_name "})
        bom_pred = predictor.predict_df(bom_df)
        assert len(bom_pred) == 1

        # Missing required operational column raises informative ValueError
        bad_df = df.drop(columns=["channel_name"])
        with pytest.raises(ValueError, match="Missing required operational feature column"):
            predictor.predict_df(bad_df)
