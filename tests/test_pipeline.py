"""Unit and integration tests for Flipkart CSAT cleaning, NLP, feature engineering, and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MODELS_DIR
from src.data_cleaning import clean_base_dataframe, repair_and_extract_datetimes
from src.feature_engineering import FlipkartFeatureEngineer
from src.predict import CSATPredictor
from src.text_preprocessing import extract_text_meta_features, preprocess_remark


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

    meta = extract_text_meta_features(
        pd.Series(["It's not good!!", "Very good helpful??"])
    )
    assert meta.loc[0, "lex_neg_count"] >= 2  # "not good" flips negative
    assert meta.loc[0, "lex_negation_count"] == 1
    assert meta.loc[1, "lex_pos_count"] >= 2
    assert meta.loc[1, "remarks_qmark_count"] == 2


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


def test_saved_pipeline_inference_sanity() -> None:
    model_path = MODELS_DIR / "flipkart_csat_pipeline.joblib"
    if not model_path.exists():
        pytest.skip("Saved model artifact not yet generated.")

    predictor = CSATPredictor(model_path)
    df = _make_sample_df().drop(columns=["CSAT Score"])
    preds = predictor.predict_df(df)

    assert len(preds) == len(df)
    assert set(preds["predicted_csat"].unique()).issubset({1, 2, 3, 4, 5})
    prob_sum = preds[[f"prob_csat_{i}" for i in range(1, 6)]].sum(axis=1)
    assert np.allclose(prob_sum, 1.0, atol=1e-3)
    # Dissatisfied ticket ("not good, pathetic delay") should have higher risk than "Very good service!!"
    assert preds.loc[1, "dissatisfaction_risk_prob"] > preds.loc[0, "dissatisfaction_risk_prob"]
