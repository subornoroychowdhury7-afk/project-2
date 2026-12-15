"""Production inference wrapper and CLI for Flipkart CSAT prediction."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Union

import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, TARGET_COL

DEFAULT_MODEL_PATH = MODELS_DIR / "flipkart_csat_pipeline.joblib"


class CSATPredictor:
    """Loads persisted end-to-end pipeline and generates CSAT predictions & risk alerts."""

    def __init__(self, model_path: Union[Path, str] = DEFAULT_MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Saved model artifact not found at: {path}")
        self.pipeline = joblib.load(path)

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict CSAT score (1-5), dissatisfaction probability (CSAT<=3), and action tier."""
        features = df.drop(columns=[TARGET_COL], errors="ignore")
        preds = self.pipeline.predict(features)
        probs = self.pipeline.predict_proba(features)
        p_dissat = probs[:, :3].sum(axis=1)
        p_severe = probs[:, :2].sum(axis=1)

        risk_tier = np.where(
            p_dissat >= 0.60,
            "HIGH_RISK_ESCALATE",
            np.where(p_dissat >= 0.35, "MEDIUM_RISK_CALLBACK", "LOW_RISK_STANDARD"),
        )

        out = pd.DataFrame(
            {
                "predicted_csat": preds.astype(int),
                "prob_csat_1": probs[:, 0].round(4),
                "prob_csat_2": probs[:, 1].round(4),
                "prob_csat_3": probs[:, 2].round(4),
                "prob_csat_4": probs[:, 3].round(4),
                "prob_csat_5": probs[:, 4].round(4),
                "dissatisfaction_risk_prob": p_dissat.round(4),
                "severe_risk_prob": p_severe.round(4),
                "recommended_action": risk_tier,
            },
            index=df.index,
        )
        return out

    def predict_single(self, ticket: Dict[str, Any]) -> Dict[str, Any]:
        """Score a single support interaction dictionary."""
        df = pd.DataFrame([ticket])
        res = self.predict_df(df).iloc[0].to_dict()
        return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Flipkart CSAT batch inference.")
    parser.add_argument("--input", required=True, help="Path to input CSV.")
    parser.add_argument("--output", required=True, help="Path to write predictions CSV.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to saved joblib pipeline.",
    )
    args = parser.parse_args()

    predictor = CSATPredictor(args.model)
    df_in = pd.read_csv(args.input, low_memory=False)
    preds_df = predictor.predict_df(df_in)
    combined = pd.concat([df_in, preds_df], axis=1)
    combined.to_csv(args.output, index=False)
    print(f"Saved {len(combined)} predictions to {args.output}")


if __name__ == "__main__":
    main()
