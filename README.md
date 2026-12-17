# Flipkart Customer Service Satisfaction (CSAT) — End-to-End ML & NLP Pipeline

[![Live Streamlit App](https://img.shields.io/badge/Live%20App-flipkartt.streamlit.app-FF4B4B?logo=streamlit&logoColor=white)](https://flipkartt.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-red.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-green.svg)](https://lightgbm.readthedocs.io/)

> **Live Web Application**: **[https://flipkartt.streamlit.app/](https://flipkartt.streamlit.app/)** — interactive single-ticket CSAT & local TreeSHAP triage, batch CSV scoring, interactive EDA explorer, and model benchmarks.

Production-grade exploratory data analysis, statistical hypothesis validation, negation-aware NLP preprocessing, zero-leakage feature engineering, multi-class CSAT classification (`1–5`), and native TreeSHAP explainability for Flipkart customer support interactions (`85,907` interactions, `20` raw attributes).

---

## Key Business & Engineering Discoveries

1. **Forensic Timestamp & Data-Quality Repair**:
   - **Mixed Order Date Formatting (`order_date_time`)**: Detected and repaired **58** rows formatted as `MM/DD/YYYY` instead of `DD/MM/YYYY` (which falsely placed order timestamps after the issue report).
   - **Midnight Logging Artifact (`issue_responded`)**: Isolated **3,442** records (`4.01%`) ending in `00:00`—concentrated on **August 28, 2023 (97.86% of that day's 3,452 tickets)**—which produced **3,128** artificial negative response durations down to `-1,437` minutes. Negative durations were masked to `NaN` with explicit missingness/artifact flags preserved.
   - **Structural Co-Missingness**: Preserved informative missingness indicators (`has_customer_remarks`, `has_order_id`, `has_order_metadata`, `has_connected_handling_time`) rather than discarding ~80% of records or imputing 99.72% missing `connected_handling_time`.
2. **High-Impact Operational Drivers (Validated at $p < 10^{-38}$)**:
   - **Response Time SLA Cliff**: `<=5 min` response averages **4.48 CSAT (7.89% CSAT=1)** vs `>4 hours` at **3.71 CSAT (25.23% CSAT=1)** (Mann–Whitney $U$, $p < 10^{-300}$, Spearman $\rho = -0.1854$).
   - **Channel Gap**: `Email` averages **3.90 CSAT (21.04% CSAT=1)** vs `Inbound` (**4.25**) and `Outcall` (**4.27**), collapsing to **3.10 CSAT** on `Email + Product Queries` ($\chi^2 = 199.91, p = 6.67 \times 10^{-39}$).
   - **Workforce & Product Friction**: `On Job Training` agents (**4.145**) trail `61–90` day peers (**4.347**, Kruskal–Wallis $H = 223.46, p = 3.38 \times 10^{-47}$). `Technician Visit` (**3.49**), `Seller Cancelled Order` (**3.58**), `Mobile` (**3.65**), `Furniture` (**3.62**), and items `> INR 15,000` (**3.42**, 60.62% sat) drive acute dissatisfaction.
3. **Negation-Aware NLP & Zero-Leakage Encoding**:
   - Contraction expansion, typo/slang rephrasing, morphological normalization, negation-preserving stopword filtering (retaining `"not"`, `"no"`, `"never"`—top term in `CSAT=1`!), negation-adjusted lexical polarity (`Spearman rho = +0.4807`), and `2,500`-feature unigram+bigram TF-IDF.
   - **Out-of-Fold Smoothed Bayesian Target Encoding** (`Sub-category`, `Agent_name`, `Supervisor`, `Customer_City`) computed strictly inside training folds.

---

## Model Benchmark Summary (Held-Out Stratified Test Set, `n = 17,182`)

| Model | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Quadratic Kappa | LogLoss | Dissat Brier | Dissat ROC-AUC (`<=3`) | Dissat PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive Majority Baseline | 0.6940 | 0.2000 | 0.1639 | 0.5686 | 0.0000 | 10.5695 | 0.1754 | 0.5000 | 0.1754 |
| Logistic Regression (Default) | **0.7291** | 0.2702 | 0.2636 | 0.6450 | 0.3932 | 0.8298 | 0.1079 | 0.8087 | 0.5681 |
| Logistic Regression (Balanced Weights) | 0.4221 | **0.3268** | 0.2765 | 0.5009 | 0.3693 | 1.3851 | 0.2336 | 0.8031 | 0.5564 |
| Random Forest (Balanced Subsample) | 0.5086 | 0.3252 | **0.2948** | 0.5553 | 0.3945 | 1.3393 | 0.2308 | 0.7988 | 0.5373 |
| LightGBM (Unweighted Baseline) | 0.7281 | 0.2726 | 0.2660 | 0.6463 | 0.4038 | 0.8384 | **0.1072** | 0.8090 | 0.5735 |
| LightGBM (CV Tuned + Sqrt-Balanced) | 0.7089 | 0.2882 | 0.2769 | 0.6461 | 0.4269 | 0.9147 | 0.1205 | 0.8053 | 0.5668 |
| XGBoost (Tuned + Sqrt-Balanced) | 0.7168 | 0.2887 | 0.2703 | 0.6458 | **0.4315** | 0.9273 | 0.1256 | 0.8107 | 0.5733 |
| **XGBoost (Tuned + Matrix Calibrated) — Champion** | 0.7227 | 0.2842 | 0.2685 | **0.6465** | 0.4253 | **0.8242** | **0.1072** | **0.8117** | **0.5746** |
| LightGBM (Pre-Survey Operational-Only Ablation) | 0.6745 | 0.2505 | 0.2340 | 0.6068 | 0.2479 | 0.9889 | 0.1452 | 0.7270 | 0.3760 |
| LightGBM (Temporal Holdout: Aug 25–31) | 0.7144 | 0.2850 | 0.2856 | 0.6581 | 0.4115 | 0.9057 | 0.1101 | 0.7858 | 0.5167 |

**Champion 95% Stratified Bootstrap CIs**: Accuracy `[0.7193, 0.7266]`, QWK `[0.4077, 0.4439]`, Dissatisfaction ROC-AUC `[0.8034, 0.8198]`.

> **Note**: Both `Sample_ML_Submission_Template.ipynb` and `Flipkart_CSAT_ML_Capstone.ipynb` now import `src.feature_engineering` / `src.wrappers` cleanly when inside the repo and execute with **0 errors**, persisting a portable calibrated `models/notebook_csat_pipeline.joblib` (`0.7221` Accuracy, `0.4231` QWK, `0.8116` Dissat ROC-AUC, `0.5744` PR-AUC, `0.8244` LogLoss, `0.1073` Brier).

**Top 5 Native TreeSHAP Global Drivers**: `lex_polarity_score` (`0.1261`), `response_time_minutes` (`0.1128`), `Sub-category_te_sat` (`0.0671`), `Sub-category_te_mean` (`0.0656`), `Agent_name_te_mean` (`0.0580`).

---

## Repository Structure

```text
flipkart/
├── app.py                                   # Production Streamlit Web App (https://flipkartt.streamlit.app/)
├── .streamlit/config.toml                   # Streamlit server & theme configuration
├── Flipkart_CSAT_Project_Presentation.pptx  # Complete 14-slide executive presentation with embedded graphs & speaker notes
├── Sample_EDA_Submission_Template.ipynb     # Completed & executed EDA submission (20 UBM charts + business solutions)
├── Sample_ML_Submission_Template.ipynb      # Completed & executed ML submission (17 EDA charts + 4 ML families + TreeSHAP)
├── Flipkart_CSAT_ML_Capstone.ipynb          # Complete standalone executed ML capstone notebook
├── Customer_support_data.csv         # Raw dataset (85,907 rows x 20 columns)
├── src/
│   ├── config.py                     # Paths, schemas, and domain constants
│   ├── data_cleaning.py              # Mixed-date repair, midnight artifact isolation, missingness flags
│   ├── text_preprocessing.py         # 10-step negation-aware NLP pipeline & lexical signals
│   ├── feature_engineering.py        # OutOfFoldBayesianEncoder + FlipkartFeatureEngineer
│   ├── wrappers.py                   # 1-5 label wrapper for pickled sklearn Pipelines
│   ├── evaluate.py                   # Multiclass + risk metrics, bootstrap CIs, slice checks, TreeSHAP
│   ├── modeling.py                   # Training, CV tuning, imbalance & operational ablations
│   └── predict.py                    # Production CLI & CSATPredictor inference API
├── tests/
│   ├── test_pipeline.py              # Unit & integration tests (cleaning, NLP, TreeSHAP, calibration, joblib inference)
│   └── test_streamlit_app.py         # End-to-end headless Streamlit AppTest UI & state regression suite
├── models/
│   ├── flipkart_csat_pipeline.joblib # Serialized calibrated production pipeline (src.modeling)
│   ├── notebook_csat_pipeline.joblib # Portable calibrated pipeline exported by notebooks
│   └── model_metadata.json           # Experiment metadata & test metrics
├── reports/
│   ├── figures/                      # 10 high-resolution PNG graphs used in the presentation deck
│   ├── model_benchmark.csv           # Full model comparison metrics
│   ├── bootstrap_ci.csv              # 95% stratified bootstrap CIs
│   ├── slice_analysis.csv            # Slice performance across channel, tenure, category
│   └── treeshap_top40.csv            # Top 40 global & class-specific TreeSHAP features
├── docs/
│   └── Video_Presentation_Script.md  # 8-minute executive walkthrough script for presentation rubric
├── pyproject.toml
├── requirements.txt                  # Lean runtime dependencies for Streamlit Cloud
└── requirements-dev.txt              # Development, notebook, chart & test dependencies
```

---

## Quickstart

```bash
# 1. Install dependencies (inside a virtual environment)
pip install -r requirements-dev.txt

# 2. Run automated unit & UI integration tests
pytest -v

# 3. Retrain & benchmark all models, saving pipeline and reports
python -m src.modeling

# 4. Run batch inference on new support tickets
python -m src.predict --input Customer_support_data.csv --output predictions.csv

# 5. Launch the interactive Streamlit deployment app
streamlit run app.py
```

### Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and connect repository `subornoroychowdhury7-afk/project-2`.
2. Set **Branch** to `main` and **Main file path** to `app.py`.
3. Click **Deploy** — `requirements.txt`, `models/flipkart_csat_pipeline.joblib`, `reports/*.csv`, and `.streamlit/config.toml` are already bundled cleanly.
