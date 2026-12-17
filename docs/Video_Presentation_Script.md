# Video Presentation Guide (8-Minute Executive Walkthrough)

Aligned to the project rubric (**Video Presentation: 20%** + **Fluency & Clarity: 5%** | Minimum 7 minutes via Zoom/Loom/OBS Studio).

---

## 0:00 – 1:00 | Business Problem & Architecture Overview
- **Hook**: Flipkart handles tens of thousands of support contacts daily across `Inbound`, `Outcall`, and `Email`. While **82.46%** of customers rate their experience `CSAT 4–5`, **17.54% (15,071 customers)** report dissatisfaction (`CSAT 1–3`), with **13.07% (11,230)** giving the worst score (`CSAT = 1`).
- **Objective**: Predict 5-class CSAT and dissatisfaction risk $P(\text{CSAT} \le 3)$ while surfacing actionable operational, agent, and product root causes.
- **Tech Stack**: Modular Python (`src/`), `scikit-learn`, `LightGBM`, `XGBoost`, `pytest`, and the end-to-end executed `Flipkart_CSAT_ML_Capstone.ipynb`.

## 1:00 – 2:30 | Forensic Data Audit & Wrangling Discoveries
- **Scale**: `85,907` rows $\times$ `20` columns, zero duplicate rows, zero missing targets.
- **Three Structural Missingness Tiers**:
  - `connected_handling_time` is **99.72% missing** (242 non-null rows). Instead of fabricating 85,665 rows with mean imputation, we extract `has_connected_handling_time` and analyze the 242 calls cleanly.
  - Order metadata (`order_date_time`, `Customer_City`, `Product_category`, `Item_price`) is co-missing on **~80%** of rows—and presence itself correlates with lower CSAT (`3.97` vs `4.31`).
  - `Customer Remarks` is **66.54% missing**—and customers who leave remarks are nearly twice as likely to rate `CSAT = 1` (`18.61%` vs `10.29%`).
- **Two Real-World Data Bugs Caught & Fixed**:
  1. **58 `order_date_time` rows** had `MM/DD/YYYY` formatting instead of `DD/MM/YYYY`, making orders appear *after* the support ticket until repaired.
  2. **3,442 `issue_responded` timestamps** (`97.86%` on August 28, 2023) were truncated to `00:00`, generating **3,128 negative response times**. We masked negatives to `NaN` and flagged them explicitly.

## 2:30 – 4:30 | UBM Exploratory Data Analysis & Statistical Proof (17 Charts)
- **Response Time SLA Cliff (Chart 9 & Hypothesis 1)**: Median response time is **5 minutes** for `CSAT=5` vs **21 minutes** for `CSAT=1`. Satisfaction drops monotonically from **4.48 (`<=5 min`)** to **3.71 (`>4 hours`)** (Mann–Whitney $U$, $p < 10^{-300}$, Spearman $\rho = -0.1854$).
- **Channel Gap (Chart 5 & Hypothesis 2)**: `Email` averages **3.90 CSAT** (**21.04% CSAT=1**) vs `Outcall` (**4.27**, **12.54%** CSAT=1); `Email + Product Queries` drops to **3.10** ($\chi^2 = 199.91, p = 6.67 \times 10^{-39}$).
- **Agent Tenure & Hierarchy (Charts 11–12 & Hypothesis 3)**: `On Job Training` agents (**4.145**) trail `61–90` day peers (**4.347**, Kruskal–Wallis $H = 223.46, p = 3.38 \times 10^{-47}$) and are concentrated in high-volume `Morning` shifts (**4.110**). Individual agent CSAT ranges from **3.28 to 4.91**.
- **Category & Price Pain Points (Charts 7, 8, 10)**: `Technician Visit` (**3.49**), `Seller Cancelled Order` (**3.58**), `Mobile` (**3.65**), `Furniture` (**3.62**), and high-ticket orders `> INR 15,000` (**3.42**, 60.62% sat) require specialist escalation pods.
- **NLP Signal (Chart 14)**: Unhappy remarks are **2.3x longer** (`75.7` vs `32.6` chars), and **`"not"`** is the #1 word in `CSAT=1` (**2,194** hits).

## 4:30 – 6:15 | Feature Engineering, Imbalance Strategy & Model Benchmarking
- **Zero-Leakage Pipeline**: Stratified 80/20 split *before* fitting `1st–99th` Winsorization, `log1p` transforms, `StandardScaler`, `OrdinalEncoder`, `OneHotEncoder`, **Out-of-Fold Smoothed Bayesian Target Encoding**, and negation-aware NLP + 2,500-dim TF-IDF (`2,583` features total; all VIF $\le 2.22$).
- **Calibration & Imbalance Strategy**: Benchmarked `Unweighted` vs `Sqrt-Balanced` vs `Full Balanced` weights, then resolved `Sqrt-Balanced` probability drift (`LogLoss 0.9273`, `Brier 0.1256`) using **3-fold OOF Multinomial Logistic Matrix Calibration** + OOF ordinal prior scaling ($\alpha = 0.35$).
- **Four Model Families + Ablations**:
  - Naive Majority (`69.40%` Acc, `0.000` QWK, `0.500` AUC)
  - Logistic Regression (`72.91%` Acc, `0.393` QWK, `0.8087` AUC, `0.8298` LogLoss)
  - Random Forest Tuned (`50.86%` Acc, `0.2948` Macro-F1, `0.3945` QWK, `0.7988` AUC)
  - LightGBM CV-Tuned (`70.89%` Acc, `0.4269` QWK, `0.8053` AUC)
  - **Champion: XGBoost (Tuned + Matrix Calibrated)** — **72.27% Acc**, **0.4253 Quadratic Weighted Kappa**, **0.8117 Dissatisfaction ROC-AUC**, **0.5746 PR-AUC (3.28x baseline)**, **0.8242 LogLoss**, **0.1072 Dissat Brier**.
  - **Operational-Only Pre-Survey Ablation**: Achieves **0.7270 Dissat ROC-AUC** before any customer remark is even written.
  - **Temporal Holdout (Aug 25–31)**: Validates generalization (`0.7858` Dissat ROC-AUC, `0.4115` QWK).

## 6:15 – 7:30 | Native TreeSHAP Explainability & Live Deployment Demo
- **Show Top TreeSHAP Chart**: `lex_polarity_score` (`0.1261`), `response_time_minutes` (`0.1128`), `Sub-category` encodings (`0.0671`/`0.0656`), `Agent_name` encodings (`0.0580`), `remarks_char_len` (`0.0492`), plus `tfidf_very`, `tfidf_good`, `tfidf_not`.
- **Show Live Code & Tests**: Walk through `pytest -v` (**8/8 passing**, including Streamlit `AppTest`), `models/flipkart_csat_pipeline.joblib`, and `CSATPredictor` (with `expected_csat` + calibrated `P(CSAT <= 3)`) flagging a delayed `Email` `Mobile` cancellation as `HIGH_RISK_ESCALATE` while passing happy fast-response interactions cleanly.

## 7:30 – 8:15 | Business Recommendations & Conclusion
1. Enforce a **15-minute SLA breach alert** and convert urgent `Email` `Product Queries` into interactive voice callbacks.
2. Pair `On Job Training` agents with senior mentors during `Morning` peak hours (`10:00–13:00`).
3. Create VIP retention queues for `> INR 3,000` `Mobile`/`Furniture`/`Appliances` orders and `Technician Visit` / `Seller Cancelled Order` workflows.
4. Deploy dual-mode ML scoring (`P(CSAT <= 3) >= 0.60` automated retention callback).
