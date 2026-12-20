# AuraRetail Customer Churn & Revenue Intelligence — Executive Report

> **Total cloud cost:** **\$0.00** (100% local reproducible implementation using Python, SQLite, pandas, NumPy, Matplotlib, Seaborn, and scikit-learn).  
> **Repository note:** All original Google Cloud BigQuery SQL (`sql/*.sql`), notebook (`notebooks/`), infra (`infra/`), and data generator (`data/generate_auraretail_data.py`) files remain **preserved verbatim** for future cloud execution.

---

## 1. Executive Summary

AuraRetail is an end-to-end omnichannel retail analytics and machine learning project investigating **customer churn**, **30-day revenue risk**, **behavioral customer segments**, and **data-governance ("Semantic Gap") risks** across **5,000 customers**, **29,300 orders**, **2,493 support tickets**, **43,614 web events**, and **6 marketing campaigns**.

**Headline Verified Results:**
- **Clean Revenue Reconciled:** **\$5,320,722.41** across **26,363 clean orders** (`rev_adj_flg = 'N' AND net_amount_usd > 0`), eliminating **+\$547,126.04 (+10.28%)** of naive revenue overstatement caused by returns and negative POS glitches.
- **Customer Churn Model:** `LogisticRegression (Balanced)` trained with zero test-set threshold tuning achieved **ROC-AUC = 0.8747**, **PR-AUC = 0.7280**, and **F1 = 0.6927** (Recall **0.7358**, Precision **0.6544**) on the untouched 20% held-out test set — outperforming all 3 tree ensembles and a dummy baseline (`0.0000` recall).
- **30-Day Revenue Forecast (`2026-10-31` → `2026-11-29`):** `TOTAL_ALL_REGIONS` `HoltDampedTrend` achieved **19.73% test WAPE** (**\$420,006.68** forecast). Targeted remediation (`G-01`) cut `LATAM` test WAPE from **105.49% → 54.14%** (−48.7% MAE reduction) without arbitrary scaling.
- **Customer Segmentation (`PCA_5D → KMeans K=3`):** **45.0%** of customers (`C0`: High-Value Loyalists) generate **83.47%** of clean net revenue with only **3.87%** churn, while **6.54%** (`C2`: High-Return Lapsing) exhibit a **75.31%** return rate and **51.38%** churn.

---

## 2. Business Problem

Retailers lose revenue quietly through three connected challenges:
1. **Unnoticed churn:** By the time a customer stops buying for months, winning them back is expensive or impossible.
2. **Unreliable revenue reporting:** Returns, chargebacks, and negative POS glitches distort revenue totals and forecasts when left undocumented.
3. **One-size-fits-all retention:** Sending the same discount to loyal VIPs, dormant shoppers, and chronic returners wastes marketing budget.

---

## 3. Project Objectives

1. Generate a realistic, reproducible omnichannel retail dataset containing real-world data-hygiene traps.
2. Mirror BigQuery analytics views (`v_customer_churn_features`, `v_daily_region_revenue`) in local SQLite SQL.
3. Conduct comprehensive EDA and validate a marketing campaign CSV join.
4. Build a **leak-safe, explainable** churn classifier with unbiased threshold tuning and a high-LTV risk list.
5. Build a **chronologically validated** 30-day revenue forecasting pipeline across all 4 regions + total series.
6. Segment customers using `StandardScaler → PCA → K-Means` with data-driven `K` selection.
7. Conduct a formal **Semantic Gap Audit** and apply targeted remediation (`Stage 7B`).

---

## 4. Dataset Overview (`seed = 42`, Deterministic & Reproducible)

| Dataset | Rows | Cols | Date Range | Key Notes |
|---|---:|---:|---|---|
| `customers.csv` | 5,000 | 11 | `2023-10-27` → `2026-09-01` (signup) | 19.30% churn (965 churned / 4,035 active); 0 duplicates |
| `orders.csv` | 29,300 | 11 | `2025-11-10` → `2026-10-30` | 0 orphan `customer_id`s; 26,363 clean / 2,865 adjusted / 78 negative |
| `support_tickets.csv` | 2,493 | 7 | `2026-03-05` → `2026-10-29` | 1,209 unique customers; 923 escalated; mean CSAT 2.97/5.0 |
| `web_events.csv` | 43,614 | 6 | `2026-08-03` → `2026-10-31` | 90-day funnel across mobile (57.9%), desktop (34.3%), tablet (7.8%) |
| `sample_marketing_campaigns.csv` | 6 | 8 | `2026-03-01` → `2026-10-30` | `CMP-001`–`CMP-006`; exact match to tracked CSV |

---

## 5. Data Cleaning & Quality Handling

- **Missing values:** `customers.age_band`: **194 (3.88%)** → imputed `'Unknown'`; `customers.last_campaign_id`: **2,132 (42.64%)** → `'NONE'`; `support_tickets.csat_score`: **154 (6.18%)** → customer-level neutral default `3.5` when no tickets/CSAT exist.
- **POS glitches & returns:** **78 negative orders** (-\$16,718.52, min -\$990.84) and **2,865 adjusted/returned orders** (`rev_adj_flg = 'Y'`, \$560,871.23) with **6 overlapping both flags**. Excluded from clean revenue (`\$5,320,722.41` across **26,363 clean orders**).
- **Extreme outliers:** Positive median = **\$133.98**; **2,080** above IQR upper fence (\$491.31); **34 > \$3,000**; **12 ≥ \$5,000** (excluded from `avg_order_value_usd`); max = **\$12,829.09**.
- **Zero-error integrity:** 0 duplicate primary keys and 0 orphan foreign keys across all 5 tables.

---

## 6. Exploratory Data Analysis (`local/outputs/eda/`)

- **Support friction strongly signals churn:** Customers **with tickets** churn at **35.81%** vs. **14.03%** without (**2.55× higher**). Escalated tickets average **43.22 hrs** and **1.93 CSAT**, vs. **24.40 hrs** and **3.58 CSAT** for non-escalated (−1.65 star drop).
- **Loyalty tier (`cust_tier_cd`):** Tier `1` (Enterprise VIP) = **\$1,694.74** avg LTV / **12.09%** churn; Tier `2` (Gold) = **\$1,080.24** / **17.10%**; Tier `3` (Standard) = **\$804.11** / **23.68%**.
- **Engagement drop-off:** Active shoppers average **9.42** web events (223.3s session) vs. churned shoppers' **5.80** events (186.8s).
- **Campaign merge audit:** Left join preserved all **5,000 rows** with **0 unmatched non-null IDs** (2,868 attributed, 2,132 `'NONE'`). Attributed customers show **18.31%** churn vs. **20.64%** unattributed (*observational correlation, not causal lift; `target_tier_cd` alignment = 32.50%*).
- **Top linear churn correlations:** `recency_days` (+0.5354), `escalated_tickets` (+0.3593), `distinct_categories` (−0.3319), `total_tickets` (+0.3261), `avg_resolution_hours` (+0.3009), `avg_csat_score` (−0.2934), `web_events_90d` (−0.2755).

---

## 7. Customer Churn Prediction (`local/outputs/churn/`)

Mirrors `sql/02_bqml_churn_model.sql` exact **22 features** + `churned` target (`customer_id`, `last_campaign_id`, and `churned` excluded from features). Uses a stratified **80/20** split (`4,000` train / `1,000` untouched test) with scikit-learn `Pipeline + ColumnTransformer`. Threshold tuned **strictly on 5-fold CV out-of-fold probabilities** (test set untouched!).

| Model (Held-Out Test @ 0.50) | ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `Dummy_MostFrequent_Baseline` | 0.5000 | 0.1930 | 0.0000 | 0.0000 | 0.0000 | 0.8070 |
| **`LogisticRegression_Balanced`** ⭐ | **0.8747** | **0.7280** | 0.5376 | **0.7772** | 0.6356 | 0.8280 |
| `HistGradientBoosting_Balanced` | 0.8685 | 0.7050 | **0.5680** | 0.7358 | 0.6411 | **0.8410** |
| `GradientBoosting_Weighted` | 0.8678 | 0.6871 | 0.5543 | 0.7668 | 0.6435 | 0.8360 |
| `RandomForest_Balanced` | 0.8670 | 0.7087 | 0.5495 | **0.7772** | **0.6438** | 0.8340 |

- **Final Held-Out Test @ CV-Tuned Threshold (`0.67`):** Accuracy **0.8740**, Precision **0.6544**, Recall **0.7358**, **F1 = 0.6927**, Log Loss **0.4045**. Confusion Matrix: **`TN = 732`, `FP = 75`, `FN = 51`, `TP = 142`**.
- **Leakage-conservative ablation (17 features, dropping `recency_days` + 4 `web_*_90d`):** **ROC-AUC = 0.8198**, **PR-AUC = 0.5950** — strong signal persists without snapshot recency/web counts.
- **Top 5 permutation features (ROC-AUC drop):** `recency_days` (0.1843), `net_lifetime_spend_usd` (0.0176), `escalated_tickets` (0.0168), `web_events_90d` (0.0067), `total_tickets` (0.0066).
- **High-LTV risk queue (`>= $1,000` LTV, 341 test accounts):** 318 Low, 18 Medium, **5 Critical** (**\$5,693.26** historical spend; **3 of 5 actually churned**). Top account: `CUST-000244` (`P = 0.9864`, drivers: `escalated_tickets=3.0`, `total_tickets=4.0`, `avg_csat_score=1.0`). *No unnecessary PII exported.*

---

## 8. Revenue Forecasting (`local/outputs/forecasting/`)

Mirrors `sql/03_bqml_revenue_forecast.sql` (`HORIZON = 30`, daily revenue, 95% confidence level). Strict chronological split: **Train** `2025-11-10`→`2026-08-31` (295 days), **Validation** `2026-09` (30 days, selection only), **Held-Out Test** `2026-10` (30 days), **Forecast** `2026-10-31`→`2026-11-29` (30 days). Single-day `Naive_LastValue` is kept as a benchmark only (excluded from 30-day multi-step auto-selection in Stage 7B `G-01`!).

| Series | Selected Model (Val RMSE) | Test MAE | Test RMSE | Test MAPE | Test WAPE | 30-Day Forecast |
|---|---|---:|---:|---:|---:|---:|
| **`TOTAL_ALL_REGIONS`** | `HoltDampedTrend` (α=0.5) | \$2,757.94 | \$3,227.02 | 21.29% | **19.73%** | **\$420,006.68** |
| North America | `RollingMean_28d` | \$1,861.44 | \$2,402.17 | 33.72% | 30.41% | \$183,497.38 |
| Europe | `HoltDampedTrend` (α=0.5) | \$938.65 | \$1,105.56 | 31.82% | **25.39%** | \$133,356.50 |
| APAC | `HoltDampedTrend` (α=0.5) | \$969.53 | \$1,176.39 | 32.96% | 33.46% | \$85,331.14 |
| LATAM | `SimpleExpSmoothing` (α=0.05) | \$683.62 | \$756.64 | 77.85% | 54.14% | \$40,345.88 |

- **Natural unforced reconciliation check (zero arbitrary scaling):** Sum of 4 regional forecasts = **\$442,530.84** vs. `TOTAL_ALL_REGIONS` = **\$420,006.68** (gap **+\$22,524.16 / +5.36%**, improved from +\$30,607.06 / +7.29%).
- **Monthly forecast (sum of 4 regions):** `2026-10` (Oct 31 only): **\$14,693.88** | `2026-11` (Nov 1–29): **\$427,836.96**. *(95% empirical intervals are **not** guaranteed bounds.)*

---

## 9. Customer Segmentation (`local/outputs/segmentation/`)

Retains all **5,000 customers** on **9 non-redundant behavioral features** (`customer_id` and `churned` strictly excluded!). Selective `log1p` transform + `StandardScaler` + **PCA (`5D`, 89.11% variance)** outperformed `Full_Scaled_9D` on every metric. Evaluating `K = 2..10` selected **`K = 3` in `PCA_5D`** (**Silhouette = 0.3007**, **Davies-Bouldin = 1.2542**, **5-seed ARI = 0.9988**).

| Cluster | Label | Customers | % Cust | Avg LTV | Median LTV | Avg Orders | Avg Recency | Return % | Churn % *(Desc.)* | Revenue Share |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C0** | High-Value Loyal Customers | 2,250 | 45.00% | \$1,973.88 | \$1,501.94 | 10.42 | 35.3 d | 9.40% | **3.87%** | **83.47%** |
| **C1** | Low-Engagement Customers | 2,423 | 48.46% | \$349.34 | \$246.37 | 2.18 | 142.4 d | 3.33% | 29.30% | 15.91% |
| **C2** | High-Return Lapsing Customers | 327 | 6.54% | \$101.01 | \$40.01 | 1.78 | 149.1 d | **75.31%** | **51.38%** | 0.62% |

---

## 10. Business Intelligence Findings

- **Regional revenue share (\$5.32M total, 26,363 clean orders):** North America **41.06%** (\$2.18M), Europe **27.69%** (\$1.47M), APAC **20.21%** (\$1.08M), LATAM **11.04%** (\$0.59M).
- **Category revenue share:** `Electronics` **36.59%** (\$1.95M, \$447.60 AOV), `Home_Living` **20.54%**, `Footwear` **16.24%**, `Apparel` **11.21%**, `Beauty` **8.13%**, `Accessories` **7.28%** (\$87.37 AOV).
- **Weekly seasonality:** Mild (~5% swing, Sat \$14,564.40 → Wed \$15,298.43).
- **Semantic risk quantified:** Naive `SUM(net_amount_usd)` overstates clean revenue by **+\$547,126.04 (+10.28%)**; `cust_tier_cd` is inverted (`1`=VIP vs. `3`=Standard).

---

## 11. Recommended Business Actions *(Testable Hypotheses, Not Proven Causal Outcomes)*

1. **Prioritize escalated-ticket recovery:** Escalations correlate with 1.93 CSAT and 35.81% churn; fast SLA resolution for `C0` VIPs protects **83.47%** of revenue.
2. **Operationalize the high-LTV risk queue:** Route `Critical` accounts from `local/outputs/churn/high_risk_customers.csv` to proactive retention outreach (A/B test outreach vs. control).
3. **Investigate root causes of `C2` returns (75.31%):** Fix sizing/packaging/damaged-item issues rather than sending discounts that encourage unprofitable returns.
4. **Enforce the canonical data dictionary (`local/data_dictionary.md`):** Prevent revenue misreporting and tier inversion across BI dashboards and AI agents.

---

## 12. Technical Architecture

```text
generate_auraretail_data.py (stdlib, seed=42)
        │
        ▼
data/generated/*.csv  ──►  SQLite (auraretail.db) + local/sql/01_create_analytics_views_sqlite.sql
                                      │
          ┌───────────────────────────┼───────────────────────────┐
          ▼                           ▼                           ▼
   Stage 3: EDA             Stage 4: Churn ML          Stage 5: Forecasting
   (pandas/seaborn)      (Pipeline + 5-fold CV)     (Holt/SES/Rolling/Ridge)
          │                           │                           │
          └───────────────────────────┼───────────────────────────┘
                                      ▼
                     Stage 6: PCA (5D) + K-Means (K=3)
                                      │
                                      ▼
             Stage 7 / 7B: Semantic Gap Audit & Remediation
```

---

## 13. Validation & Testing Results

| Suite | Status | Notes |
|---|---|---|
| `python local/run_all.py` | **PASS (exit 0)** | All 9 canonical steps (Stages 1–7) completed end-to-end |
| `python tests/test_local_pipeline.py` | **PASS (exit 0)** | Verifies SQLite reconciliation, 6 EDA charts, joblib reloads, `clean_orders=26,363`, `G-01` forecast guard, 5,000 unique segment labels |
| `python local/outputs/semantic_audit/run_audit_checks.py` | **PASS (exit 0)** | Zero-secret & zero-PII scan **PASS (77 files)** |
| `python tests/validate_project.py` | **PARTIAL (4/6 PASS, 2/6 FAIL)** | Generator, Notebook AST, SQL templates, zero-secret scan **PASS**; `docs/BLOG_POST.md` absent in checkout; `bash -n` blocked in Windows sandbox |

---

## 14. Limitations (Transparent Disclosure)

1. **Cloud-only engines not run (`G-02`):** Workshop GCP credits expired; BigQuery Data Canvas, Gemini Data Science Agent UI, BigFrames 2.0, BQML, and Managed Spark 4.0 remain ready to run via untouched `infra/`, `sql/`, and `notebooks/`.
2. **Snapshot churn label (`G-05`):** No true `churn_date` column exists; mitigated via 17-feature ablation (`0.8198` ROC-AUC).
3. **Explainability & forecasting packages (`G-10`, `G-11`):** `shap` and `statsmodels` not installed locally; baseline masking and pure-NumPy Exponential Smoothing used.
4. **Synthetic data (`G-13`, `G-14`):** All insights reflect deterministic synthetic data (`seed=42`, 355 days history, 32.5% campaign tier alignment).
5. **No web dashboard server:** Project delivers CLI pipelines, SQLite DB, CSV/JSON artifacts, PNG charts, and Markdown reports (no Streamlit app).

---

## 15. Future Improvements

- Run the untouched Google Cloud workflow (`infra/`, `sql/`, `notebooks/`) once billing/credits are active to capture live BigFrames 2.0, BQML, and Spark 4.0 comparisons.
- Add **Project 2 (Knowledge Catalog & Context Sets)** to automate semantic governance of `cust_tier_cd`, `rev_adj_flg`, and `refund_policy.pdf`.
- Add optional `shap` TreeSHAP, `statsmodels` SARIMAX, and a rolling-origin `T - 30d` simulated churn cutoff.
- Add a lightweight Streamlit dashboard reading directly from `data/generated/auraretail.db` and `local/outputs/`.

---

## 16. Cost Analysis

| Component | Cloud Cost (Incurred) |
|---|---:|
| Data Generation (`generate_auraretail_data.py`) | \$0.00 |
| SQLite Database & Views (`auraretail.db`) | \$0.00 |
| EDA, Churn ML, Forecasting, Segmentation | \$0.00 |
| Semantic Audit, Remediation & Validation | \$0.00 |
| **Total Project Cost** | **\$0.00** |
