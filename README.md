# AuraRetail Customer Churn & Revenue Intelligence

> **Dual-Mode Project (Google Cloud Blueprint + Complete \$0 Local Implementation)**  
> **Part 1 of the 5-Part Enterprise Agentic Data Science Series on Google Cloud**  
> **Executive Summary:** See [`EXECUTIVE_REPORT.md`](EXECUTIVE_REPORT.md) for the complete 16-section recruiter-ready report.

---

## Business Problem

Omnichannel retailers lose significant revenue to **unnoticed customer churn**, **dirty revenue reporting** (returns, chargebacks, and negative POS glitches), and **generic retention offers** that treat loyal VIPs the same as dormant shoppers or chronic returners.

This repository solves that end-to-end across **5,000 customers**, **29,300 orders**, **2,493 support tickets**, **43,614 web events**, and **6 marketing campaigns** — with **two runnable paths**:
1. **Google Cloud Blueprint (Original Repo):** BigQuery Studio, Data Canvas, Gemini Data Science Agent (`Gemini 3.0 Flash`), BigQuery DataFrames 2.0 (`bigframes`), BigQuery ML (`BOOSTED_TREE_CLASSIFIER`, `ARIMA_PLUS`), and Managed Service for Apache Spark 4.0.
2. **Complete Local (\$0) Implementation (`local/`):** 100% free, reproducible local pipeline using SQLite, pandas, NumPy, Matplotlib, Seaborn, and scikit-learn — zero cloud billing or API keys required.

---

## Key Features

- **Deterministic Synthetic Data Generator** (`seed=42`, stdlib only) with intentional missing values, negative POS glitches, extreme bulk outliers, class imbalance (19.3%), and cryptic legacy columns (`cust_tier_cd`, `rev_adj_flg`, `chnl_src_id`).
- **SQLite Analytics Views** faithfully mirroring `sql/01_create_analytics_views.sql` (`v_customer_churn_features`, `v_daily_region_revenue`), reconciled to the penny (**\$5,320,722.41**, `diff = $0.00`).
- **Comprehensive EDA & Campaign Merge** with 6 labeled charts, 7 breakdown CSVs, and key-integrity verification.
- **Leak-Safe Churn Prediction & Explainability** (`Pipeline + ColumnTransformer`, 5-fold CV threshold tuning with untouched test set, 17-feature leakage-conservative ablation, permutation importance, and high-LTV risk queue).
- **Chronologically Validated 30-Day Revenue Forecasting** (Train/Val/Test split, zero shuffling, 6-model benchmark, natural unforced bottom-up vs. top-down comparison).
- **Data-Driven Customer Segmentation** (`log1p` + `StandardScaler` + `PCA` + `K-Means` evaluated across `K = 2..10` with Silhouette, Davies-Bouldin, and 5-seed ARI stability).
- **Formal Semantic Gap Audit & Targeted Remediation** (`local/outputs/semantic_audit/` & `remediation/`) with zero CRITICAL gaps and a passing automated test suite.

---

## Architecture

```mermaid
flowchart LR
  GEN["generate_auraretail_data.py\n(5 CSVs, seed=42)"] --> DB["SQLite: auraretail.db\n+ Analytics Views"]
  DB --> EDA["Stage 3: EDA\n(pandas / seaborn)"]
  DB --> CH["Stage 4: Churn ML\n(Pipeline + 5-fold CV)"]
  DB --> FC["Stage 5: Forecasting\n(Holt / SES / Rolling / Ridge)"]
  DB --> SG["Stage 6: Segmentation\n(PCA 5D + K-Means K=3)"]
  EDA --> AU["Stage 7 & 7B:\nSemantic Gap Audit\n& Remediation"]
  CH --> AU
  FC --> AU
  SG --> AU
```

*(Original Google Cloud architecture diagram: [`docs/images/architecture_diagram.jpg`](docs/images/architecture_diagram.jpg) · Day-in-the-life workflow: [`docs/images/day_in_the_life_workflow.jpg`](docs/images/day_in_the_life_workflow.jpg).)*

---

## Technology Stack

| Layer | Local (\$0) Path | Google Cloud Path (Untouched Blueprint) |
|---|---|---|
| Data Generation | Python 3.10+ stdlib | Python 3.10+ stdlib |
| Warehouse & SQL Views | SQLite 3 (`local/sql/01_create_analytics_views_sqlite.sql`) | BigQuery (`sql/01_create_analytics_views.sql`) |
| EDA & Visualization | pandas, NumPy, Matplotlib, Seaborn | Colab Enterprise + Gemini Data Science Agent |
| Churn ML & XAI | scikit-learn (`Pipeline`, permutation importance, masking) | BigQuery ML (`BOOSTED_TREE_CLASSIFIER`) + BigFrames 2.0 |
| Revenue Forecasting | NumPy/scikit-learn (Holt, SES, RollingMean, Ridge) | BigQuery ML (`ARIMA_PLUS`) |
| Customer Segmentation | scikit-learn (`PCA`, `KMeans`) | Managed Service for Apache Spark 4.0 (Spark Connect) |

---

## Repository Structure

```text
project-01-data-science-agent/
├── EXECUTIVE_REPORT.md                       # 16-section recruiter-ready executive report
├── README.md                                 # Project overview & quickstart (this file)
├── AGENTS.md                                 # Agent skill & SQL guardrail instructions
├── .agents/skills/auraretail-dsa-lab/        # Interactive guided lab skill
├── config/custom_instructions.md             # Gemini in Colab Enterprise custom instructions
├── data/
│   ├── generate_auraretail_data.py           # Zero-dependency synthetic dataset generator
│   └── sample_marketing_campaigns.csv        # 6 marketing campaigns (CSV join workflow)
├── infra/                                    # GCP setup, BQ loader, cleanup scripts (untouched)
├── sql/                                      # Original BigQuery SQL templates (untouched)
├── notebooks/                                # Original Colab Enterprise notebook & prompt playbook
├── docs/                                     # Implementation guide, diagrams, local summary
├── local/                                    # Complete $0 local implementation
│   ├── README.md                             # Canonical vs. earlier prototype index
│   ├── data_dictionary.md                    # Single source of truth for metrics & legacy codes
│   ├── requirements-local.txt                # Verified local dependency pins (incl. joblib)
│   ├── run_all.py                            # Canonical end-to-end runner (Stages 1-7)
│   ├── sql/01_create_analytics_views_sqlite.sql
│   ├── stage1_verify_data.py
│   ├── stage2_sqlite_analytics.py
│   ├── stage2_sqlite_verify.py
│   ├── stage3_comprehensive_eda.py
│   └── outputs/
│       ├── eda/                              # 6 charts, 7 CSVs, JSON, EDA_REPORT.md
│       ├── churn/                            # train_churn_model.py, joblib, 5 charts, report
│       ├── forecasting/                      # forecast_revenue.py, 6 charts, CSVs, report
│       ├── segmentation/                     # segment_customers.py, joblib, 7 charts, report
│       └── semantic_audit/                   # Audit deliverables + remediation/
├── tests/
│   ├── test_local_pipeline.py                # Automated canonical local test suite
│   └── validate_project.py                   # Original repo validation suite
├── .env.example                              # GCP configuration template (no secrets)
└── requirements.txt                          # Original GCP + local dependencies
```

---

## Local (\$0) Quickstart — Windows PowerShell

```powershell
# 1. Navigate to the project directory
cd project-01-data-science-agent

# 2. Install lightweight local dependencies (Python 3.10+ tested)
pip install -r local/requirements-local.txt

# 3. Run the complete canonical pipeline (Stages 1-7)
python local/run_all.py

# 4. Run automated verification tests
python tests/test_local_pipeline.py
```

*(Step-by-step per-stage commands are documented in [`local/outputs/semantic_audit/SEMANTIC_GAP_AUDIT.md`](local/outputs/semantic_audit/SEMANTIC_GAP_AUDIT.md). **Dashboard note:** No web dashboard server / Streamlit app is implemented — all outputs are CLI pipelines, SQLite DB, CSV/JSON files, PNG charts, and Markdown reports.)*

---

## Example Verified Results

### Dataset & SQL Reconciliation
- **5,000** customers (**19.30%** churn), **29,300** raw orders (**26,363** strictly clean orders), **2,493** support tickets, **43,614** web events, **6** campaigns.
- Clean net revenue (`rev_adj_flg = 'N' AND net_amount_usd > 0`): **\$5,320,722.41** (reconciled identically across both SQLite views; naive sum overstates revenue by **+\$547,126.04 / +10.28%**).

### Churn Prediction (Held-Out 20% Test, CV-Tuned Threshold = `0.67`)
| Model | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| `Dummy_MostFrequent_Baseline` | 0.5000 | 0.1930 | 0.0000 | 0.0000 | 0.0000 |
| **`LogisticRegression_Balanced`** *(threshold 0.67)* | **0.8747** | **0.7280** | **0.6544** | **0.7358** | **0.6927** |
| `HistGradientBoosting_Balanced` *(threshold 0.50)* | 0.8685 | 0.7050 | 0.5680 | 0.7358 | 0.6411 |
| `RandomForest_Balanced` *(threshold 0.50)* | 0.8670 | 0.7087 | 0.5495 | 0.7772 | 0.6438 |

### 30-Day Revenue Forecast (`2026-10-31` → `2026-11-29`, Untouched Oct 2026 Test)
| Series | Selected Model | Test MAE | Test RMSE | Test WAPE | 30-Day Forecast |
|---|---|---:|---:|---:|---:|
| **`TOTAL_ALL_REGIONS`** | `HoltDampedTrend` | \$2,757.94 | \$3,227.02 | **19.73%** | **\$420,006.68** |
| North America | `RollingMean_28d` | \$1,861.44 | \$2,402.17 | 30.41% | \$183,497.38 |
| Europe | `HoltDampedTrend` | \$938.65 | \$1,105.56 | 25.39% | \$133,356.50 |
| APAC | `HoltDampedTrend` | \$969.53 | \$1,176.39 | 33.46% | \$85,331.14 |
| LATAM | `SimpleExpSmoothing` | \$683.62 | \$756.64 | 54.14% | \$40,345.88 |

### Customer Segmentation (`PCA_5D` [89.11% var] + `KMeans K=3`, Silhouette = `0.3007`)
| Cluster | Segment | Customers | Revenue Share | Avg LTV | Return % | Churn % *(Desc.)* |
|---:|---|---:|---:|---:|---:|---:|
| **C0** | High-Value Loyal Customers | 2,250 (45.0%) | **83.47%** | \$1,973.88 | 9.40% | **3.87%** |
| **C1** | Low-Engagement Customers | 2,423 (48.5%) | 15.91% | \$349.34 | 3.33% | 29.30% |
| **C2** | High-Return Lapsing Customers | 327 (6.5%) | 0.62% | \$101.01 | **75.31%** | **51.38%** |

---

## Project Charts (Generated Locally)

![Demographics, Loyalty Tiers & Churn](local/outputs/eda/01_demographics_tiers_churn.png)
![Churn Threshold Tuning](local/outputs/churn/threshold_comparison.png)
![30-Day Regional Revenue Forecasts](local/outputs/forecasting/04_forecast_with_intervals.png)
![Customer Segment Profile Heatmap](local/outputs/segmentation/06_segment_profile_comparison.png)

---

## Original Google Cloud Quickstart (Optional — Requires Active GCP Billing)

```bash
cp .env.example .env
# Edit .env with PROJECT_ID, REGION (e.g., us-central1), and PRINCIPAL_EMAIL
./infra/01_enable_apis_and_iam.sh
./infra/02_load_bigquery_dataset.sh
# Follow docs/IMPLEMENTATION_GUIDE.md for Data Canvas, Colab Enterprise, BigFrames, BQML & Spark 4.0
./infra/99_cleanup.sh
```

> **Interactive Guided Lab:** Open this repo in Antigravity and type **`Start the lab`** to activate [`.agents/skills/auraretail-dsa-lab/SKILL.md`](.agents/skills/auraretail-dsa-lab/SKILL.md).

---

## Limitations, Cloud Differences & Future Improvements

- **Cloud vs. local (`G-02`):** Workshop GCP credits expired, so BigQuery Data Canvas, Gemini Data Science Agent UI, BigFrames 2.0, BQML, and Managed Spark 4.0 are preserved as runnable blueprints rather than executed live. Local `scikit-learn` / pure-NumPy models are *functional* equivalents, not technically identical engines.
- **Snapshot churn & approximations (`G-05`, `G-10`, `G-11`):** No `churn_date` column exists (mitigated via 17-feature ablation: **0.8198** ROC-AUC); `shap` and `statsmodels` are omitted to avoid extra installs.
- **Original test suite (`G-07`):** `tests/validate_project.py` passes 4/6 checks (generator, notebook AST, SQL templates, zero-secret scan); `docs/BLOG_POST.md` is absent in this checkout, and `bash -n` requires Linux/Cloud Shell.
- **Future improvements:** Execute live on GCP for Part 1 screenshots, add **Part 2 (Knowledge Catalog & Context Sets)** for semantic governance, add optional `shap` / `statsmodels` SARIMAX, and build an interactive Streamlit dashboard.

## Security Note

This repository contains **zero credentials, project IDs, API keys, or PII**. All generated bulk datasets (`data/generated/`) and `.env` files are gitignored.
