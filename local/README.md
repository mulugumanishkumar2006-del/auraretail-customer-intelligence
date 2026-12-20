# Local (\$0) Implementation Index — Canonical vs. Earlier Prototype Files

To preserve every earlier artifact without deleting Stage 1–6 work, use this table to navigate the **canonical** scripts and outputs.

## Canonical Scripts & Output Folders (Use These!)

| Stage | Canonical Script | Canonical Output Folder |
|---|---|---|
| **Stage 1: Data Gen & Verify** | `data/generate_auraretail_data.py`, `local/stage1_verify_data.py` | `data/generated/*.csv` *(gitignored)* |
| **Stage 2: SQLite Analytics** | `local/stage2_sqlite_analytics.py`, `local/sql/01_create_analytics_views_sqlite.sql`, `local/stage2_sqlite_verify.py` | `data/generated/auraretail.db` *(gitignored)* |
| **Stage 3: Comprehensive EDA** | `local/stage3_comprehensive_eda.py` | `local/outputs/eda/` |
| **Stage 4: Churn Prediction + XAI** | `local/outputs/churn/train_churn_model.py` | `local/outputs/churn/` |
| **Stage 5: Revenue Forecasting + BI** | `local/outputs/forecasting/forecast_revenue.py` | `local/outputs/forecasting/` |
| **Stage 6: PCA + K-Means Segmentation** | `local/outputs/segmentation/segment_customers.py` | `local/outputs/segmentation/` |
| **Stage 7: Semantic Gap Audit** | `local/outputs/semantic_audit/run_audit_checks.py` | `local/outputs/semantic_audit/` |
| **Stage 7B: Remediation** | *(See report)* | `local/outputs/semantic_audit/remediation/` |

## Earlier Prototype Files (Retained for History — Superseded)
- `local/stage3_eda.py`, `local/stage4_churn_prediction.py`, `local/stage5_revenue_forecasting.py`, `local/stage6_segmentation.py`
- Root-level files directly inside `local/outputs/` (`stage3_*.png`, `stage4_*.png`, `stage5_*.png`, `stage6_*.png`, etc.)

*(Reference: `local/data_dictionary.md` defines the single source of truth for clean revenue and order counts. Install local dependencies with `pip install -r local/requirements-local.txt`.)*
