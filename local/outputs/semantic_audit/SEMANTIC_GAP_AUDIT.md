# Stage 7: Comprehensive Semantic Gap Audit Report

> **AUDIT-ONLY NOTICE:** Zero source files, original SQL files, or Stage 1–6 outputs were modified, deleted, or "silently fixed." Every statement below is backed by direct file inspection and read-only execution of `local/outputs/semantic_audit/run_audit_checks.py`.

---

## 1. Executive Summary

| Metric | Count / Result |
|---|---:|
| **Original Requirements Examined** | **13** |
| Fully Equivalent | **3** (Data Generation, SQL Analytics Views, Semantic Gap Diagnostic) |
| Partially Equivalent | **9** (Local functional mirrors — not falsely labeled GCP cloud services!) |
| Not Implemented | **1** (Live Gemini Data Science Agent UI — credits expired) |
| **Gaps Found (Severity)** | **0 CRITICAL**, **3 HIGH**, **6 MEDIUM**, **5 LOW** (**14 total**) |
| **`tests/test_local_pipeline.py`** | **PASS** (exit 0 — covers earlier prototype outputs only; see G-03) |
| **`tests/validate_project.py`** | **FAIL** (exit 1 — 4/6 sub-checks PASS, 2/6 FAIL: missing `docs/BLOG_POST.md` & Windows `bash -n`) |
| **Zero-Secret / Zero-PII Scan** | **PASS** (69 tracked files scanned, 0 violations) |
| **Cloud Cost Incurred** | **\$0.00** |

**Overall Readiness:** **Portfolio-ready with minor targeted remediation.** There are **zero CRITICAL errors** in revenue math (`\$5,320,722.41` reconciled across Stage 1, 2, 3, and 5), zero ID/target leakage in modeling, and zero leaked secrets. The three HIGH items are: (1) Stage 5 `LATAM` `Naive_LastValue` forecast miss & +7.29% regional-vs-total discrepancy, (2) expected unexecuted cloud-only services due to expired credits, and (3) aligning `local/run_all.py` + `tests/test_local_pipeline.py` to the newer canonical per-stage folders.

---

## 2. Original Requirements vs. Local Implementation

Original docs inspected: `README.md`, `AGENTS.md`, `.agents/skills/auraretail-dsa-lab/SKILL.md`, `sql/01_create_analytics_views.sql`, `sql/02_bqml_churn_model.sql`, `sql/03_bqml_revenue_forecast.sql`, `notebooks/01_day_in_the_life_dsa_walkthrough.ipynb`, `notebooks/dsa_prompt_playbook.md`, `docs/IMPLEMENTATION_GUIDE.md`, `requirements.txt`, `tests/validate_project.py`.

See full matrix in `stage_compliance_matrix.csv`. Key semantic distinctions:
- **Local `scikit-learn` ≠ BigQuery ML / Spark 4.0:** Technically different engines; *functionally* equivalent for demonstrating churn classification, explainability, forecasting, and PCA + K-Means locally.
- **Original BigQuery SQL (`sql/*.sql`):** **100% preserved untouched** and still passes `validate_project.check_sql_files()`.
- **Original Notebook (`01_day_in_the_life_dsa_walkthrough.ipynb`):** **100% preserved untouched**; all 10 code cells pass AST syntax parsing.

---

## 3. Stage-by-Stage Audit Findings

- **Stage 1 (Data Generation) — FULLY EQUIVALENT:** All 5 CSVs in `data/generated/` verified byte-for-byte reproducible (SHA-256 identical), 0 duplicates, 0 orphan foreign keys, exact traps (`age_band` 194 nulls, `csat_score` 154 nulls, 78 negative orders, max \$12,829.09, 19.3% churn). Minor doc mismatch only (`G-14`: docstring `~21%` vs. actual `19.3%`).
- **Stage 2 (SQLite Analytics) — FULLY EQUIVALENT:** `local/sql/01_create_analytics_views_sqlite.sql` faithfully adapts BigQuery SQL functions (`COUNTIF`, `SAFE_DIVIDE`, `DATE_DIFF`, `STRING`→`TEXT`) without altering business logic. Both views reconcile to **\$5,320,722.41** (`diff = \$0.00`).
- **Stage 3 (EDA & Campaign Merge) — FULLY EQUIVALENT (Python EDA):** All 6 charts, 7 breakdown CSVs, JSON, and `EDA_REPORT.md` verified. Left join kept 5,000 rows with 0 unmatched non-null campaign IDs (`2,132` missing attribution). Minor caveat (`G-13`): synthetic campaign targeting aligns with `target_tier_cd` only 32.50% of the time. *(Interactive BigQuery Data Canvas UI & Gemini DSA chat panel are cloud-only — `G-02`.)*
- **Stage 4 (Churn Prediction) — PARTIALLY EQUIVALENT (Exceeds BQML Validation):** Mirrors exact 22 features, excludes `customer_id`/`churned`, uses `Pipeline + ColumnTransformer`, tunes threshold strictly via 5-fold CV OOF (`0.67`, test untouched!), achieves **ROC-AUC `0.8747`**, **PR-AUC `0.7280`**, **F1 `0.6927`** on held-out test, exports top-30 high-LTV risk accounts with no unnecessary PII, and runs a leakage-conservative ablation (**`0.8198` ROC-AUC**). Gaps: snapshot label ambiguity (`G-05`), occlusion masking vs. exact Shapley (`G-10`).
- **Stage 5 (Revenue Forecasting) — PARTIALLY EQUIVALENT:** Strict chronological Train/Val/Test split with zero shuffling and exact **\$5,320,722.41** preservation. `TOTAL_ALL_REGIONS` scores **19.73% test WAPE** (`\$420,006.68` forecast). **Key gaps caught:**
  - **G-01 (HIGH):** Regional forecast sum (`\$450,613.74`) diverges from `TOTAL_ALL_REGIONS` (`\$420,006.68`) by **+\$30,607.06 (+7.29%)**, and `LATAM` selected `Naive_LastValue` (**105.49% test WAPE**!).
  - **G-04 (MEDIUM):** `regional_contribution.clean_orders` sums **29,300 raw orders**, while `category_contribution.clean_orders` sums **26,363 clean orders**.
  - **G-11 (LOW):** No `ARIMA_PLUS` / `statsmodels` SARIMAX or automatic step-change detection.
- **Stage 6 (Customer Segmentation) — PARTIALLY EQUIVALENT:** Retains all 5,000 customers, excludes `customer_id`/`churned`, tests `PCA_5D` vs. `Full_Scaled_9D` honestly (`PCA_5D` won on every metric!), evaluates `K=2..10` with Silhouette (`0.3007`), Davies-Bouldin (`1.2542`), and ARI stability (`0.9988`), picking **`K=3`** from data rather than defaulting to `K=4`. Reproducible & picklable joblib bundle verified.

---

## 4. Schema-Level Semantic Gap Check (Original AuraRetail Tables)

Naive `SUM(net_amount_usd)` = **\$5,867,848.45** vs. Governed Clean Revenue = **\$5,320,722.41** → **+\$547,126.04 (+10.28%) overstatement** when `rev_adj_flg = 'Y'` (2,865 rows) and negative glitches (78 rows) are undocumented! Likewise `cust_tier_cd` (`1`=Enterprise VIP vs `3`=Standard) risks inverted targeting, `chnl_src_id` (`10/20/30/40`) lacks descriptions, and `refund_policy.pdf` is unavailable to SQL queries.

---

## 5. Reproducibility Assessment & Windows PowerShell Commands

12/15 reproducibility checks PASS, 1 PARTIAL (`R-09`), 2 FAIL (`R-03`, `R-13`). See full table in `reproducibility_checklist.csv`.

- **Biggest clone risk:** `requirements.txt` omits `joblib` and pins `numpy>=1.26.4,<2.0.0` (while tested Python 3.10.11 environment has `numpy 2.2.6`).
- **Exact Windows PowerShell commands to reproduce canonical Stages 1–6 today:**

```powershell
cd project-01-data-science-agent
# Stage 1 (generate & verify CSVs)
python data/generate_auraretail_data.py --customers 5000 --seed 42 --output-dir data/generated --campaigns-csv data/generated/sample_marketing_campaigns.csv
python local/stage1_verify_data.py
# Stage 2 (SQLite DB + views + query verification)
python local/stage2_sqlite_analytics.py
python local/stage2_sqlite_verify.py
# Stage 3 (EDA + charts + campaign merge)
python local/stage3_comprehensive_eda.py
# Stage 4 (leak-safe churn pipeline)
python local/outputs/churn/train_churn_model.py
# Stage 5 (chronological forecasting + BI)
python local/outputs/forecasting/forecast_revenue.py
# Stage 6 (PCA + K-Means segmentation)
python local/outputs/segmentation/segment_customers.py
# Stage 7 (read-only audit evidence collector)
python local/outputs/semantic_audit/run_audit_checks.py
```

---

## 6. Stop Condition Confirmed

No fixes have been applied, no Stage 8 work has begun, and no original SQL or Stage 1–6 files were altered. See `recommended_remediation_plan.md` for prioritized next steps.
