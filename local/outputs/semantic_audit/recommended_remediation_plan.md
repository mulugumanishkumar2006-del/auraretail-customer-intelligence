# Recommended Remediation Plan (Prioritized — Not Yet Implemented)

> **Audit-only notice:** Per Stage 7 rules, **none** of the fixes below have been applied yet. Review and approve before moving to Stage 8 remediation.

---

## Priority 1 — High-Impact Analytical & Testing Fixes (~15 minutes)

1. **G-01 (Stage 5 — Forecasting `LATAM` & Hierarchical Consistency):**
   - Exclude single-day `Naive_LastValue` from automatic model selection on intermittent/noisy daily series (or require a rolling/smoothed minimum baseline).
   - Reconcile regional 30-day forecasts proportionally to `TOTAL_ALL_REGIONS` (`\$420,006.68`, 19.73% WAPE) so regional budgets add up exactly (`diff = \$0.00` instead of `+\$30,607.06 / +7.29%`).
   - Re-run `forecast_revenue.py` and refresh `forecast_metrics.json` & `REVENUE_FORECAST_REPORT.md`.

2. **G-03 (Unified Runner & Test Suite):**
   - Update `local/run_all.py` to execute the canonical Stage 1–6 scripts (`stage1_verify_data.py`, `stage2_sqlite_analytics.py`, `stage3_comprehensive_eda.py`, `outputs/churn/train_churn_model.py`, `outputs/forecasting/forecast_revenue.py`, `outputs/segmentation/segment_customers.py`).
   - Expand `tests/test_local_pipeline.py` to validate all canonical folders (`local/outputs/eda/`, `churn/`, `forecasting/`, `segmentation/`) plus forecast reconciliation and model artifact reloads.

---

## Priority 2 — Medium-Impact Accuracy, Hygiene & Reproducibility (~15 minutes)

3. **G-04 (Stage 5 — `clean_orders` Labeling):**
   - Rename `regional_contribution.clean_orders` (`29,300`) to `total_distinct_orders` OR compute strictly clean order counts (`26,363`) matching `category_contribution`.

4. **G-06 (Clean-Environment Dependency File):**
   - Add `local/requirements-local.txt` declaring exact tested versions (`pandas`, `numpy>=2.0`, `matplotlib`, `seaborn`, `scikit-learn`, `joblib`) so new clones can install locally without heavy GCP packages or numpy `<2.0` conflicts.

5. **G-08 & G-12 (Deduplicate Prototypes & Sync Top-Level Report):**
   - Move earlier prototype scripts/outputs (`local/stage3_eda.py`, `stage4_churn_prediction.py`, `stage5_revenue_forecasting.py`, `stage6_segmentation.py` and root `local/outputs/*.png/*.json/*.csv`) into `local/archive/` (preserving history cleanly).
   - Refresh `docs/LOCAL_IMPLEMENTATION_REPORT.md` to cite exclusively canonical per-stage metrics (`K=3` PCA 5D, reconciled forecasts, CV-tuned Stage 4).

6. **G-09 (Standalone Local Data Dictionary):**
   - Add `local/data_dictionary.md` documenting `cust_tier_cd`, `rev_adj_flg`, `chnl_src_id`, `net_amount_usd`, and the missing `refund_policy.pdf` rule (explaining how Part 2's Knowledge Catalog solves it in GCP).

---

## Priority 3 — Low-Impact Polish (Optional)

7. **G-07 (`validate_project.py` Windows Note):** Add a clear README note (or CI Linux workflow) explaining `bash -n` runs in Linux/Cloud Shell and noting `docs/BLOG_POST.md` is absent in this checkout.
8. **G-05 / G-10 / G-11 / G-13 / G-14 (Documented Limitations):** Keep honest disclosures on snapshot churn timing, masking vs. exact SHAP, pure-NumPy smoothing vs. `ARIMA_PLUS`, synthetic campaign targeting alignment (`32.50%`), and docstring `~21%` vs. actual `19.3%` churn.
9. **G-02 (Cloud Parity — Future):** Whenever Google Cloud credits/billing are available, run untouched `infra/`, `sql/`, and `notebooks/` scripts to capture live BigQuery Data Canvas, Gemini DSA, BigFrames 2.0, BQML, and Spark 4.0 screenshots.
