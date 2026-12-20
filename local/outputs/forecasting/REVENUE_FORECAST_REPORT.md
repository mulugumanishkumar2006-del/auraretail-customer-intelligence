# Stage 5: Revenue Forecasting & Business Intelligence Report

> **100% local (\$0)** reproduction of [`sql/03_bqml_revenue_forecast.sql`](../../../sql/03_bqml_revenue_forecast.sql) using SQLite (read-only), pandas, NumPy, scikit-learn, Matplotlib, and Seaborn. Original SQL files and Stage 1–4 outputs remain untouched.

---

## 1. Original BigQuery ML Workflow vs. Local Mirror

`sql/03_bqml_revenue_forecast.sql` trains a multi-series `ARIMA_PLUS` model (`revenue_arima_plus_v1`) on `v_daily_region_revenue`:
- **Columns:** `order_date` (timestamp), `region` (series ID), `daily_net_revenue` (target).
- **Frequency & horizon:** Daily revenue, **30-day forward horizon**, 95% confidence level.
- **Built-in features:** `AUTO_ARIMA = TRUE`, `HOLIDAY_REGION = 'US'`, `CLEAN_SPIKES_AND_DIPS = TRUE`, `ADJUST_STEP_CHANGES = TRUE`, `DECOMPOSE_TIME_SERIES = TRUE`.

| BigQuery ML Component | Local Implementation (`forecast_revenue.py`) |
|---|---|
| `ARIMA_PLUS` (`AUTO_ARIMA = TRUE`) | 6-model benchmark: `Naive_LastValue`, `SeasonalNaive_7d`, `RollingMean_28d`, `SimpleExpSmoothing` (val-tuned alpha), `HoltDampedTrend`, `Ridge_TrendSeasonality` (`statsmodels` not installed) |
| `CLEAN_SPIKES_AND_DIPS = TRUE` | Upper-tail IQR spike capping fit **strictly on training rows** (never peeks at val/test) |
| `HORIZON = 30`, `confidence_level = 0.95` | 30-day forward forecast (`2026-10-31` → `2026-11-29`) with empirical `±1.96 × test_residual_std` intervals |
| Internal BQML time-series evaluation | Strict chronological **Train (`2025-11-10`→`2026-08-31`) / Val (`2026-09`) / Test (`2026-10`)** split |
| `ML.EXPLAIN_FORECAST` | Day-of-week averages, monthly trend/MoM changes, regional & category revenue contributions |

*Key difference:* BQML `ARIMA_PLUS` performs automated differencing, holiday regressors, and step-change detection natively. Our local pipeline uses transparent statistical & linear baselines without installing extra packages.

---

## 2. Prepared Time Series & Data Hygiene

- **Source:** Read-only `v_daily_region_revenue` (`data/generated/auraretail.db`), preserving the exact Stage 2 clean revenue formula (`rev_adj_flg = 'N' AND net_amount_usd > 0`).
- **Date range:** `2025-11-10` → `2026-10-30` (**355 calendar days**).
- **Reconciled total clean revenue:** **\$5,320,722.41** (exact match to Stage 2).
- **Checks passed:** 0 duplicate `(order_date, region)` rows, 0 negative daily revenues, 0 raw NULLs.
- **Missing dates filled with \$0.00:** **5** `(date, region)` rows (`Europe`: 2 zero-revenue days; `LATAM`: 7 including those gap days — note `v_daily_region_revenue` omits zero-order days and keeps days that only had adjusted/negative orders as \$0.00).
- **Unusual periods identified:**
  - `2025-11` (**partial month**, 21 days observed, \$39,550.99) and early December 2025 show a clear ramp-up step-change (`2025-12` jumped +646.54% MoM to \$295,264.00) visible in `01_historical_daily_revenue.png`.
  - `2026-10` (**partial by 1 day**, 30 of 31 days observed, ending `2026-10-30`).
  - **1 spike day** exceeded the total daily IQR upper fence (**\$29,540**).

Saved to: `local/outputs/forecasting/prepared_daily_revenue.csv`.

---

## 3. Forecasting Metrics (In Simple Business Language)

- **MAE (Mean Absolute Error):** Average dollar miss per day. *Easy to explain to executives:* "On average, our daily forecast was off by \$X."
- **RMSE (Root Mean Squared Error):** Like MAE, but penalizes large misses more heavily — useful when big unexpected swings hurt inventory/staffing more than small misses.
- **MAPE (Mean Absolute Percentage Error):** Average % miss per day. **Zero-day safeguard:** skips any day with `actual = 0` so division by zero never occurs (0 days were skipped on the October 2026 test set).
- **WAPE (Weighted Absolute Percentage Error):** Total absolute dollar error divided by total actual revenue (`SUM|err| / SUM|actual|`). Usually the **fairest** metric across high- and low-volume regions because one tiny \$100 day can't blow up the percentage!

---

## 4. Model Comparison (Strict Chronological Validation → Test)

- **Train:** `2025-11-10` → `2026-08-31` (295 days)
- **Validation (model & alpha selection ONLY):** `2026-09-01` → `2026-09-30` (30 days)
- **Held-Out Test (untouched final evaluation):** `2026-10-01` → `2026-10-30` (30 days)

### Selected Model per Series (Chosen Strictly by Validation RMSE)

| Series | Selected Model | Val RMSE | Test MAE | Test RMSE | Test MAPE | Test WAPE | 30-Day Forecast (`2026-10-31`→`2026-11-29`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`TOTAL_ALL_REGIONS`** | `HoltDampedTrend` (α=0.5) | \$3,379.12 | \$2,757.94 | \$3,227.02 | 21.29% | **19.73%** | **\$420,006.66** |
| North America | `RollingMean_28d` | \$1,548.39 | \$1,861.44 | \$2,402.17 | 33.72% | 30.41% | \$183,497.38 |
| Europe | `HoltDampedTrend` (α=0.5) | \$1,444.78 | \$938.65 | \$1,105.56 | 31.82% | **25.39%** | \$133,356.50 |
| APAC | `HoltDampedTrend` (α=0.5) | \$1,310.04 | \$969.53 | \$1,176.39 | 32.96% | 33.46% | \$85,331.14 |
| LATAM | `SimpleExpSmoothing` (α=0.05) | \$1,060.49 | \$683.62 | \$756.64 | 77.85% | **54.14%** | \$40,345.88 |

*(Full 30-row table comparing all 6 models across all 5 series is in `model_comparison.csv`.)*

> **Stage 7B Update (G-01 & G-04):** Single-day Naive_LastValue is kept in model_comparison.csv as a benchmark baseline but excluded from 30-day multi-step auto-selection. LATAM now selects SimpleExpSmoothing (alpha=0.05, test WAPE 54.14%, down from 105.49%). Natural unforced gap between sum of 4 regional forecasts (\,530.84) and TOTAL_ALL_REGIONS (\,006.68) is +\,524.16 (+5.36%), with zero arbitrary scaling applied.

### Forecasted Revenue by Month (Sum of 4 Regional Models)
- `2026-10` *(only 1 forecasted day: Oct 31)*: **\$14,693.88**
- `2026-11` *(29 forecasted days: Nov 1–29)*: **\$427,836.96**
- *Note:* Predicted values are **model estimates**, not observed revenue, and the 95% empirical intervals (`lower_95_usd`–`upper_95_usd`) reflect historical residual variance — **they are NOT guaranteed revenue bounds**.

---

## 5. Business Intelligence Summary (Observed Revenue)

- **Regional Contribution** (`clean_net_revenue_usd` = **\$5,320,722.41**; `clean_orders` = **26,363** strictly clean orders; `total_distinct_orders` = **29,300** raw orders):
  - North America: **\$2,184,521.99 (41.06%)** | Europe: **\$1,473,235.06 (27.69%)** | APAC: **\$1,075,378.00 (20.21%)** | LATAM: **\$587,587.36 (11.04%)**
- **Category Contribution** (**26,363** strictly clean orders, `clean_net_revenue_usd` = **\$5,320,722.41**):
  - `Electronics`: **\$1,947,064.94 (36.59%)** | `Home_Living`: **\$1,093,074.48 (20.54%)** | `Footwear`: **\$864,246.73 (16.24%)** | `Apparel`: **\$596,314.90 (11.21%)** | `Beauty`: **\$432,555.49 (8.13%)** | `Accessories`: **\$387,465.87 (7.28%)**
- **MoM Trend (Full Months, `2026-01` → `2026-09`):** Revenue ranged between **\$450,381.13** (`2026-02`, −12.15% MoM) and **\$547,181.26** (`2026-08`, +6.91% MoM), then softened in `2026-09` (**\$474,292.89**, −13.32% MoM) and partial 30-day `2026-10` (**\$419,324.91**, −11.59% MoM).
- **Weekly Seasonality Check:** Very mild! Average total daily revenue ranges from **\$14,564.40** (Saturday) to **\$15,298.43** (Wednesday) — only a ~5% swing, explaining why `SeasonalNaive_7d` did not beat smoothed baselines.

---

## 6. Deliverables & Reproduction

All Stage 5 outputs live inside `local/outputs/forecasting/`:
- `forecast_revenue.py`, `prepared_daily_revenue.csv`, `model_comparison.csv`, `forecast_results.csv`, `forecast_metrics.json`, `REVENUE_FORECAST_REPORT.md`
- Charts: `01_historical_daily_revenue.png`, `02_monthly_revenue_trend.png`, `03_actual_vs_predicted_test.png`, `04_forecast_with_intervals.png`, `05_regional_revenue_contribution.png`, `06_category_revenue_contribution.png`

```powershell
cd project-01-data-science-agent
python local/outputs/forecasting/forecast_revenue.py
```

### Limitations
1. Synthetic data has only 355 days (~1 year) — not enough history for true annual seasonality modeling.
2. Early simulation ramp-up (Nov–mid-Dec 2025) introduces a step-change that pulls long-window regression trend estimates down slightly unless modeled explicitly.
3. Cloud-only BigQuery ML `ARIMA_PLUS` was not executed (\$0 local mode).
