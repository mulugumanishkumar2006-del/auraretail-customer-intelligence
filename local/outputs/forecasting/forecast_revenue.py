#!/usr/bin/env python3
"""Stage 5: Revenue Forecasting & Business Intelligence Pipeline (100% Local, $0).

Mirrors sql/03_bqml_revenue_forecast.sql using read-only SQLite data and zero extra
packages (pandas, NumPy, scikit-learn, Matplotlib, Seaborn).

Strict chronological split (ZERO random shuffling, ZERO future leakage):
  - Train      : 2025-11-10 -> 2026-08-31 (295 days)
  - Validation : 2026-09-01 -> 2026-09-30 (30 days)  -> model & param selection ONLY here
  - Test       : 2026-10-01 -> 2026-10-30 (30 days)  -> untouched final evaluation
  - Forecast   : 2026-10-31 -> 2026-11-29 (30 days)  -> refit on full history
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import Ridge

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent.parent
DB_PATH = ROOT / "data" / "generated" / "auraretail.db"
HORIZON = 30
Z_95 = 1.96
VAL_START = pd.Timestamp("2026-09-01")
VAL_END = pd.Timestamp("2026-09-30")
TEST_START = pd.Timestamp("2026-10-01")
TEST_END = pd.Timestamp("2026-10-30")


def safe_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(err)) / denom * 100.0) if denom > 0 else 0.0
    nz_mask = y_true > 0
    zero_days = int((~nz_mask).sum())
    mape = float(np.mean(np.abs(err[nz_mask] / y_true[nz_mask])) * 100.0) if nz_mask.any() else None
    return {
        "mae_usd": round(mae, 2),
        "rmse_usd": round(rmse, 2),
        "mape_pct": round(mape, 2) if mape is not None else None,
        "mape_zero_days_skipped": zero_days,
        "wape_pct": round(wape, 2),
    }


def ses_forecast(train: np.ndarray, horizon: int, alpha: float) -> np.ndarray:
    """Simple Exponential Smoothing (pure NumPy)."""
    level = float(train[0])
    for x in train[1:]:
        level = alpha * float(x) + (1.0 - alpha) * level
    return np.full(horizon, max(0.0, level), dtype=float)


def fit_best_ses(train: np.ndarray, val: np.ndarray) -> float:
    best_alpha, best_rmse = 0.2, float("inf")
    for alpha in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]:
        pred = ses_forecast(train, len(val), alpha)
        rmse = float(np.sqrt(np.mean((val - pred) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = alpha
    return best_alpha


def holt_linear_forecast(train: np.ndarray, horizon: int, alpha: float = 0.15, beta: float = 0.02) -> np.ndarray:
    """Holt's Damped Linear Trend Exponential Smoothing (pure NumPy, phi=0.9)."""
    phi = 0.90
    level = float(np.mean(train[:min(14, len(train))]))
    trend = 0.0
    for x in train:
        prev_level = level
        level = alpha * float(x) + (1.0 - alpha) * (level + phi * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * (phi * trend)
    preds = []
    damp_sum = 0.0
    for h in range(1, horizon + 1):
        damp_sum += phi ** h
        preds.append(max(0.0, level + damp_sum * trend))
    return np.array(preds, dtype=float)


def build_time_features(dates: pd.DatetimeIndex, start_date: pd.Timestamp) -> np.ndarray:
    t = (dates - start_date).days.to_numpy(dtype=float)
    dow = dates.dayofweek.to_numpy()
    feats = [t / 365.0]
    for d in range(1, 7):
        feats.append((dow == d).astype(float))
    for k in [1, 2]:
        feats.append(np.sin(2.0 * np.pi * k * t / 365.25))
        feats.append(np.cos(2.0 * np.pi * k * t / 365.25))
    return np.column_stack(feats)


def clip_spikes_upper_only(train: np.ndarray) -> tuple[np.ndarray, int]:
    """Fit spike cap on TRAIN ONLY (never look at val/test!)."""
    q1, q3 = np.percentile(train, [25, 75])
    upper = q3 + 2.5 * (q3 - q1)
    n_clipped = int((train > upper).sum())
    return np.minimum(train, upper), n_clipped


def predict_by_model(
    model_name: str,
    train_raw: np.ndarray,
    train_dates: pd.DatetimeIndex,
    future_dates: pd.DatetimeIndex,
    start_date: pd.Timestamp,
    horizon: int,
    ses_alpha: float = 0.15,
) -> np.ndarray:
    train_clean, _ = clip_spikes_upper_only(train_raw)
    if model_name == "Naive_LastValue":
        return np.full(horizon, max(0.0, float(train_raw[-1])), dtype=float)
    if model_name == "RollingMean_28d":
        return np.full(horizon, max(0.0, float(np.mean(train_clean[-28:]))), dtype=float)
    if model_name == "SeasonalNaive_7d":
        return np.array([max(0.0, float(train_raw[-7 + (h % 7)])) for h in range(horizon)], dtype=float)
    if model_name == "SimpleExpSmoothing":
        return ses_forecast(train_clean, horizon, alpha=ses_alpha)
    if model_name == "HoltDampedTrend":
        return holt_linear_forecast(train_clean, horizon, alpha=ses_alpha, beta=0.02)
    if model_name == "Ridge_TrendSeasonality":
        X_tr = build_time_features(train_dates, start_date)
        X_fu = build_time_features(future_dates, start_date)
        reg = Ridge(alpha=10.0)
        reg.fit(X_tr, train_clean)
        return np.maximum(0.0, reg.predict(X_fu))
    raise ValueError(f"Unknown model: {model_name}")


MODEL_LIST = [
    "Naive_LastValue",
    "SeasonalNaive_7d",
    "RollingMean_28d",
    "SimpleExpSmoothing",
    "HoltDampedTrend",
    "Ridge_TrendSeasonality",
]


# Single-day Naive_LastValue is benchmarked in model_comparison.csv but excluded from
# 30-day multi-step production auto-selection (prevents overfitting a single noisy day).
SELECTABLE_MODELS = [m for m in MODEL_LIST if m != "Naive_LastValue"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Read-only extraction from SQLite database
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        daily_raw = pd.read_sql_query(
            "SELECT order_date, region, daily_net_revenue, order_count FROM v_daily_region_revenue ORDER BY order_date, region",
            conn,
        )
        reg_clean_orders = pd.read_sql_query(
            """
            SELECT
              region,
              COUNT(DISTINCT order_id) AS clean_orders,
              ROUND(SUM(net_amount_usd), 2) AS clean_net_revenue_usd
            FROM orders
            WHERE rev_adj_flg = 'N' AND net_amount_usd > 0
            GROUP BY region
            """,
            conn,
        )
        cat_bi = pd.read_sql_query(
            """
            SELECT
              product_category,
              COUNT(DISTINCT order_id) AS clean_orders,
              ROUND(SUM(net_amount_usd), 2) AS clean_net_revenue_usd,
              ROUND(AVG(net_amount_usd), 2) AS avg_order_value_usd
            FROM orders
            WHERE rev_adj_flg = 'N' AND net_amount_usd > 0
            GROUP BY product_category
            ORDER BY clean_net_revenue_usd DESC
            """,
            conn,
        )
    finally:
        conn.close()

    # 2. Data hygiene & continuous calendar index per region
    daily_raw["order_date"] = pd.to_datetime(daily_raw["order_date"])
    dup_date_region = int(daily_raw.duplicated(subset=["order_date", "region"]).sum())
    neg_days = int((daily_raw["daily_net_revenue"] < 0).sum())
    null_vals = int(daily_raw.isna().sum().sum())
    assert dup_date_region == 0, "Duplicate (order_date, region) found!"
    assert neg_days == 0, "Negative daily revenue found!"
    assert null_vals == 0, "Null values in v_daily_region_revenue!"

    global_min = daily_raw["order_date"].min()
    global_max = daily_raw["order_date"].max()
    full_dates = pd.date_range(global_min, global_max, freq="D")
    regions = sorted(daily_raw["region"].unique().tolist())

    grid = pd.MultiIndex.from_product([full_dates, regions], names=["order_date", "region"]).to_frame(index=False)
    prepared = grid.merge(daily_raw, on=["order_date", "region"], how="left")
    missing_date_region_rows = int(prepared["daily_net_revenue"].isna().sum())
    prepared["daily_net_revenue"] = prepared["daily_net_revenue"].fillna(0.0)
    prepared["order_count"] = prepared["order_count"].fillna(0).astype(int)
    prepared["order_month"] = prepared["order_date"].dt.to_period("M").astype(str)
    prepared["day_of_week"] = prepared["order_date"].dt.day_name()
    prepared.to_csv(OUT / "prepared_daily_revenue.csv", index=False)

    # Confirm exact revenue preservation vs Stage 2
    total_clean_rev = round(float(prepared["daily_net_revenue"].sum()), 2)
    assert abs(total_clean_rev - 5320722.41) < 0.01, f"Revenue drift: {total_clean_rev}"

    # Check partial months & unusual days (IQR > 2.5 on total daily revenue)
    total_daily = (
        prepared.groupby("order_date", as_index=False)
        .agg(daily_net_revenue=("daily_net_revenue", "sum"), order_count=("order_count", "sum"))
        .sort_values("order_date")
    )
    q1_t, q3_t = np.percentile(total_daily["daily_net_revenue"], [25, 75])
    spike_fence_t = float(q3_t + 2.5 * (q3_t - q1_t))
    spike_days_df = total_daily[total_daily["daily_net_revenue"] > spike_fence_t]

    monthly_bi = (
        prepared.groupby(prepared["order_date"].dt.to_period("M").astype(str))
        .agg(
            observed_days=("order_date", "nunique"),
            total_distinct_orders=("order_count", "sum"),
            clean_net_revenue_usd=("daily_net_revenue", lambda s: round(float(s.sum()), 2)),
        )
        .reset_index()
        .rename(columns={"order_date": "order_month"})
    )
    monthly_bi["is_partial_month"] = monthly_bi["observed_days"] < pd.PeriodIndex(monthly_bi["order_month"], freq="M").days_in_month
    monthly_bi["mom_change_pct"] = (monthly_bi["clean_net_revenue_usd"].pct_change() * 100.0).round(2)

    reg_bi_raw = (
        prepared.groupby("region", as_index=False)
        .agg(
            total_distinct_orders=("order_count", "sum"),
            zero_revenue_days=("daily_net_revenue", lambda s: int((s == 0).sum())),
        )
    )
    reg_bi = (
        reg_clean_orders.merge(reg_bi_raw, on="region", how="left")
        .sort_values("clean_net_revenue_usd", ascending=False)
        .reset_index(drop=True)
    )
    assert int(reg_bi["clean_orders"].sum()) == int(cat_bi["clean_orders"].sum()), "Clean order count mismatch!"
    reg_bi["revenue_share_pct"] = (reg_bi["clean_net_revenue_usd"] / total_clean_rev * 100.0).round(2)
    cat_bi["revenue_share_pct"] = (cat_bi["clean_net_revenue_usd"] / float(cat_bi["clean_net_revenue_usd"].sum()) * 100.0).round(2)

    # 3. Chronological Train / Val / Test split & Forecasting for Total + each Region
    series_dict = {"TOTAL_ALL_REGIONS": total_daily.set_index("order_date")["daily_net_revenue"]}
    for r in regions:
        series_dict[r] = prepared[prepared["region"] == r].set_index("order_date")["daily_net_revenue"]

    comparison_rows = []
    forecast_rows = []
    selection_summary = {}
    total_test_preds = {}
    future_dates = pd.date_range(global_max + pd.Timedelta(days=1), periods=HORIZON, freq="D")

    for sname, s in series_dict.items():
        s = s.reindex(full_dates, fill_value=0.0)
        tr = s.loc[:VAL_START - pd.Timedelta(days=1)]
        va = s.loc[VAL_START:VAL_END]
        te = s.loc[TEST_START:TEST_END]
        tr_va = s.loc[:VAL_END]

        assert len(va) == 30 and len(te) == 30
        assert tr.index.max() < va.index.min() and va.index.max() < te.index.min()

        best_alpha = fit_best_ses(tr.to_numpy(dtype=float), va.to_numpy(dtype=float))

        val_scores = {}
        test_scores = {}
        for mname in MODEL_LIST:
            val_pred = predict_by_model(
                mname, tr.to_numpy(dtype=float), tr.index, va.index, global_min, len(va), ses_alpha=best_alpha
            )
            test_pred = predict_by_model(
                mname, tr_va.to_numpy(dtype=float), tr_va.index, te.index, global_min, len(te), ses_alpha=best_alpha
            )
            vm = safe_metrics(va.to_numpy(dtype=float), val_pred)
            tm = safe_metrics(te.to_numpy(dtype=float), test_pred)
            val_scores[mname] = vm
            test_scores[mname] = tm
            if sname == "TOTAL_ALL_REGIONS":
                total_test_preds[mname] = test_pred
            comparison_rows.append({
                "series": sname,
                "model": mname,
                "val_mae_usd": vm["mae_usd"],
                "val_rmse_usd": vm["rmse_usd"],
                "val_wape_pct": vm["wape_pct"],
                "test_mae_usd": tm["mae_usd"],
                "test_rmse_usd": tm["rmse_usd"],
                "test_mape_pct": tm["mape_pct"],
                "test_mape_zero_days_skipped": tm["mape_zero_days_skipped"],
                "test_wape_pct": tm["wape_pct"],
                "ses_alpha_tuned": best_alpha if "Exp" in mname or "Holt" in mname else None,
            })

        # Select model strictly by VALIDATION RMSE from multi-step eligible models
        # (Naive_LastValue remains reported in model_comparison.csv as benchmark only!)
        selected = min(SELECTABLE_MODELS, key=lambda m: val_scores[m]["rmse_usd"])

        # Calibrate empirical 95% residual std from held-out TEST errors (refit forecast on full history)
        sel_test_pred = predict_by_model(
            selected, tr_va.to_numpy(dtype=float), tr_va.index, te.index, global_min, len(te), ses_alpha=best_alpha
        )
        resid_std = float(np.std(te.to_numpy(dtype=float) - sel_test_pred))

        # Refit on full history for forward 30-day forecast (2026-10-31 -> 2026-11-29)
        fut_pred = predict_by_model(
            selected, s.to_numpy(dtype=float), s.index, future_dates, global_min, HORIZON, ses_alpha=best_alpha
        )
        lo_95 = np.maximum(0.0, fut_pred - Z_95 * resid_std)
        hi_95 = fut_pred + Z_95 * resid_std

        selection_summary[sname] = {
            "selected_by_val_rmse": selected,
            "ses_alpha_tuned_on_val": best_alpha,
            "val_metrics": val_scores[selected],
            "test_metrics": test_scores[selected],
            "test_residual_std_usd": round(resid_std, 2),
            "forecast_30d_total_usd": round(float(fut_pred.sum()), 2),
            "forecast_by_month": (
                pd.DataFrame({"dt": future_dates, "val": fut_pred})
                .groupby(future_dates.to_period("M").astype(str))["val"]
                .sum()
                .round(2)
                .to_dict()
            ),
        }

        for dt, vp, lo, hi in zip(future_dates, fut_pred, lo_95, hi_95):
            forecast_rows.append({
                "series": sname,
                "forecast_date": dt.strftime("%Y-%m-%d"),
                "forecast_month": dt.strftime("%Y-%m"),
                "model_used": selected,
                "predicted_revenue_usd": round(float(vp), 2),
                "lower_95_usd": round(float(lo), 2),
                "upper_95_usd": round(float(hi), 2),
            })

    comp_df = pd.DataFrame(comparison_rows)
    fc_df = pd.DataFrame(forecast_rows)
    comp_df.to_csv(OUT / "model_comparison.csv", index=False)
    fc_df.to_csv(OUT / "forecast_results.csv", index=False)

    # Forecasted revenue by month (regions summed vs total series)
    fc_regions_only = fc_df[fc_df["series"] != "TOTAL_ALL_REGIONS"]
    fc_monthly_regions = (
        fc_regions_only.groupby("forecast_month", as_index=False)["predicted_revenue_usd"]
        .sum()
        .rename(columns={"predicted_revenue_usd": "sum_regional_forecasts_usd"})
    )

    # Day-of-week seasonality summary
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_summary = (
        total_daily.assign(dow=total_daily["order_date"].dt.day_name())
        .groupby("dow")["daily_net_revenue"]
        .mean()
        .reindex(dow_order)
        .round(2)
    )

    # ==================================================================
    # 6 REQUIRED LABELED CHARTS inside local/outputs/forecasting/
    # ==================================================================

    # 1. Historical daily revenue
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.plot(total_daily["order_date"], total_daily["daily_net_revenue"] / 1e3, color="#1565C0", alpha=0.65, linewidth=1.0, label="Daily Clean Net Revenue")
    ax.plot(total_daily["order_date"], total_daily["daily_net_revenue"].rolling(14).mean() / 1e3, color="#E65100", linewidth=2.0, label="14-Day Rolling Mean")
    ax.axvspan(VAL_START, VAL_END, color="#FFB300", alpha=0.14, label="Validation (Sep 2026)")
    ax.axvspan(TEST_START, TEST_END, color="#E53935", alpha=0.12, label="Held-Out Test (Oct 2026)")
    ax.set_title("Historical Daily Clean Net Revenue (All Regions, 2025-11-10 to 2026-10-30)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Clean Net Revenue ($K USD)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "01_historical_daily_revenue.png", dpi=150)
    plt.close(fig)

    # 2. Monthly revenue trend (highlighting partial months)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    bar_colors = ["#90A4AE" if p else "#00897B" for p in monthly_bi["is_partial_month"]]
    bars = ax.bar(monthly_bi["order_month"], monthly_bi["clean_net_revenue_usd"] / 1e3, color=bar_colors)
    for b, val, part in zip(bars, monthly_bi["clean_net_revenue_usd"] / 1e3, monthly_bi["is_partial_month"]):
        tag = "*" if part else ""
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5, f"${val:.0f}K{tag}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("Monthly Clean Net Revenue Trend (* = Partial Month Coverage)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Clean Net Revenue ($K USD)")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(OUT / "02_monthly_revenue_trend.png", dpi=150)
    plt.close(fig)

    # 3. Actual vs predicted revenue on held-out test set (TOTAL_ALL_REGIONS)
    te_total = total_daily.set_index("order_date").loc[TEST_START:TEST_END, "daily_net_revenue"]
    sel_total = selection_summary["TOTAL_ALL_REGIONS"]["selected_by_val_rmse"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(te_total.index, te_total.values / 1e3, color="#263238", linewidth=2.2, marker="o", markersize=4, label="Actual (Test Oct 2026)")
    ax.plot(te_total.index, total_test_preds[sel_total] / 1e3, color="#00897B", linewidth=2.2, linestyle="-", label=f"Selected: {sel_total}")
    ax.plot(te_total.index, total_test_preds["SeasonalNaive_7d"] / 1e3, color="#EF6C00", linewidth=1.3, linestyle="--", alpha=0.85, label="SeasonalNaive_7d")
    ax.plot(te_total.index, total_test_preds["Ridge_TrendSeasonality"] / 1e3, color="#5E35B1", linewidth=1.3, linestyle=":", alpha=0.85, label="Ridge_TrendSeasonality")
    ax.set_title("Held-Out Test Period: Actual vs Predicted Daily Revenue (All Regions)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Net Revenue ($K USD)")
    ax.legend(fontsize=8, loc="upper right")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / "03_actual_vs_predicted_test.png", dpi=150)
    plt.close(fig)

    # 4. 30-day forward forecast with uncertainty intervals (Total + 4 regions)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8))
    axes = axes.flatten()
    for i, r in enumerate(regions):
        ax = axes[i]
        hist_r = series_dict[r].iloc[-90:]
        fcr = fc_df[fc_df["series"] == r]
        fdt = pd.to_datetime(fcr["forecast_date"])
        ax.plot(hist_r.index, hist_r.values, color="#546E7A", alpha=0.7, linewidth=1.1, label="Observed (last 90d)")
        ax.plot(fdt, fcr["predicted_revenue_usd"], color="#00897B", linewidth=2.0, label=f"Forecast ({fcr['model_used'].iloc[0]})")
        ax.fill_between(fdt, fcr["lower_95_usd"], fcr["upper_95_usd"], color="#00897B", alpha=0.16, label="95% Empirical Interval (Not Guaranteed)")
        tm = selection_summary[r]["test_metrics"]
        ax.set_title(f"{r} — 30d Forecast: ${fcr['predicted_revenue_usd'].sum():,.0f}\n(Test RMSE=${tm['rmse_usd']:,.0f}, WAPE={tm['wape_pct']:.1f}%)")
        ax.set_ylabel("Daily Net Revenue (USD)")
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("30-Day Regional Revenue Forecasts with 95% Empirical Intervals (2026-10-31 to 2026-11-29)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(OUT / "04_forecast_with_intervals.png", dpi=150)
    plt.close(fig)

    # 5. Regional revenue contribution
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bars_r = ax.bar(reg_bi["region"], reg_bi["clean_net_revenue_usd"] / 1e6, color=["#00695C", "#00897B", "#26A69A", "#80CBC4"])
    for b, pct in zip(bars_r, reg_bi["revenue_share_pct"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"${b.get_height():.2f}M\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_title("Clean Net Revenue Contribution by Region ($5.32M Total)")
    ax.set_xlabel("Region")
    ax.set_ylabel("Clean Net Revenue ($M USD)")
    ax.set_ylim(0, float(reg_bi["clean_net_revenue_usd"].max() / 1e6) + 0.45)
    fig.tight_layout()
    fig.savefig(OUT / "05_regional_revenue_contribution.png", dpi=150)
    plt.close(fig)

    # 6. Category revenue contribution
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    sns.barplot(data=cat_bi, y="product_category", x=cat_bi["clean_net_revenue_usd"] / 1e6, hue="product_category", palette="mako", legend=False, ax=ax)
    for p, pct in zip(ax.patches, cat_bi["revenue_share_pct"]):
        ax.text(p.get_width() + 0.02, p.get_y() + p.get_height() / 2, f"${p.get_width():.2f}M ({pct:.1f}%)", va="center", fontsize=8.5)
    ax.set_title("Clean Net Revenue Contribution by Product Category")
    ax.set_xlabel("Clean Net Revenue ($M USD)")
    ax.set_ylabel("Product Category")
    ax.set_xlim(0, float(cat_bi["clean_net_revenue_usd"].max() / 1e6) + 0.48)
    fig.tight_layout()
    fig.savefig(OUT / "06_category_revenue_contribution.png", dpi=150)
    plt.close(fig)

    # Natural unforced comparison: sum of 4 independent regional models vs TOTAL_ALL_REGIONS
    total_fc_sum = round(float(fc_df[fc_df["series"] == "TOTAL_ALL_REGIONS"]["predicted_revenue_usd"].sum()), 2)
    regions_fc_sum = round(float(fc_regions_only["predicted_revenue_usd"].sum()), 2)
    natural_gap_usd = round(regions_fc_sum - total_fc_sum, 2)
    natural_gap_pct = round(natural_gap_usd / total_fc_sum * 100.0, 2) if total_fc_sum else 0.0

    # Save complete metrics JSON
    payload = {
        "canonical_definitions": {
            "clean_revenue_rule": "rev_adj_flg = 'N' AND net_amount_usd > 0",
            "clean_orders_count": int(reg_bi["clean_orders"].sum()),
            "total_distinct_orders_raw": int(reg_bi["total_distinct_orders"].sum()),
            "auto_selection_note": "Naive_LastValue kept as benchmark only; excluded from 30-day multi-step auto-selection. No arbitrary scaling applied between regional and total forecasts.",
        },
        "hierarchical_consistency_unforced": {
            "total_all_regions_30d_forecast_usd": total_fc_sum,
            "sum_of_4_regional_30d_forecasts_usd": regions_fc_sum,
            "natural_gap_usd": natural_gap_usd,
            "natural_gap_pct": natural_gap_pct,
        },
        "data_hygiene": {
            "history_range": f"{global_min.strftime('%Y-%m-%d')} -> {global_max.strftime('%Y-%m-%d')}",
            "total_calendar_days": int(len(full_dates)),
            "duplicate_date_region_rows": dup_date_region,
            "negative_revenue_rows": neg_days,
            "null_values_raw": null_vals,
            "missing_date_region_rows_filled_with_zero": missing_date_region_rows,
            "total_clean_net_revenue_usd": total_clean_rev,
            "spike_fence_total_daily_usd": round(spike_fence_t, 2),
            "total_daily_spike_days_count": int(len(spike_days_df)),
        },
        "chronological_split": {
            "train": f"{global_min.strftime('%Y-%m-%d')} -> {(VAL_START - pd.Timedelta(days=1)).strftime('%Y-%m-%d')} (295 days)",
            "validation": f"{VAL_START.strftime('%Y-%m-%d')} -> {VAL_END.strftime('%Y-%m-%d')} (30 days, model selection only)",
            "held_out_test": f"{TEST_START.strftime('%Y-%m-%d')} -> {TEST_END.strftime('%Y-%m-%d')} (30 days, untouched evaluation)",
            "forecast_horizon": f"{future_dates[0].strftime('%Y-%m-%d')} -> {future_dates[-1].strftime('%Y-%m-%d')} (30 days)",
        },
        "model_selection_summary": selection_summary,
        "forecast_by_month_sum_of_regions": fc_monthly_regions.to_dict(orient="records"),
        "monthly_business_intelligence": monthly_bi.to_dict(orient="records"),
        "regional_contribution": reg_bi.to_dict(orient="records"),
        "category_contribution": cat_bi.to_dict(orient="records"),
        "day_of_week_avg_total_revenue_usd": dow_summary.to_dict(),
        "charts": sorted(p.name for p in OUT.glob("*.png")),
    }
    (OUT / "forecast_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print verified output
    print("=== Stage 5: Revenue Forecasting & BI Complete ===")
    print(f"History: {payload['data_hygiene']['history_range']} ({len(full_dates)} days) | Clean Revenue: ${total_clean_rev:,.2f}")
    print(f"Missing (date, region) rows filled with $0: {missing_date_region_rows} | Spike days (> ${spike_fence_t:,.0f}): {len(spike_days_df)}")
    print("\n--- Monthly BI (Partial months flagged) ---")
    print(monthly_bi.to_string(index=False))
    print("\n--- Regional Contribution ---")
    print(reg_bi.to_string(index=False))
    print("\n--- Category Contribution ---")
    print(cat_bi.to_string(index=False))
    print("\n--- Day-of-Week Avg Total Revenue (USD) ---")
    print(dow_summary.to_string())
    print("\n--- Selected Models (by VALIDATION RMSE) & Held-Out Test Metrics ---")
    for sname, info in selection_summary.items():
        vm, tm = info["val_metrics"], info["test_metrics"]
        print(f"  {sname:18s} | Selected={info['selected_by_val_rmse']:22s} | Val RMSE=${vm['rmse_usd']:>8,.2f} | Test MAE=${tm['mae_usd']:>8,.2f} RMSE=${tm['rmse_usd']:>8,.2f} MAPE={tm['mape_pct']}% WAPE={tm['wape_pct']:.1f}% | 30d Fc=${info['forecast_30d_total_usd']:>10,.2f}")
    print("\n--- Forecasted Revenue by Month (Sum of 4 Regional Models) ---")
    print(fc_monthly_regions.to_string(index=False))
    print(f"\n--- Natural Unforced Comparison (Bottom-Up vs Top-Down, NO Scaling) ---")
    print(f"  TOTAL_ALL_REGIONS 30d forecast : ${total_fc_sum:,.2f}")
    print(f"  Sum of 4 regional 30d forecasts: ${regions_fc_sum:,.2f}")
    print(f"  Natural gap                    : ${natural_gap_usd:+,.2f} ({natural_gap_pct:+.2f}%)")


if __name__ == "__main__":
    main()
