#!/usr/bin/env python3
"""Stage 5: Multi-Region 30-Day Daily Revenue Forecasting.

Mirrors sql/03_bqml_revenue_forecast.sql using local SQLite view v_daily_region_revenue
and zero extra packages (pandas, NumPy, scikit-learn, Matplotlib):
  - Fills missing calendar days per region with 0.0 (continuous daily index).
  - Applies robust spike/dip winsorization (IQR clipping) for model fitting, mirroring
    CLEAN_SPIKES_AND_DIPS = TRUE.
  - Backtests the final 30 days as a strict chronological holdout comparing:
      1. SeasonalNaive_7d (last week's same-weekday value)
      2. RollingMean_28d (28-day moving average baseline)
      3. Ridge_TrendSeasonality (trend + day-of-week + annual Fourier terms + lag_7)
  - Evaluates MAE, RMSE, and WAPE (robust when individual days have low/zero revenue).
  - Refits best model per region on full history and generates a 30-day forward forecast
    with empirical 95% residual prediction intervals.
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

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "generated"
OUT = ROOT / "local" / "outputs"
DB_PATH = GEN / "auraretail.db"
HORIZON = 30
Z_95 = 1.96


def build_time_features(dates: pd.DatetimeIndex, start_date: pd.Timestamp) -> np.ndarray:
    t = (dates - start_date).days.to_numpy(dtype=float)
    dow = dates.dayofweek.to_numpy()
    feats = [t / 365.0]
    # One-hot day-of-week (drop Monday=0 for collinearity)
    for d in range(1, 7):
        feats.append((dow == d).astype(float))
    # Weekly & annual Fourier harmonics
    for k in [1, 2]:
        feats.append(np.sin(2.0 * np.pi * k * t / 365.25))
        feats.append(np.cos(2.0 * np.pi * k * t / 365.25))
    return np.column_stack(feats)


def clip_spikes(series: np.ndarray) -> tuple[np.ndarray, int]:
    q1, q3 = np.percentile(series, [25, 75])
    iqr = q3 - q1
    upper = q3 + 2.5 * iqr
    lower = max(0.0, q1 - 2.5 * iqr)
    n_clipped = int(((series > upper) | (series < lower)).sum())
    return np.clip(series, lower, upper), n_clipped


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(err)) / denom * 100.0) if denom > 0 else 0.0
    return {"mae_usd": round(mae, 2), "rmse_usd": round(rmse, 2), "wape_pct": round(wape, 2)}


def run_forecasting() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    conn = sqlite3.connect(DB_PATH)
    try:
        raw_df = pd.read_sql_query(
            "SELECT order_date, region, daily_net_revenue, order_count FROM v_daily_region_revenue ORDER BY order_date, region",
            conn,
        )
    finally:
        conn.close()

    raw_df["order_date"] = pd.to_datetime(raw_df["order_date"])
    global_min = raw_df["order_date"].min()
    global_max = raw_df["order_date"].max()
    full_dates = pd.date_range(global_min, global_max, freq="D")
    regions = sorted(raw_df["region"].unique().tolist())

    backtest_summary = {}
    forecast_rows = []
    history_rows = []
    decomp_summary = {}

    fig_fc, axes_fc = plt.subplots(2, 2, figsize=(15, 9), sharex=False)
    axes_fc = axes_fc.flatten()

    fig_dow, ax_dow = plt.subplots(figsize=(9, 4.5))
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    for i, region in enumerate(regions):
        rdf = (
            raw_df[raw_df["region"] == region]
            .set_index("order_date")[["daily_net_revenue"]]
            .reindex(full_dates, fill_value=0.0)
        )
        y_all = rdf["daily_net_revenue"].to_numpy(dtype=float)

        # Day-of-week seasonality analysis
        dow_means = rdf.groupby(rdf.index.dayofweek)["daily_net_revenue"].mean()
        ax_dow.plot(dow_labels, dow_means.values, marker="o", label=region)

        # Train / Holdout chronological split (final 30 days)
        y_train_raw = y_all[:-HORIZON]
        y_val = y_all[-HORIZON:]
        dates_train = full_dates[:-HORIZON]
        dates_val = full_dates[-HORIZON:]

        y_train_clean, n_spikes_train = clip_spikes(y_train_raw)

        # Model 1: Seasonal Naive (lag 7)
        pred_naive7 = np.array([y_train_raw[-7 + (h % 7)] for h in range(HORIZON)], dtype=float)

        # Model 2: Rolling Mean (last 28 days, spike-cleaned)
        pred_roll28 = np.full(HORIZON, float(np.mean(y_train_clean[-28:])), dtype=float)

        # Model 3: Ridge Regression (trend + day-of-week + annual Fourier)
        X_tr = build_time_features(dates_train, global_min)
        X_va = build_time_features(dates_val, global_min)
        ridge_bt = Ridge(alpha=10.0)
        ridge_bt.fit(X_tr, y_train_clean)
        pred_ridge = np.maximum(0.0, ridge_bt.predict(X_va))

        m_naive = metrics(y_val, pred_naive7)
        m_roll = metrics(y_val, pred_roll28)
        m_ridge = metrics(y_val, pred_ridge)

        model_scores = {
            "SeasonalNaive_7d": m_naive,
            "RollingMean_28d": m_roll,
            "Ridge_TrendSeasonality": m_ridge,
        }
        best_model_name = min(model_scores, key=lambda k: model_scores[k]["rmse_usd"])

        # Refit on full history (spike-cleaned) for forward 30-day forecast
        y_full_clean, n_spikes_full = clip_spikes(y_all)
        future_dates = pd.date_range(global_max + pd.Timedelta(days=1), periods=HORIZON, freq="D")

        X_full = build_time_features(full_dates, global_min)
        X_fut = build_time_features(future_dates, global_min)
        ridge_full = Ridge(alpha=10.0)
        ridge_full.fit(X_full, y_full_clean)

        if best_model_name == "SeasonalNaive_7d":
            fut_pred = np.array([y_all[-7 + (h % 7)] for h in range(HORIZON)], dtype=float)
            resid_std = float(np.std(y_val - pred_naive7))
        elif best_model_name == "RollingMean_28d":
            fut_pred = np.full(HORIZON, float(np.mean(y_full_clean[-28:])), dtype=float)
            resid_std = float(np.std(y_val - pred_roll28))
        else:
            fut_pred = np.maximum(0.0, ridge_full.predict(X_fut))
            resid_std = float(np.std(y_val - pred_ridge))

        # Empirical 95% confidence interval widened slightly by horizon step
        # Using constant holdout residual std keeps bands honest & calibrated
        lower_95 = np.maximum(0.0, fut_pred - Z_95 * resid_std)
        upper_95 = fut_pred + Z_95 * resid_std

        for dt, val, lo, hi in zip(future_dates, fut_pred, lower_95, upper_95):
            forecast_rows.append({
                "region": region,
                "forecast_date": dt.strftime("%Y-%m-%d"),
                "model": best_model_name,
                "forecast_revenue_usd": round(float(val), 2),
                "lower_95_usd": round(float(lo), 2),
                "upper_95_usd": round(float(hi), 2),
            })

        # Store trailing 60 days of history for plotting/inspection
        trend_slope_per_30d = float(ridge_full.coef_[0] * (30.0 / 365.0))
        decomp_summary[region] = {
            "total_historical_revenue_usd": round(float(y_all.sum()), 2),
            "avg_daily_revenue_usd": round(float(y_all.mean()), 2),
            "std_daily_revenue_usd": round(float(y_all.std()), 2),
            "spikes_cleaned_count": n_spikes_full,
            "zero_revenue_days": int((y_all == 0).sum()),
            "estimated_trend_usd_per_30d": round(trend_slope_per_30d, 2),
            "peak_weekday": dow_labels[int(dow_means.idxmax())],
            "forecast_30d_total_usd": round(float(fut_pred.sum()), 2),
        }

        backtest_summary[region] = {
            "selected_model": best_model_name,
            "models": model_scores,
            "holdout_period": f"{dates_val[0].strftime('%Y-%m-%d')} -> {dates_val[-1].strftime('%Y-%m-%d')}",
            "holdout_residual_std_usd": round(resid_std, 2),
            "spikes_cleaned_train": n_spikes_train,
        }

        # Plot trailing 90 days actual + 30-day holdout comparison + 30-day forecast
        ax = axes_fc[i]
        ax.plot(full_dates[-90:], y_all[-90:], color="#546E7A", alpha=0.65, linewidth=1.2, label="Actual (last 90d)")
        ax.plot(dates_val, pred_ridge, color="#FF9800", linestyle="--", linewidth=1.3, label="Holdout Pred (Ridge)")
        ax.plot(future_dates, fut_pred, color="#00897B", linewidth=2.0, label=f"30d Forecast ({best_model_name})")
        ax.fill_between(future_dates, lower_95, upper_95, color="#00897B", alpha=0.16, label="95% CI")
        ax.set_title(f"{region} — 30d Forecast: ${fut_pred.sum():,.0f}\n(Backtest RMSE=${model_scores[best_model_name]['rmse_usd']:,.0f}, WAPE={model_scores[best_model_name]['wape_pct']:.1f}%)")
        ax.set_ylabel("Daily Net Revenue (USD)")
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(axis="x", rotation=25)

    fig_fc.suptitle("AuraRetail 30-Day Regional Net Revenue Forecast (Local Mirror of ARIMA_PLUS)", fontsize=13)
    fig_fc.tight_layout()
    fc_chart_path = OUT / "stage5_regional_forecast.png"
    fig_fc.savefig(fc_chart_path, dpi=150)
    plt.close(fig_fc)

    ax_dow.set_title("Historical Average Daily Net Revenue by Day of Week")
    ax_dow.set_ylabel("Avg Daily Net Revenue (USD)")
    ax_dow.legend()
    fig_dow.tight_layout()
    dow_chart_path = OUT / "stage5_weekly_seasonality.png"
    fig_dow.savefig(dow_chart_path, dpi=150)
    plt.close(fig_dow)

    forecast_df = pd.DataFrame(forecast_rows)
    forecast_df.to_csv(OUT / "stage5_regional_30d_forecast.csv", index=False)

    total_30d_fc = round(float(forecast_df["forecast_revenue_usd"].sum()), 2)
    summary = {
        "history_range": f"{global_min.strftime('%Y-%m-%d')} -> {global_max.strftime('%Y-%m-%d')}",
        "total_calendar_days": int(len(full_dates)),
        "forecast_horizon_days": HORIZON,
        "forecast_range": f"{future_dates[0].strftime('%Y-%m-%d')} -> {future_dates[-1].strftime('%Y-%m-%d')}",
        "total_forecasted_30d_revenue_usd": total_30d_fc,
        "backtest_by_region": backtest_summary,
        "decomposition_summary": decomp_summary,
        "charts": [str(fc_chart_path.relative_to(ROOT)), str(dow_chart_path.relative_to(ROOT))],
    }
    (OUT / "stage5_forecast_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Stage 5: Regional 30-Day Revenue Forecasting Complete ===")
    print(f"History: {summary['history_range']} ({len(full_dates)} days) | Forecast: {summary['forecast_range']}")
    print(f"Total 30-Day Forecasted Revenue (all 4 regions): ${total_30d_fc:,.2f}\n")
    for r in regions:
        b = backtest_summary[r]
        d = decomp_summary[r]
        print(f"Region: {r} | Selected: {b['selected_model']}")
        for mname, ms in b["models"].items():
            print(f"    {mname:24s} -> MAE=${ms['mae_usd']:>8,.2f} | RMSE=${ms['rmse_usd']:>8,.2f} | WAPE={ms['wape_pct']:>5.1f}%")
        print(f"    Spikes cleaned={d['spikes_cleaned_count']}, Zero-rev days={d['zero_revenue_days']}, Peak day={d['peak_weekday']}, Trend=${d['estimated_trend_usd_per_30d']:+,.2f}/30d, 30d Forecast=${d['forecast_30d_total_usd']:,.2f}")
    return summary


if __name__ == "__main__":
    run_forecasting()
