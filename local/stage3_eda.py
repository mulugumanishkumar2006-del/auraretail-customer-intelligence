#!/usr/bin/env python3
"""Stage 3: Exploratory Data Analysis (EDA), Data Hygiene & Marketing Campaign Merge.

Mirrors Stage 2 (10:30 AM) of notebooks/01_day_in_the_life_dsa_walkthrough.ipynb
using pandas, NumPy, Matplotlib, and Seaborn.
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

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "generated"
OUT = ROOT / "local" / "outputs"
DB_PATH = GEN / "auraretail.db"


def run_eda() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    conn = sqlite3.connect(DB_PATH)
    try:
        customers_df = pd.read_sql_query("SELECT * FROM customers", conn)
        orders_df = pd.read_sql_query("SELECT * FROM orders", conn)
        tickets_df = pd.read_sql_query("SELECT * FROM support_tickets", conn)
        events_df = pd.read_sql_query("SELECT * FROM web_events", conn)
        campaigns_df = pd.read_sql_query("SELECT * FROM marketing_campaigns", conn)
        c360_df = pd.read_sql_query("SELECT * FROM v_customer_churn_features", conn)
    finally:
        conn.close()

    # 1. Data quality audit
    null_age_count = int((customers_df["age_band"].isna() | (customers_df["age_band"] == "")).sum())
    null_camp_count = int((customers_df["last_campaign_id"].isna() | (customers_df["last_campaign_id"] == "")).sum())
    null_csat_count = int(tickets_df["csat_score"].isna().sum())
    neg_orders_df = orders_df[orders_df["net_amount_usd"] < 0]
    pos_orders_df = orders_df[orders_df["net_amount_usd"] > 0]
    q1 = float(pos_orders_df["net_amount_usd"].quantile(0.25))
    q3 = float(pos_orders_df["net_amount_usd"].quantile(0.75))
    iqr = q3 - q1
    iqr_upper = q3 + 1.5 * iqr
    extreme_3k_count = int((orders_df["net_amount_usd"] > 3000).sum())
    iqr_outlier_count = int((pos_orders_df["net_amount_usd"] > iqr_upper).sum())
    adjusted_orders_count = int((orders_df["rev_adj_flg"] == "Y").sum())

    dup_summary = {
        "customers_pk": int(customers_df["customer_id"].duplicated().sum()),
        "orders_pk": int(orders_df["order_id"].duplicated().sum()),
        "tickets_pk": int(tickets_df["ticket_id"].duplicated().sum()),
        "events_pk": int(events_df["event_id"].duplicated().sum()),
        "campaigns_pk": int(campaigns_df["campaign_id"].duplicated().sum()),
    }

    # 2. Merge customers + Customer-360 spend + marketing campaigns CSV
    merged_df = (
        c360_df.merge(
            campaigns_df,
            left_on="last_campaign_id",
            right_on="campaign_id",
            how="left",
        )
    )
    merged_df["campaign_channel"] = merged_df["channel"].fillna("No_Campaign")
    merged_df["campaign_name_clean"] = merged_df["campaign_name"].fillna("No_Campaign")

    camp_summary = (
        merged_df.groupby(["campaign_id", "campaign_name", "channel", "spend_usd", "discount_pct"], dropna=True)
        .agg(
            customers=("customer_id", "count"),
            churn_rate_pct=("churned", lambda s: round(float(s.mean() * 100), 2)),
            avg_ltv_usd=("net_lifetime_spend_usd", lambda s: round(float(s.mean()), 2)),
            total_customer_revenue_usd=("net_lifetime_spend_usd", lambda s: round(float(s.sum()), 2)),
        )
        .reset_index()
    )
    camp_summary["revenue_per_spend_ratio"] = (
        camp_summary["total_customer_revenue_usd"] / camp_summary["spend_usd"]
    ).round(2)

    no_camp_churn = float(merged_df.loc[merged_df["campaign_id"].isna(), "churned"].mean() * 100)
    has_camp_churn = float(merged_df.loc[merged_df["campaign_id"].notna(), "churned"].mean() * 100)

    # 3. Numeric feature correlation with churn
    num_cols = [
        "tenure_days", "email_opt_in", "total_orders", "adjusted_orders", "return_rate",
        "net_lifetime_spend_usd", "avg_order_value_usd", "recency_days", "distinct_categories",
        "total_tickets", "escalated_tickets", "avg_resolution_hours", "avg_csat_score",
        "web_events_90d", "add_to_cart_90d", "checkout_starts_90d", "avg_session_sec_90d",
        "churned",
    ]
    corr_matrix = c360_df[num_cols].corr(numeric_only=True)
    churn_corrs = corr_matrix["churned"].drop("churned").sort_values(key=abs, ascending=False)

    # 4. Generate Visualization 1: Notebook-aligned 3-panel EDA overview
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    tier_churn = customers_df.groupby("cust_tier_cd")["churned"].mean().reset_index()
    sns.barplot(data=tier_churn, x="cust_tier_cd", y="churned", hue="cust_tier_cd", palette="Blues_d", legend=False, ax=axes[0])
    axes[0].set_title("Churn Rate by cust_tier_cd (Undocumented)")
    axes[0].set_ylabel("Churn Rate")
    axes[0].set_xlabel("cust_tier_cd (1=VIP, 2=Gold, 3=Std)")
    for p in axes[0].patches:
        axes[0].annotate(f"{p.get_height():.1%}", (p.get_x() + p.get_width() / 2, p.get_height()),
                         ha="center", va="bottom", fontsize=9)

    clean_orders = orders_df[(orders_df["net_amount_usd"] > 0) & (orders_df["net_amount_usd"] < 2000)]
    sns.histplot(clean_orders["net_amount_usd"], bins=40, kde=True, color="#00ACC1", ax=axes[1])
    axes[1].set_title("Cleaned Order Value Distribution (< $2,000)")
    axes[1].set_xlabel("Net Amount (USD)")

    camp_churn = (
        merged_df.groupby("campaign_channel")["churned"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    sns.barplot(data=camp_churn, y="campaign_channel", x="churned", hue="campaign_channel", palette="viridis", legend=False, ax=axes[2])
    axes[2].set_title("Churn Rate by Campaign Channel (CSV Join)")
    axes[2].set_xlabel("Churn Rate")
    axes[2].set_ylabel("Channel")
    plt.tight_layout()
    fig1_path = OUT / "stage3_eda_overview.png"
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)

    # 5. Generate Visualization 2: Outliers, Recency vs Churn, and Correlation Heatmap
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Left: Order value log-scale boxplot showing negative vs normal vs outliers
    axes[0].boxplot(pos_orders_df["net_amount_usd"], vert=False, patch_artist=True,
                    boxprops=dict(facecolor="#90CAF9"))
    axes[0].set_xscale("log")
    axes[0].set_title(f"Positive Order Amount (Log Scale)\n{extreme_3k_count} orders > $3,000 | {len(neg_orders_df)} negative glitches")
    axes[0].set_xlabel("Net Amount USD (log scale)")

    # Middle: Recency distribution by churn status
    sns.kdeplot(data=c360_df, x="recency_days", hue="churned", fill=True, common_norm=False, palette=["#1E88E5", "#E53935"], ax=axes[1])
    axes[1].set_title("Recency Days by Churn Status")
    axes[1].set_xlabel("Days Since Last Order (as of 2026-10-31)")

    # Right: Top 10 features correlated with churn
    top_corr = churn_corrs.head(10).sort_values()
    colors = ["#E53935" if v > 0 else "#1E88E5" for v in top_corr.values]
    axes[2].barh(top_corr.index, top_corr.values, color=colors)
    axes[2].axvline(0, color="#333333", linewidth=0.8)
    axes[2].set_title("Top 10 Linear Correlations with Churn")
    axes[2].set_xlabel("Pearson r")
    plt.tight_layout()
    fig2_path = OUT / "stage3_eda_diagnostics.png"
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)

    # 6. Save campaign summary & regional revenue chart
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    reg_df = (
        c360_df.groupby("region")
        .agg(total_revenue=("net_lifetime_spend_usd", "sum"), churn_rate=("churned", "mean"))
        .sort_values("total_revenue", ascending=False)
        .reset_index()
    )
    bars = ax.bar(reg_df["region"], reg_df["total_revenue"] / 1e6, color="#00897B", alpha=0.85, label="Clean Net Revenue ($M)")
    ax.set_ylabel("Clean Net Revenue ($M USD)", color="#00695C")
    ax.set_title("AuraRetail Clean Net Revenue & Churn Rate by Region")
    ax2 = ax.twinx()
    ax2.plot(reg_df["region"], reg_df["churn_rate"] * 100, color="#D81B60", marker="o", linewidth=2, label="Churn Rate (%)")
    ax2.set_ylabel("Churn Rate (%)", color="#D81B60")
    ax2.set_ylim(0, max(30, float(reg_df["churn_rate"].max() * 100) + 8))
    for b, cr in zip(bars, reg_df["churn_rate"] * 100):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"${b.get_height():.2f}M", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    fig3_path = OUT / "stage3_regional_revenue_churn.png"
    fig.savefig(fig3_path, dpi=150)
    plt.close(fig)

    summary = {
        "data_quality": {
            "customers_null_age_band_count": null_age_count,
            "customers_null_age_band_pct": round(null_age_count / len(customers_df) * 100, 2),
            "customers_null_campaign_id_count": null_camp_count,
            "customers_null_campaign_id_pct": round(null_camp_count / len(customers_df) * 100, 2),
            "tickets_null_csat_count": null_csat_count,
            "tickets_null_csat_pct": round(null_csat_count / len(tickets_df) * 100, 2),
            "orders_negative_net_count": int(len(neg_orders_df)),
            "orders_negative_net_sum_usd": round(float(neg_orders_df["net_amount_usd"].sum()), 2),
            "orders_extreme_gt_3000_count": extreme_3k_count,
            "orders_iqr_upper_fence_usd": round(iqr_upper, 2),
            "orders_iqr_outlier_count": iqr_outlier_count,
            "orders_adjusted_rev_adj_flg_Y_count": adjusted_orders_count,
            "orders_adjusted_pct": round(adjusted_orders_count / len(orders_df) * 100, 2),
            "duplicate_primary_keys": dup_summary,
        },
        "campaign_join": {
            "customers_with_campaign": int(merged_df["campaign_id"].notna().sum()),
            "customers_without_campaign": int(merged_df["campaign_id"].isna().sum()),
            "churn_rate_with_campaign_pct": round(has_camp_churn, 2),
            "churn_rate_without_campaign_pct": round(no_camp_churn, 2),
            "campaigns": camp_summary.to_dict(orient="records"),
        },
        "top_churn_correlations": {k: round(float(v), 4) for k, v in churn_corrs.head(10).items()},
        "regional_metrics": reg_df.assign(churn_rate_pct=(reg_df["churn_rate"] * 100).round(2)).to_dict(orient="records"),
        "charts": [str(fig1_path.relative_to(ROOT)), str(fig2_path.relative_to(ROOT)), str(fig3_path.relative_to(ROOT))],
    }
    camp_summary.to_csv(OUT / "stage3_campaign_summary.csv", index=False)
    (OUT / "stage3_eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Stage 3: EDA & Campaign Merge Complete ===")
    print("Data Quality:", json.dumps(summary["data_quality"], indent=2))
    print(f"\nCampaign Join Churn: With campaign = {has_camp_churn:.2f}% | Without = {no_camp_churn:.2f}%")
    print(camp_summary[["campaign_id", "campaign_name", "channel", "customers", "churn_rate_pct", "avg_ltv_usd", "revenue_per_spend_ratio"]].to_string(index=False))
    print("\nTop 10 Linear Correlations with Churn:")
    for k, v in summary["top_churn_correlations"].items():
        print(f"  {k:24s}: {v:+.4f}")
    print("\nSaved charts:", summary["charts"])
    return summary


if __name__ == "__main__":
    run_eda()
