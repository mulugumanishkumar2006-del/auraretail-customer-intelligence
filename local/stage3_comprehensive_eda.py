#!/usr/bin/env python3
"""Stage 3: Comprehensive Exploratory Data Analysis (EDA) & Marketing Campaign Merge.

Reads raw CSVs from data/generated/ and analytics views from data/generated/auraretail.db
(read-only — never modifies Stage 1 or Stage 2 outputs). Saves all charts, tables, and
summary metrics to local/outputs/eda/.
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
EDA_OUT = ROOT / "local" / "outputs" / "eda"
DB_PATH = GEN / "auraretail.db"


def main() -> None:
    EDA_OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Load raw CSVs & read-only SQLite views
    customers_csv = pd.read_csv(GEN / "customers.csv")
    orders_csv = pd.read_csv(GEN / "orders.csv")
    tickets_csv = pd.read_csv(GEN / "support_tickets.csv")
    events_csv = pd.read_csv(GEN / "web_events.csv")
    campaigns_csv = pd.read_csv(GEN / "sample_marketing_campaigns.csv")

    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        c360 = pd.read_sql_query("SELECT * FROM v_customer_churn_features", conn)
        daily_rev = pd.read_sql_query("SELECT * FROM v_daily_region_revenue ORDER BY order_date, region", conn)
    finally:
        conn.close()

    # Cross-check raw CSV row counts match SQLite view expectations
    assert len(customers_csv) == len(c360) == 5000

    # Parse dates
    orders_csv["order_date_dt"] = pd.to_datetime(orders_csv["order_date"])
    orders_csv["order_month"] = orders_csv["order_date_dt"].dt.to_period("M").astype(str)
    daily_rev["order_date_dt"] = pd.to_datetime(daily_rev["order_date"])
    tickets_csv["created_date_dt"] = pd.to_datetime(tickets_csv["created_date"])
    events_csv["event_ts_dt"] = pd.to_datetime(events_csv["event_timestamp"])
    events_csv["event_hour"] = events_csv["event_ts_dt"].dt.hour

    # ------------------------------------------------------------------
    # A. Data Quality Audit (Nulls, Duplicates, Outliers, Negative POS)
    # ------------------------------------------------------------------
    dq = {}
    for name, df, pk in [
        ("customers", customers_csv, "customer_id"),
        ("orders", orders_csv, "order_id"),
        ("support_tickets", tickets_csv, "ticket_id"),
        ("web_events", events_csv, "event_id"),
        ("marketing_campaigns", campaigns_csv, "campaign_id"),
    ]:
        nulls = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}
        dq[name] = {
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "duplicate_pk": int(df[pk].duplicated().sum()),
            "duplicate_full_rows": int(df.duplicated().sum()),
            "null_columns": nulls,
        }

    neg_orders = orders_csv[orders_csv["net_amount_usd"] < 0]
    adj_orders = orders_csv[orders_csv["rev_adj_flg"] == "Y"]
    clean_orders = orders_csv[(orders_csv["rev_adj_flg"] == "N") & (orders_csv["net_amount_usd"] > 0)]
    pos_orders = orders_csv[orders_csv["net_amount_usd"] > 0]
    q1 = float(pos_orders["net_amount_usd"].quantile(0.25))
    q3 = float(pos_orders["net_amount_usd"].quantile(0.75))
    iqr_fence = q3 + 1.5 * (q3 - q1)
    extreme_3k = orders_csv[orders_csv["net_amount_usd"] > 3000]
    extreme_5k = orders_csv[orders_csv["net_amount_usd"] >= 5000]

    order_anomalies = {
        "total_orders": int(len(orders_csv)),
        "clean_orders_count": int(len(clean_orders)),
        "clean_net_revenue_usd": round(float(clean_orders["net_amount_usd"].sum()), 2),
        "adjusted_rev_adj_flg_Y_count": int(len(adj_orders)),
        "adjusted_pct": round(float(len(adj_orders) / len(orders_csv) * 100), 2),
        "adjusted_net_sum_usd": round(float(adj_orders["net_amount_usd"].sum()), 2),
        "negative_orders_count": int(len(neg_orders)),
        "negative_pct": round(float(len(neg_orders) / len(orders_csv) * 100), 2),
        "negative_sum_usd": round(float(neg_orders["net_amount_usd"].sum()), 2),
        "negative_min_usd": round(float(neg_orders["net_amount_usd"].min()), 2),
        "both_neg_and_adj_count": int(((orders_csv["net_amount_usd"] < 0) & (orders_csv["rev_adj_flg"] == "Y")).sum()),
        "positive_q1_usd": round(q1, 2),
        "positive_median_usd": round(float(pos_orders["net_amount_usd"].median()), 2),
        "positive_q3_usd": round(q3, 2),
        "iqr_upper_fence_usd": round(iqr_fence, 2),
        "iqr_outlier_count": int((pos_orders["net_amount_usd"] > iqr_fence).sum()),
        "orders_gt_3000_count": int(len(extreme_3k)),
        "orders_ge_5000_count": int(len(extreme_5k)),
        "max_order_usd": round(float(orders_csv["net_amount_usd"].max()), 2),
    }

    # ------------------------------------------------------------------
    # B. Customer Demographics, Loyalty Tiers & Churn Class Imbalance
    # ------------------------------------------------------------------
    churn_counts = c360["churned"].value_counts().sort_index().to_dict()
    age_summary = (
        c360.groupby("age_band")
        .agg(
            customers=("customer_id", "count"),
            avg_ltv_usd=("net_lifetime_spend_usd", lambda s: round(float(s.mean()), 2)),
            churn_rate_pct=("churned", lambda s: round(float(s.mean() * 100), 2)),
        )
        .reset_index()
        .sort_values("age_band")
    )
    tier_summary = (
        c360.groupby("cust_tier_cd")
        .agg(
            customers=("customer_id", "count"),
            avg_ltv_usd=("net_lifetime_spend_usd", lambda s: round(float(s.mean()), 2)),
            total_revenue_usd=("net_lifetime_spend_usd", lambda s: round(float(s.sum()), 2)),
            avg_orders=("total_orders", lambda s: round(float(s.mean()), 2)),
            avg_return_pct=("return_rate", lambda s: round(float(s.mean() * 100), 2)),
            churn_rate_pct=("churned", lambda s: round(float(s.mean() * 100), 2)),
        )
        .reset_index()
        .sort_values("cust_tier_cd")
    )
    channel_summary = (
        c360.groupby("primary_channel")
        .agg(
            customers=("customer_id", "count"),
            avg_ltv_usd=("net_lifetime_spend_usd", lambda s: round(float(s.mean()), 2)),
            churn_rate_pct=("churned", lambda s: round(float(s.mean() * 100), 2)),
        )
        .reset_index()
        .sort_values("customers", ascending=False)
    )
    opt_in_summary = (
        c360.groupby("email_opt_in")
        .agg(
            customers=("customer_id", "count"),
            churn_rate_pct=("churned", lambda s: round(float(s.mean() * 100), 2)),
        )
        .reset_index()
    )

    # ------------------------------------------------------------------
    # C. Regional & Category-Wise Revenue + Order Trends Over Time
    # ------------------------------------------------------------------
    reg_rev = (
        clean_orders.groupby("region")
        .agg(
            clean_orders=("order_id", "count"),
            clean_net_revenue_usd=("net_amount_usd", lambda s: round(float(s.sum()), 2)),
            avg_order_value_usd=("net_amount_usd", lambda s: round(float(s.mean()), 2)),
        )
        .reset_index()
        .sort_values("clean_net_revenue_usd", ascending=False)
    )
    cat_rev = (
        clean_orders.groupby("product_category")
        .agg(
            clean_orders=("order_id", "count"),
            clean_net_revenue_usd=("net_amount_usd", lambda s: round(float(s.sum()), 2)),
            avg_order_value_usd=("net_amount_usd", lambda s: round(float(s.mean()), 2)),
            total_units=("quantity", "sum"),
        )
        .reset_index()
        .sort_values("clean_net_revenue_usd", ascending=False)
    )
    cat_return = (
        orders_csv.groupby("product_category")
        .agg(
            total_orders=("order_id", "count"),
            return_rate_pct=("rev_adj_flg", lambda s: round(float((s == "Y").mean() * 100), 2)),
        )
        .reset_index()
    )
    cat_rev = cat_rev.merge(cat_return, on="product_category")

    monthly_rev = (
        clean_orders.groupby("order_month")
        .agg(
            clean_orders=("order_id", "count"),
            clean_net_revenue_usd=("net_amount_usd", lambda s: round(float(s.sum()), 2)),
        )
        .reset_index()
        .sort_values("order_month")
    )

    # ------------------------------------------------------------------
    # D. Support Tickets & CSAT Scores
    # ------------------------------------------------------------------
    ticket_cat = (
        tickets_csv.groupby("issue_category")
        .agg(
            tickets=("ticket_id", "count"),
            escalation_rate_pct=("is_escalated", lambda s: round(float(s.mean() * 100), 2)),
            avg_resolution_hours=("resolution_hours", lambda s: round(float(s.mean()), 2)),
            avg_csat=("csat_score", lambda s: round(float(s.mean()), 2)),
        )
        .reset_index()
        .sort_values("tickets", ascending=False)
    )
    csat_by_esc = (
        tickets_csv.groupby("is_escalated")
        .agg(
            tickets=("ticket_id", "count"),
            avg_resolution_hours=("resolution_hours", lambda s: round(float(s.mean()), 2)),
            avg_csat=("csat_score", lambda s: round(float(s.mean()), 2)),
            null_csat=("csat_score", lambda s: int(s.isna().sum())),
        )
        .reset_index()
    )
    churn_by_tickets = (
        c360.assign(has_ticket=np.where(c360["total_tickets"] > 0, "Has Tickets", "No Tickets"))
        .groupby("has_ticket")
        .agg(
            customers=("customer_id", "count"),
            churn_rate_pct=("churned", lambda s: round(float(s.mean() * 100), 2)),
        )
        .reset_index()
    )

    # ------------------------------------------------------------------
    # E. Website Engagement Patterns
    # ------------------------------------------------------------------
    event_type_summary = (
        events_csv.groupby("event_type")
        .agg(
            events=("event_id", "count"),
            avg_session_sec=("session_duration_sec", lambda s: round(float(s.mean()), 1)),
            share_pct=("event_id", lambda s: round(float(len(s) / len(events_csv) * 100), 2)),
        )
        .reset_index()
        .sort_values("events", ascending=False)
    )
    device_summary = (
        events_csv.groupby("device_type")
        .agg(
            events=("event_id", "count"),
            share_pct=("event_id", lambda s: round(float(len(s) / len(events_csv) * 100), 2)),
            avg_session_sec=("session_duration_sec", lambda s: round(float(s.mean()), 1)),
        )
        .reset_index()
        .sort_values("events", ascending=False)
    )
    web_vs_churn = (
        c360.groupby("churned")
        .agg(
            avg_web_events_90d=("web_events_90d", lambda s: round(float(s.mean()), 2)),
            avg_add_to_cart_90d=("add_to_cart_90d", lambda s: round(float(s.mean()), 2)),
            avg_checkout_starts_90d=("checkout_starts_90d", lambda s: round(float(s.mean()), 2)),
            avg_session_sec_90d=("avg_session_sec_90d", lambda s: round(float(s.mean()), 1)),
        )
        .reset_index()
    )

    # ------------------------------------------------------------------
    # F. Marketing Campaign Merge & Unmatched Key Verification
    # ------------------------------------------------------------------
    valid_camp_ids = set(campaigns_csv["campaign_id"])
    raw_camp_non_null = customers_csv["last_campaign_id"].dropna()
    unmatched_cust_camp_ids = sorted(set(raw_camp_non_null) - valid_camp_ids)
    unused_campaign_ids = sorted(valid_camp_ids - set(raw_camp_non_null))

    # Correct left join on customers.last_campaign_id = sample_marketing_campaigns.campaign_id
    merged = c360.merge(
        campaigns_csv,
        left_on="last_campaign_id",
        right_on="campaign_id",
        how="left",
    )
    assert len(merged) == len(customers_csv), "Merge fan-out detected!"

    # Also check target_tier_cd alignment (numeric/string consistency!)
    tier_match_rate = float(
        (merged.loc[merged["campaign_id"].notna(), "cust_tier_cd"].astype(str)
         == merged.loc[merged["campaign_id"].notna(), "target_tier_cd"].astype("Int64").astype(str)).mean() * 100
    )

    missing_attr_count = int((merged["last_campaign_id"] == "NONE").sum())
    camp_perf = (
        merged.groupby(["campaign_id", "campaign_name", "channel", "target_tier_cd", "discount_pct", "spend_usd"], dropna=True)
        .agg(
            customers=("customer_id", "count"),
            churn_rate_pct=("churned", lambda s: round(float(s.mean() * 100), 2)),
            avg_ltv_usd=("net_lifetime_spend_usd", lambda s: round(float(s.mean()), 2)),
            total_customer_revenue_usd=("net_lifetime_spend_usd", lambda s: round(float(s.sum()), 2)),
        )
        .reset_index()
    )
    camp_perf["revenue_per_spend_ratio"] = (camp_perf["total_customer_revenue_usd"] / camp_perf["spend_usd"]).round(2)

    campaign_audit = {
        "join_key": "customers.last_campaign_id (NONE when NULL) = sample_marketing_campaigns.campaign_id",
        "rows_after_left_join": int(len(merged)),
        "customers_attributed": int(merged["campaign_id"].notna().sum()),
        "customers_missing_campaign_attr": missing_attr_count,
        "missing_campaign_attr_pct": round(missing_attr_count / len(merged) * 100, 2),
        "unmatched_non_null_campaign_ids": unmatched_cust_camp_ids,
        "unused_campaign_ids_in_csv": unused_campaign_ids,
        "target_tier_exact_alignment_pct": round(tier_match_rate, 2),
        "churn_rate_with_campaign_pct": round(float(merged.loc[merged["campaign_id"].notna(), "churned"].mean() * 100), 2),
        "churn_rate_without_campaign_pct": round(float(merged.loc[merged["campaign_id"].isna(), "churned"].mean() * 100), 2),
        "campaigns": camp_perf.to_dict(orient="records"),
    }

    # ==================================================================
    # CHARTS (6 focused, labeled PNGs saved to local/outputs/eda/)
    # ==================================================================

    # Chart 1: Demographics, Loyalty Tiers & Churn Class Imbalance
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    # Churn balance
    bars0 = axes[0].bar(["Active (0)", "Churned (1)"], [churn_counts[0], churn_counts[1]], color=["#1E88E5", "#E53935"])
    axes[0].set_title("Customer Churn Class Imbalance\n(19.3% Churned vs 80.7% Active)")
    axes[0].set_ylabel("Customer Count")
    for b, cnt in zip(bars0, [churn_counts[0], churn_counts[1]]):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 60, f"{cnt:,}\n({cnt/5000:.1%})", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylim(0, 4800)

    # Loyalty tier churn & LTV
    sns.barplot(data=tier_summary, x="cust_tier_cd", y="churn_rate_pct", hue="cust_tier_cd", palette="Blues_d", legend=False, ax=axes[1])
    axes[1].set_title("Churn Rate by Loyalty Tier (cust_tier_cd)\n(1=Enterprise VIP, 2=Gold, 3=Standard)")
    axes[1].set_xlabel("cust_tier_cd")
    axes[1].set_ylabel("Churn Rate (%)")
    for p, ltv in zip(axes[1].patches, tier_summary["avg_ltv_usd"]):
        axes[1].text(p.get_x() + p.get_width() / 2, p.get_height() + 0.5, f"{p.get_height():.1f}%\n(${ltv:,.0f} LTV)", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, 30)

    # Age band distribution & churn
    sns.barplot(data=age_summary, x="age_band", y="churn_rate_pct", hue="age_band", palette="teal" if False else "crest", legend=False, ax=axes[2])
    axes[2].set_title("Churn Rate by Age Band\n(Includes 194 Imputed 'Unknown' Rows)")
    axes[2].set_xlabel("Age Band")
    axes[2].set_ylabel("Churn Rate (%)")
    for p in axes[2].patches:
        axes[2].text(p.get_x() + p.get_width() / 2, p.get_height() + 0.3, f"{p.get_height():.1f}%", ha="center", va="bottom", fontsize=8)
    axes[2].set_ylim(0, 28)
    fig.tight_layout()
    fig.savefig(EDA_OUT / "01_demographics_tiers_churn.png", dpi=150)
    plt.close(fig)

    # Chart 2: Regional Revenue, Category Revenue & Monthly Trend
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0))
    sns.barplot(data=reg_rev, x="region", y="clean_net_revenue_usd", hue="region", palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title("Clean Net Revenue by Region\n(Excludes Returns & Negative Glitches)")
    axes[0].set_xlabel("Region")
    axes[0].set_ylabel("Clean Net Revenue (USD)")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))
    for p in axes[0].patches:
        axes[0].text(p.get_x() + p.get_width() / 2, p.get_height(), f"${p.get_height()/1e6:.2f}M", ha="center", va="bottom", fontsize=8)

    sns.barplot(data=cat_rev, y="product_category", x="clean_net_revenue_usd", hue="product_category", palette="mako", legend=False, ax=axes[1])
    axes[1].set_title("Clean Net Revenue by Product Category")
    axes[1].set_xlabel("Clean Net Revenue (USD)")
    axes[1].set_ylabel("Product Category")
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M"))

    axes[2].plot(monthly_rev["order_month"], monthly_rev["clean_net_revenue_usd"] / 1e3, marker="o", color="#00897B", linewidth=2)
    axes[2].set_title("Monthly Clean Net Revenue Trend\n(2025-11 is partial month starting Nov 10)")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Revenue ($K USD)")
    axes[2].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(EDA_OUT / "02_revenue_region_category_trend.png", dpi=150)
    plt.close(fig)

    # Chart 3: Order Distribution, Outliers & Returns / Negative POS Glitches
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    normal_clean = clean_orders[clean_orders["net_amount_usd"] < 2000]
    sns.histplot(normal_clean["net_amount_usd"], bins=40, kde=True, color="#00ACC1", ax=axes[0])
    axes[0].set_title("Clean Order Value Distribution (< $2,000)\nMedian = $133.74")
    axes[0].set_xlabel("Net Amount (USD)")
    axes[0].set_ylabel("Order Count")

    axes[1].boxplot(pos_orders["net_amount_usd"], vert=False, patch_artist=True, boxprops=dict(facecolor="#90CAF9"))
    axes[1].set_xscale("log")
    axes[1].set_title(f"Positive Order Outliers (Log Scale)\n{len(extreme_3k)} orders > $3,000 | Max = ${orders_csv['net_amount_usd'].max():,.0f}")
    axes[1].set_xlabel("Net Amount USD (log scale)")

    anom_labels = ["Clean\n(N, >0)", "Adjusted/Return\n(rev_adj_flg='Y')", "Negative Glitch\n(net < 0)"]
    anom_counts = [len(clean_orders), len(adj_orders), len(neg_orders)]
    bars_a = axes[2].bar(anom_labels, anom_counts, color=["#43A047", "#FB8C00", "#E53935"])
    axes[2].set_yscale("log")
    axes[2].set_title("Order Hygiene Breakdown (Log Count)")
    axes[2].set_ylabel("Order Count (log scale)")
    for b, cnt in zip(bars_a, anom_counts):
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() * 1.15, f"{cnt:,}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(EDA_OUT / "03_orders_outliers_glitches.png", dpi=150)
    plt.close(fig)

    # Chart 4: Support Tickets & CSAT Impact
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    sns.barplot(data=ticket_cat, y="issue_category", x="tickets", hue="issue_category", palette="rocket", legend=False, ax=axes[0])
    axes[0].set_title("Support Tickets by Issue Category\n(2,493 total tickets | 1,209 customers)")
    axes[0].set_xlabel("Ticket Count")
    axes[0].set_ylabel("Issue Category")

    csat_clean = tickets_csv["csat_score"].dropna().value_counts().sort_index()
    axes[1].bar(csat_clean.index.astype(int), csat_clean.values, color="#5C6BC0")
    axes[1].set_title(f"CSAT Score Distribution\nMean = {tickets_csv['csat_score'].mean():.2f} | Missing = {tickets_csv['csat_score'].isna().sum()} (6.2%)")
    axes[1].set_xlabel("CSAT Score (1 = Lowest, 5 = Highest)")
    axes[1].set_ylabel("Ticket Count")

    bars_t = axes[2].bar(churn_by_tickets["has_ticket"], churn_by_tickets["churn_rate_pct"], color=["#E53935", "#1E88E5"])
    axes[2].set_title("Churn Rate: Customers With vs Without Tickets")
    axes[2].set_ylabel("Churn Rate (%)")
    for b, pct in zip(bars_t, churn_by_tickets["churn_rate_pct"]):
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{pct:.1f}%", ha="center", va="bottom", fontsize=10)
    axes[2].set_ylim(0, max(50, float(churn_by_tickets["churn_rate_pct"].max()) + 10))
    fig.tight_layout()
    fig.savefig(EDA_OUT / "04_support_tickets_csat.png", dpi=150)
    plt.close(fig)

    # Chart 5: Website Engagement Patterns
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    sns.barplot(data=event_type_summary, y="event_type", x="events", hue="event_type", palette="Blues_r", legend=False, ax=axes[0])
    axes[0].set_title("Web Events by Type (Last 90 Days)\n43,614 total events")
    axes[0].set_xlabel("Event Count")
    axes[0].set_ylabel("Event Type")

    axes[1].pie(device_summary["events"], labels=device_summary["device_type"], autopct="%1.1f%%",
                colors=["#00897B", "#3949AB", "#FFB300"], startangle=90)
    axes[1].set_title("Web Traffic Share by Device Type")

    bars_w = axes[2].bar(["Active (0)", "Churned (1)"], web_vs_churn["avg_web_events_90d"], color=["#1E88E5", "#E53935"])
    axes[2].set_title("Avg 90-Day Web Events: Active vs Churned")
    axes[2].set_ylabel("Avg Web Events per Customer")
    for b, val in zip(bars_w, web_vs_churn["avg_web_events_90d"]):
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{val:.2f}", ha="center", va="bottom", fontsize=10)
    axes[2].set_ylim(0, float(web_vs_churn["avg_web_events_90d"].max()) + 2.5)
    fig.tight_layout()
    fig.savefig(EDA_OUT / "05_web_engagement_patterns.png", dpi=150)
    plt.close(fig)

    # Chart 6: Marketing Campaign Merge Performance
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    camp_sorted = camp_perf.sort_values("churn_rate_pct", ascending=True)
    sns.barplot(data=camp_sorted, y="campaign_name", x="churn_rate_pct", hue="channel", dodge=False, palette="Set2", ax=axes[0])
    axes[0].axvline(campaign_audit["churn_rate_without_campaign_pct"], color="#E53935", linestyle="--",
                    label=f"No Campaign ({campaign_audit['churn_rate_without_campaign_pct']:.1f}%)")
    axes[0].set_title("Churn Rate by Marketing Campaign\n(Merged on last_campaign_id = campaign_id)")
    axes[0].set_xlabel("Churn Rate (%)")
    axes[0].set_ylabel("Campaign")
    axes[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

    roi_sorted = camp_perf.sort_values("revenue_per_spend_ratio", ascending=True)
    sns.barplot(data=roi_sorted, y="campaign_name", x="revenue_per_spend_ratio", hue="campaign_name", palette="Greens_d", legend=False, ax=axes[1])
    axes[1].set_title("Customer Revenue / Campaign Spend Ratio\n(Correlation only — not causal ROI)")
    axes[1].set_xlabel("Attributed Customer Clean LTV / Spend (x)")
    axes[1].set_ylabel("")
    for p in axes[1].patches:
        axes[1].text(p.get_width() + 0.15, p.get_y() + p.get_height() / 2, f"{p.get_width():.2f}x", va="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(EDA_OUT / "06_marketing_campaign_merge.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Save tables & JSON summary
    # ------------------------------------------------------------------
    tier_summary.to_csv(EDA_OUT / "tier_summary.csv", index=False)
    age_summary.to_csv(EDA_OUT / "age_band_summary.csv", index=False)
    reg_rev.to_csv(EDA_OUT / "regional_revenue.csv", index=False)
    cat_rev.to_csv(EDA_OUT / "category_revenue.csv", index=False)
    monthly_rev.to_csv(EDA_OUT / "monthly_revenue.csv", index=False)
    ticket_cat.to_csv(EDA_OUT / "ticket_category_summary.csv", index=False)
    camp_perf.to_csv(EDA_OUT / "campaign_merge_summary.csv", index=False)

    num_cols = [
        "tenure_days", "email_opt_in", "total_orders", "adjusted_orders", "return_rate",
        "net_lifetime_spend_usd", "avg_order_value_usd", "recency_days", "distinct_categories",
        "total_tickets", "escalated_tickets", "avg_resolution_hours", "avg_csat_score",
        "web_events_90d", "add_to_cart_90d", "checkout_starts_90d", "avg_session_sec_90d",
        "churned",
    ]
    top_corrs = c360[num_cols].corr(numeric_only=True)["churned"].drop("churned").sort_values(key=abs, ascending=False)

    summary = {
        "data_quality": dq,
        "order_anomalies": order_anomalies,
        "churn_distribution": {
            "active_0": int(churn_counts[0]),
            "churned_1": int(churn_counts[1]),
            "churn_rate_pct": round(float(churn_counts[1] / len(c360) * 100), 2),
        },
        "age_band_summary": age_summary.to_dict(orient="records"),
        "tier_summary": tier_summary.to_dict(orient="records"),
        "channel_summary": channel_summary.to_dict(orient="records"),
        "email_opt_in_summary": opt_in_summary.to_dict(orient="records"),
        "regional_revenue": reg_rev.to_dict(orient="records"),
        "category_revenue": cat_rev.to_dict(orient="records"),
        "monthly_revenue": monthly_rev.to_dict(orient="records"),
        "ticket_category_summary": ticket_cat.to_dict(orient="records"),
        "csat_by_escalation": csat_by_esc.to_dict(orient="records"),
        "churn_by_ticket_presence": churn_by_tickets.to_dict(orient="records"),
        "web_event_types": event_type_summary.to_dict(orient="records"),
        "web_devices": device_summary.to_dict(orient="records"),
        "web_engagement_by_churn": web_vs_churn.to_dict(orient="records"),
        "campaign_merge_audit": campaign_audit,
        "top_10_churn_correlations": {k: round(float(v), 4) for k, v in top_corrs.head(10).items()},
        "charts": sorted(p.name for p in EDA_OUT.glob("*.png")),
    }
    (EDA_OUT / "eda_comprehensive_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print full actual verified summary
    print("=== Comprehensive Stage 3 EDA Complete ===")
    print("Saved directory:", EDA_OUT)
    print("Charts created:", summary["charts"])
    print("\n[Churn] Active:", churn_counts[0], "| Churned:", churn_counts[1], f"({summary['churn_distribution']['churn_rate_pct']:.2f}%)")
    print("\n[Tier Summary]\n" + tier_summary.to_string(index=False))
    print("\n[Age Band Summary]\n" + age_summary.to_string(index=False))
    print("\n[Channel Summary]\n" + channel_summary.to_string(index=False))
    print("\n[Email Opt-In]\n" + opt_in_summary.to_string(index=False))
    print("\n[Order Anomalies]\n" + json.dumps(order_anomalies, indent=2))
    print("\n[Regional Clean Revenue]\n" + reg_rev.to_string(index=False))
    print("\n[Category Clean Revenue & Return Rate]\n" + cat_rev.to_string(index=False))
    print("\n[Monthly Clean Revenue]\n" + monthly_rev.to_string(index=False))
    print("\n[Support Tickets by Category]\n" + ticket_cat.to_string(index=False))
    print("\n[CSAT by Escalation]\n" + csat_by_esc.to_string(index=False))
    print("\n[Churn by Ticket Presence]\n" + churn_by_tickets.to_string(index=False))
    print("\n[Web Events by Type]\n" + event_type_summary.to_string(index=False))
    print("\n[Web Events by Device]\n" + device_summary.to_string(index=False))
    print("\n[Web Engagement by Churn]\n" + web_vs_churn.to_string(index=False))
    print("\n[Campaign Merge Audit]")
    print(f"  Join key: {campaign_audit['join_key']}")
    print(f"  Rows after left join: {campaign_audit['rows_after_left_join']} | Attributed: {campaign_audit['customers_attributed']} | Missing (NONE): {campaign_audit['customers_missing_campaign_attr']} ({campaign_audit['missing_campaign_attr_pct']:.2f}%)")
    print(f"  Unmatched non-null IDs: {campaign_audit['unmatched_non_null_campaign_ids']} | Unused campaigns: {campaign_audit['unused_campaign_ids_in_csv']}")
    print(f"  Target-tier exact alignment among attributed: {campaign_audit['target_tier_exact_alignment_pct']:.2f}%")
    print(f"  Churn w/ campaign: {campaign_audit['churn_rate_with_campaign_pct']:.2f}% | w/o campaign: {campaign_audit['churn_rate_without_campaign_pct']:.2f}%")
    print(camp_perf[["campaign_id", "campaign_name", "channel", "target_tier_cd", "customers", "churn_rate_pct", "avg_ltv_usd", "revenue_per_spend_ratio"]].to_string(index=False))
    print("\n[Top 10 Linear Correlations with Churn]")
    for k, v in summary["top_10_churn_correlations"].items():
        print(f"  {k:24s}: {v:+.4f}")


if __name__ == "__main__":
    main()
