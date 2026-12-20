#!/usr/bin/env python3
"""Stage 6: Behavioral Customer Segmentation (StandardScaler -> PCA -> KMeans).

Mirrors Stage 5 (4:00 PM) Managed Service for Apache Spark 4.0 pipeline in
notebooks/01_day_in_the_life_dsa_walkthrough.ipynb using the EXACT 6 features
and hyperparameters:
  - Features: recency_days, total_orders, net_lifetime_spend_usd,
              return_rate, total_tickets, web_events_90d
  - StandardScaler -> PCA(k=3) -> KMeans(k=4, random_state=42)
Also computes silhouette scores across k=2..6 to justify/evaluate k=4 quantitatively.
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
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "generated"
OUT = ROOT / "local" / "outputs"
DB_PATH = GEN / "auraretail.db"

SEG_FEATURES = [
    "recency_days",
    "total_orders",
    "net_lifetime_spend_usd",
    "return_rate",
    "total_tickets",
    "web_events_90d",
]


def label_segments(summary_df: pd.DataFrame) -> dict[int, str]:
    """Assign transparent, data-driven business names from actual cluster centroids."""
    labels: dict[int, str] = {}
    used: set[int] = set()

    # 1. Highest LTV cluster -> VIP / High-Value Champions
    vip_id = int(summary_df.sort_values("avg_ltv_usd", ascending=False).iloc[0]["segment_id"])
    labels[vip_id] = "High-Value Loyalists"
    used.add(vip_id)

    # 2. Highest churn/ticket friction among remaining -> At-Risk / Support-Heavy
    rem = summary_df[~summary_df["segment_id"].isin(used)]
    risk_id = int(rem.sort_values(["avg_tickets", "churn_rate_pct"], ascending=False).iloc[0]["segment_id"])
    labels[risk_id] = "Support-Friction / High-Risk"
    used.add(risk_id)

    # 3. Highest recency (most dormant) among remaining -> Dormant / Low-Engagement
    rem = summary_df[~summary_df["segment_id"].isin(used)]
    dorm_id = int(rem.sort_values("avg_recency_days", ascending=False).iloc[0]["segment_id"])
    labels[dorm_id] = "Dormant / Lapsing Shoppers"
    used.add(dorm_id)

    # 4. Remaining -> Steady Core Shoppers
    for sid in summary_df["segment_id"].tolist():
        sid = int(sid)
        if sid not in labels:
            labels[sid] = "Steady Core Shoppers"
    return labels


def run_segmentation() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql_query("SELECT * FROM v_customer_churn_features", conn)
    finally:
        conn.close()

    X = df[SEG_FEATURES].astype(float).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=3, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    evr = pca.explained_variance_ratio_

    # Evaluate k=2..6 via silhouette & inertia
    k_eval = []
    for k in range(2, 7):
        km_k = KMeans(n_clusters=k, n_init=10, random_state=42)
        lbls_k = km_k.fit_predict(X_pca)
        sil = float(silhouette_score(X_pca, lbls_k, sample_size=min(2000, len(X_pca)), random_state=42))
        k_eval.append({"k": k, "silhouette_score": round(sil, 4), "inertia": round(float(km_k.inertia_), 2)})

    # Mirror Spark pipeline: KMeans(k=4, seed=42) on PCA(k=3) space
    km4 = KMeans(n_clusters=4, n_init=20, random_state=42)
    df["segment_id"] = km4.fit_predict(X_pca)
    df["pc1"] = X_pca[:, 0]
    df["pc2"] = X_pca[:, 1]
    df["pc3"] = X_pca[:, 2]
    sil_k4 = float(silhouette_score(X_pca, df["segment_id"], random_state=42))

    # Summarize behavioral cohorts (mirroring Spark SQL agg)
    summary_df = (
        df.groupby("segment_id")
        .agg(
            customers=("customer_id", "count"),
            avg_ltv_usd=("net_lifetime_spend_usd", lambda s: round(float(s.mean()), 2)),
            avg_orders=("total_orders", lambda s: round(float(s.mean()), 2)),
            avg_recency_days=("recency_days", lambda s: round(float(s.mean()), 1)),
            avg_return_pct=("return_rate", lambda s: round(float(s.mean() * 100), 1)),
            avg_tickets=("total_tickets", lambda s: round(float(s.mean()), 2)),
            avg_web_events_90d=("web_events_90d", lambda s: round(float(s.mean()), 1)),
            churn_rate_pct=("churned", lambda s: round(float(s.mean() * 100), 1)),
            total_revenue_usd=("net_lifetime_spend_usd", lambda s: round(float(s.sum()), 2)),
        )
        .reset_index()
        .sort_values("segment_id")
    )

    label_map = label_segments(summary_df)
    summary_df["segment_label"] = summary_df["segment_id"].map(label_map)
    summary_df["customer_share_pct"] = (summary_df["customers"] / len(df) * 100).round(1)
    summary_df["revenue_share_pct"] = (
        summary_df["total_revenue_usd"] / summary_df["total_revenue_usd"].sum() * 100
    ).round(1)

    df["segment_label"] = df["segment_id"].map(label_map)
    summary_df.to_csv(OUT / "stage6_segmentation_summary.csv", index=False)
    df[["customer_id", "region", "cust_tier_cd", "segment_id", "segment_label", "pc1", "pc2", "pc3", "churned"]].to_csv(
        OUT / "stage6_customer_segments.csv", index=False
    )

    # PCA loadings (so readers can explain what PC1/PC2/PC3 mean!)
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=SEG_FEATURES,
        columns=["PC1", "PC2", "PC3"],
    ).round(4)

    # Charts
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # 1. PCA Scatter (PC1 vs PC2 colored by segment)
    palette = sns.color_palette("Set2", n_colors=4)
    for sid, color in zip(sorted(label_map.keys()), palette):
        sub = df[df["segment_id"] == sid]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=10, alpha=0.55, color=color, label=f"C{sid}: {label_map[sid]}")
    axes[0].set_title(f"Customer Segments in PCA Space\n(PC1={evr[0]:.1%}, PC2={evr[1]:.1%}, Total 3PC={evr.sum():.1%})")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=7, loc="best")

    # 2. Silhouette Score & Elbow across k=2..6
    ks = [r["k"] for r in k_eval]
    sils = [r["silhouette_score"] for r in k_eval]
    axes[1].plot(ks, sils, marker="o", color="#1E88E5", linewidth=2)
    axes[1].axvline(4, color="#E53935", linestyle="--", linewidth=1.2, label="Chosen k=4 (mirrors Spark)")
    axes[1].set_title("Silhouette Score vs Number of Clusters (k)")
    axes[1].set_xlabel("k (Clusters)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(ks)
    axes[1].legend(fontsize=8)

    # 3. Avg LTV vs Churn Rate by Segment (bubble size = customer count)
    for idx_row, row in summary_df.iterrows():
        axes[2].scatter(
            row["avg_ltv_usd"],
            row["churn_rate_pct"],
            s=row["customers"] * 0.35,
            color=palette[int(row["segment_id"])],
            edgecolors="#333333",
            alpha=0.85,
        )
        axes[2].annotate(
            f"C{int(row['segment_id'])}: {row['segment_label']}\n(n={int(row['customers'])})",
            (row["avg_ltv_usd"], row["churn_rate_pct"]),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=7.5,
        )
    axes[2].set_title("Segment Profile: Avg LTV vs Churn Rate\n(Bubble Size = Customers)")
    axes[2].set_xlabel("Average Net Lifetime Spend (USD)")
    axes[2].set_ylabel("Churn Rate (%)")
    axes[2].set_ylim(0, max(50, float(summary_df["churn_rate_pct"].max()) + 12))

    plt.tight_layout()
    fig_path = OUT / "stage6_customer_segments.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    summary = {
        "features": SEG_FEATURES,
        "pca_explained_variance_ratio": [round(float(x), 4) for x in evr],
        "pca_total_variance_3pc": round(float(evr.sum()), 4),
        "pca_loadings": loadings_df.to_dict(),
        "silhouette_k4_full": round(sil_k4, 4),
        "k_selection_metrics": k_eval,
        "segments": summary_df.to_dict(orient="records"),
        "chart": str(fig_path.relative_to(ROOT)),
    }
    (OUT / "stage6_segmentation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Stage 6: Customer Segmentation Complete ===")
    print(f"PCA (k=3) explained variance: PC1={evr[0]:.2%}, PC2={evr[1]:.2%}, PC3={evr[2]:.2%} | Total={evr.sum():.2%}")
    print(f"Silhouette score (k=4, full 5,000 rows): {sil_k4:.4f}")
    print("\nk Evaluation (2..6):")
    for r in k_eval:
        print(f"  k={r['k']} | silhouette={r['silhouette_score']:.4f} | inertia={r['inertia']:,.2f}")
    print("\nPCA Loadings:")
    print(loadings_df.to_string())
    print("\nBehavioral Segment Summary (k=4):")
    print(summary_df[["segment_id", "segment_label", "customers", "customer_share_pct", "avg_ltv_usd", "avg_recency_days", "avg_return_pct", "avg_tickets", "churn_rate_pct", "revenue_share_pct"]].to_string(index=False))
    return summary


if __name__ == "__main__":
    run_segmentation()
