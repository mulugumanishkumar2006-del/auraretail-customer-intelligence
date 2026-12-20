#!/usr/bin/env python3
"""Stage 6: Customer Segmentation (Skew Transform -> StandardScaler -> PCA -> K-Means).

100% local ($0) pipeline reading v_customer_churn_features from SQLite (read-only).
Never uses customer_id or churned during clustering (`churned` is joined back ONLY
as a post-clustering descriptive column). Preserves all Stage 1-5 outputs untouched.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent.parent
DB_PATH = ROOT / "data" / "generated" / "auraretail.db"

# Clean, non-redundant behavioral features (NO customer_id, NO churned, NO duplicates!)
SEG_FEATURES = [
    "recency_days",
    "total_orders",
    "net_lifetime_spend_usd",
    "avg_order_value_usd",
    "distinct_categories",
    "return_rate",
    "total_tickets",
    "web_events_90d",
    "avg_session_sec_90d",
]

FEATURE_DESCRIPTIONS = {
    "recency_days": "Days since last order (as of 2026-10-31)",
    "total_orders": "Total distinct orders placed in last 365 days",
    "net_lifetime_spend_usd": "Clean lifetime net revenue (excludes returns & negative glitches)",
    "avg_order_value_usd": "Clean average order value (excludes negative & >= $5,000 outliers)",
    "distinct_categories": "Number of unique product categories purchased (1-6)",
    "return_rate": "Share of orders flagged as adjusted/returned (rev_adj_flg = 'Y')",
    "total_tickets": "Total support tickets opened",
    "web_events_90d": "Total digital events recorded in last 90 days",
    "avg_session_sec_90d": "Average session duration (seconds) in last 90 days",
}


def assign_data_driven_labels(prof: pd.DataFrame) -> dict[int, str]:
    """Label each cluster strictly from its measured centroid profile."""
    labels: dict[int, str] = {}
    used: set[int] = set()
    ordered = prof.sort_values("avg_ltv_usd", ascending=False)

    # Highest LTV cluster -> High-Value Loyal Customers (if recency low)
    top_id = int(ordered.iloc[0]["cluster_id"])
    labels[top_id] = "High-Value Loyal Customers"
    used.add(top_id)

    rem = prof[~prof["cluster_id"].isin(used)]
    if len(rem) > 0:
        # Highest support ticket cluster if clearly elevated (>= 1.5 avg tickets)
        tkt_cand = rem.sort_values("avg_tickets", ascending=False).iloc[0]
        if float(tkt_cand["avg_tickets"]) >= 1.5:
            tid = int(tkt_cand["cluster_id"])
            labels[tid] = "Support-Heavy At-Risk Customers"
            used.add(tid)

    rem = prof[~prof["cluster_id"].isin(used)]
    if len(rem) > 0:
        # Highest return rate cluster if clearly elevated (>= 25% avg return rate)
        ret_cand = rem.sort_values("avg_return_pct", ascending=False).iloc[0]
        if float(ret_cand["avg_return_pct"]) >= 25.0:
            rid = int(ret_cand["cluster_id"])
            labels[rid] = "High-Return Lapsing Customers"
            used.add(rid)

    rem = prof[~prof["cluster_id"].isin(used)]
    if len(rem) > 0:
        # Highest recency / lowest web engagement -> Low-Engagement Customers
        low_id = int(rem.sort_values(["avg_recency_days", "avg_web_events_90d"], ascending=[False, True]).iloc[0]["cluster_id"])
        labels[low_id] = "Low-Engagement Customers"
        used.add(low_id)

    # Remaining clusters ordered by LTV
    rem = prof[~prof["cluster_id"].isin(used)].sort_values("avg_ltv_usd", ascending=False)
    fallback_names = [
        "Regular Core Customers",
        "Emerging / Occasional Customers",
        "Mid-Value Active Customers",
        "Value-Conscious Shoppers",
        "Developing Customers",
    ]
    for idx, (_, row) in enumerate(rem.iterrows()):
        labels[int(row["cluster_id"])] = fallback_names[idx % len(fallback_names)]
    return labels


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Read-only load from SQLite analytics view
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query("SELECT * FROM v_customer_churn_features", conn)
    finally:
        conn.close()

    assert len(df) == 5000
    assert df["customer_id"].nunique() == 5000, "Duplicate customer_id found!"
    assert "customer_id" not in SEG_FEATURES and "churned" not in SEG_FEATURES

    # 2. Inspect missing values, duplicates, outliers & skewness
    raw_nulls = {c: int(df[c].isna().sum()) for c in SEG_FEATURES}
    skew_before = df[SEG_FEATURES].skew().round(3).to_dict()
    skewed_cols = [c for c in SEG_FEATURES if abs(float(df[c].skew())) > 1.0 and float(df[c].min()) >= 0.0]

    # Outlier audit (IQR 1.5x)
    outlier_counts = {}
    for c in SEG_FEATURES:
        q1, q3 = np.percentile(df[c], [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_counts[c] = int(((df[c] < lo) | (df[c] > hi)).sum())

    # Apply log1p ONLY to positively skewed non-negative features (preserves ALL 5,000 customers!)
    X_work = df[SEG_FEATURES].copy()
    for c in skewed_cols:
        X_work[c] = np.log1p(X_work[c].clip(lower=0.0))
    skew_after = X_work[SEG_FEATURES].skew().round(3).to_dict()

    # Fully picklable ColumnTransformer: log1p ONLY positively skewed non-negative features
    non_skewed_cols = [c for c in SEG_FEATURES if c not in skewed_cols]
    skew_idx = [SEG_FEATURES.index(c) for c in skewed_cols]
    nonskew_idx = [SEG_FEATURES.index(c) for c in non_skewed_cols]

    prep_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("skew_transform", ColumnTransformer(
            transformers=[
                ("log1p", FunctionTransformer(np.log1p, validate=False), skew_idx),
                ("pass", "passthrough", nonskew_idx),
            ],
            remainder="drop",
        )),
        ("scaler", StandardScaler()),
    ])
    X_scaled = prep_pipe.fit_transform(df[SEG_FEATURES].to_numpy(dtype=float))
    ordered_scaled_cols = skewed_cols + non_skewed_cols

    # Save processed customer feature matrix (with customer_id only as identifier, NO churned!)
    proc_df = pd.DataFrame(X_scaled, columns=[f"z_{c}" for c in ordered_scaled_cols])
    proc_df.insert(0, "customer_id", df["customer_id"].values)
    proc_df.to_csv(OUT / "processed_customer_features.csv", index=False)

    # 3. PCA Dimensionality Reduction (full 9 components for variance inspection)
    pca_full = PCA(random_state=42)
    X_pca_full = pca_full.fit_transform(X_scaled)
    evr = pca_full.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    # Choose components capturing >= 80% variance
    n_pca_80 = int(np.argmax(cum_evr >= 0.80) + 1)
    pca_evr_df = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(evr))],
        "explained_variance_ratio": np.round(evr, 4),
        "explained_variance_pct": np.round(evr * 100, 2),
        "cumulative_variance_pct": np.round(cum_evr * 100, 2),
    })
    pca_evr_df.to_csv(OUT / "pca_explained_variance.csv", index=False)

    loadings = pd.DataFrame(
        pca_full.components_[:n_pca_80].T,
        index=ordered_scaled_cols,
        columns=[f"PC{i+1}" for i in range(n_pca_80)],
    ).round(4)

    X_pca_sel = X_pca_full[:, :n_pca_80]

    # 4. Evaluate K=2..10 in BOTH full scaled space and PCA space (honest comparison!)
    k_rows = []
    for k in range(2, 11):
        km_full = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X_scaled)
        sil_full = float(silhouette_score(X_scaled, km_full.labels_, random_state=42))
        db_full = float(davies_bouldin_score(X_scaled, km_full.labels_))

        km_pca = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X_pca_sel)
        sil_pca = float(silhouette_score(X_pca_sel, km_pca.labels_, random_state=42))
        db_pca = float(davies_bouldin_score(X_pca_sel, km_pca.labels_))

        # Stability check (mean pairwise ARI across 5 seeds in full scaled space)
        seeds = [1, 7, 21, 42, 99]
        lbl_ref = km_full.labels_
        aris_full = []
        aris_pca = []
        for s in seeds:
            if s == 42:
                continue
            l_f = KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X_scaled)
            l_p = KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X_pca_sel)
            aris_full.append(adjusted_rand_score(lbl_ref, l_f))
            aris_pca.append(adjusted_rand_score(km_pca.labels_, l_p))

        _, cnts_full = np.unique(km_full.labels_, return_counts=True)
        _, cnts_pca = np.unique(km_pca.labels_, return_counts=True)

        k_rows.append({
            "k": k,
            "inertia_full": round(float(km_full.inertia_), 2),
            "silhouette_full": round(sil_full, 4),
            "davies_bouldin_full": round(db_full, 4),
            "ari_stability_full": round(float(np.mean(aris_full)), 4),
            "min_cluster_pct_full": round(float(cnts_full.min() / len(df) * 100), 2),
            "inertia_pca": round(float(km_pca.inertia_), 2),
            "silhouette_pca": round(sil_pca, 4),
            "davies_bouldin_pca": round(db_pca, 4),
            "ari_stability_pca": round(float(np.mean(aris_pca)), 4),
            "min_cluster_pct_pca": round(float(cnts_pca.min() / len(df) * 100), 2),
        })

    k_df = pd.DataFrame(k_rows)
    k_df.to_csv(OUT / "k_selection_metrics.csv", index=False)

    # Defensible selection: prefer min cluster >= 5% (fallback >= 2%) among K>=3
    eligible = k_df[k_df["k"] >= 3].copy()
    elig_full = eligible[eligible["min_cluster_pct_full"] >= 5.0]
    if elig_full.empty:
        elig_full = eligible[eligible["min_cluster_pct_full"] >= 2.0]
    if elig_full.empty:
        elig_full = eligible
    best_full_row = elig_full.sort_values("silhouette_full", ascending=False).iloc[0]

    elig_pca = eligible[eligible["min_cluster_pct_pca"] >= 5.0]
    if elig_pca.empty:
        elig_pca = eligible[eligible["min_cluster_pct_pca"] >= 2.0]
    if elig_pca.empty:
        elig_pca = eligible
    best_pca_row = elig_pca.sort_values("silhouette_pca", ascending=False).iloc[0]

    # Compare full scaled space vs PCA space honestly!
    pca_improved = bool(float(best_pca_row["silhouette_pca"]) > float(best_full_row["silhouette_full"]))
    if pca_improved:
        chosen_space = f"PCA_{n_pca_80}D"
        chosen_k = int(best_pca_row["k"])
        final_X = X_pca_sel
    else:
        chosen_space = "Full_Scaled_9D"
        chosen_k = int(best_full_row["k"])
        final_X = X_scaled

    # 5. Train final K-Means model & verify reproducibility
    final_km = KMeans(n_clusters=chosen_k, n_init=30, random_state=42)
    cluster_ids = final_km.fit_predict(final_X)
    # Reproducibility check
    cluster_ids_check = KMeans(n_clusters=chosen_k, n_init=30, random_state=42).fit_predict(final_X)
    assert np.array_equal(cluster_ids, cluster_ids_check), "K-Means not reproducible!"

    final_sil = float(silhouette_score(final_X, cluster_ids, random_state=42))
    final_db = float(davies_bouldin_score(final_X, cluster_ids))

    # Persist model bundle
    joblib.dump(
        {
            "features": SEG_FEATURES,
            "skewed_log1p_features": skewed_cols,
            "preprocessor": prep_pipe,
            "pca_full": pca_full,
            "n_pca_80": n_pca_80,
            "chosen_space": chosen_space,
            "chosen_k": chosen_k,
            "kmeans": final_km,
        },
        OUT / "segmentation_pipeline.joblib",
    )

    # 6. Cluster profiles (churn_rate joined ONLY post-clustering as descriptive stat!)
    prof_base = df.copy()
    prof_base["cluster_id"] = cluster_ids
    prof_base["pc1"] = X_pca_full[:, 0]
    prof_base["pc2"] = X_pca_full[:, 1]

    # Strict assignment integrity checks
    assert len(prof_base) == 5000
    assert prof_base["customer_id"].nunique() == 5000
    assert prof_base["cluster_id"].isna().sum() == 0
    assert set(prof_base["cluster_id"].unique()) == set(range(chosen_k))

    profile_df = (
        prof_base.groupby("cluster_id", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_ltv_usd=("net_lifetime_spend_usd", lambda s: round(float(s.mean()), 2)),
            median_ltv_usd=("net_lifetime_spend_usd", lambda s: round(float(s.median()), 2)),
            total_revenue_usd=("net_lifetime_spend_usd", lambda s: round(float(s.sum()), 2)),
            avg_orders=("total_orders", lambda s: round(float(s.mean()), 2)),
            avg_order_value_usd=("avg_order_value_usd", lambda s: round(float(s.mean()), 2)),
            avg_distinct_categories=("distinct_categories", lambda s: round(float(s.mean()), 2)),
            avg_recency_days=("recency_days", lambda s: round(float(s.mean()), 1)),
            avg_return_pct=("return_rate", lambda s: round(float(s.mean() * 100), 2)),
            avg_web_events_90d=("web_events_90d", lambda s: round(float(s.mean()), 2)),
            avg_session_sec_90d=("avg_session_sec_90d", lambda s: round(float(s.mean()), 1)),
            avg_tickets=("total_tickets", lambda s: round(float(s.mean()), 2)),
            avg_csat_score=("avg_csat_score", lambda s: round(float(s.mean()), 2)),
            # Descriptive post-clustering ONLY (never used in K-Means!)
            descriptive_churn_rate_pct=("churned", lambda s: round(float(s.mean() * 100), 2)),
        )
        .sort_values("cluster_id")
    )
    total_rev = float(profile_df["total_revenue_usd"].sum())
    profile_df["customer_share_pct"] = (profile_df["customers"] / len(df) * 100).round(2)
    profile_df["revenue_share_pct"] = (profile_df["total_revenue_usd"] / total_rev * 100).round(2)

    label_map = assign_data_driven_labels(profile_df)
    profile_df["segment_label"] = profile_df["cluster_id"].map(label_map)
    prof_base["segment_label"] = prof_base["cluster_id"].map(label_map)

    profile_df.to_csv(OUT / "cluster_profiles.csv", index=False)
    prof_base[["customer_id", "cluster_id", "segment_label", "pc1", "pc2", "net_lifetime_spend_usd", "churned"]].to_csv(
        OUT / "customer_cluster_assignments.csv", index=False
    )

    # ==================================================================
    # 7 REQUIRED CHARTS inside local/outputs/segmentation/
    # ==================================================================
    palette = sns.color_palette("Set2", n_colors=chosen_k)

    # 1. Elbow curve
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(k_df["k"], k_df["inertia_full"], marker="o", linewidth=2, color="#1565C0", label="Full Scaled (9D)")
    ax.plot(k_df["k"], k_df["inertia_pca"], marker="s", linewidth=2, color="#00897B", linestyle="--", label=f"PCA ({n_pca_80}D)")
    ax.axvline(chosen_k, color="#E53935", linestyle=":", linewidth=1.6, label=f"Selected K={chosen_k} ({chosen_space})")
    ax.set_title("K-Means Elbow Curve (Inertia vs Number of Clusters K)")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax.set_xticks(k_df["k"])
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "01_elbow_curve.png", dpi=150)
    plt.close(fig)

    # 2. Silhouette & Davies-Bouldin comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    axes[0].plot(k_df["k"], k_df["silhouette_full"], marker="o", linewidth=2, color="#1565C0", label="Full Scaled (9D)")
    axes[0].plot(k_df["k"], k_df["silhouette_pca"], marker="s", linewidth=2, color="#00897B", linestyle="--", label=f"PCA ({n_pca_80}D)")
    axes[0].axvline(chosen_k, color="#E53935", linestyle=":", label=f"Selected K={chosen_k}")
    axes[0].set_title("Silhouette Score vs K (Higher is Better)")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].set_xticks(k_df["k"])
    axes[0].legend(fontsize=8)

    axes[1].plot(k_df["k"], k_df["davies_bouldin_full"], marker="o", linewidth=2, color="#1565C0", label="Full Scaled (9D)")
    axes[1].plot(k_df["k"], k_df["davies_bouldin_pca"], marker="s", linewidth=2, color="#00897B", linestyle="--", label=f"PCA ({n_pca_80}D)")
    axes[1].axvline(chosen_k, color="#E53935", linestyle=":", label=f"Selected K={chosen_k}")
    axes[1].set_title("Davies-Bouldin Index vs K (Lower is Better)")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Davies-Bouldin Index")
    axes[1].set_xticks(k_df["k"])
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "02_silhouette_comparison.png", dpi=150)
    plt.close(fig)

    # 3. PCA explained variance chart
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    bars = ax.bar(pca_evr_df["component"], pca_evr_df["explained_variance_pct"], color="#26A69A", alpha=0.88, label="Individual PC (%)")
    ax.plot(pca_evr_df["component"], pca_evr_df["cumulative_variance_pct"], color="#1A237E", marker="o", linewidth=2, label="Cumulative (%)")
    ax.axhline(80, color="#E53935", linestyle="--", linewidth=1.1, label=f"80% Threshold ({n_pca_80} PCs)")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("PCA Explained Variance by Principal Component")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "03_pca_explained_variance.png", dpi=150)
    plt.close(fig)

    # 4. 2D PCA cluster visualization
    fig, ax = plt.subplots(figsize=(8.8, 5.8))
    for cid in range(chosen_k):
        sub = prof_base[prof_base["cluster_id"] == cid]
        ax.scatter(sub["pc1"], sub["pc2"], s=11, alpha=0.55, color=palette[cid], label=f"C{cid}: {label_map[cid]} (n={len(sub):,})")
    ax.set_title(f"2D PCA Projection of Customer Segments (K={chosen_k}, {chosen_space})\n(PC1={evr[0]*100:.1f}%, PC2={evr[1]*100:.1f}%)")
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "04_pca_2d_clusters.png", dpi=150)
    plt.close(fig)

    # 5. Cluster sizes
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ordered_p = profile_df.sort_values("customers", ascending=False)
    names_lbl = [f"C{int(r.cluster_id)}: {r.segment_label}" for r in ordered_p.itertuples()]
    bars_sz = ax.barh(names_lbl, ordered_p["customers"], color=[palette[int(c)] for c in ordered_p["cluster_id"]])
    for b, pct in zip(bars_sz, ordered_p["customer_share_pct"]):
        ax.text(b.get_width() + 30, b.get_y() + b.get_height() / 2, f"{int(b.get_width()):,} ({pct:.1f}%)", va="center", fontsize=8.5)
    ax.set_title(f"Customer Count by Segment (Total = {len(df):,})")
    ax.set_xlabel("Customers")
    ax.set_xlim(0, float(ordered_p["customers"].max()) * 1.25)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "05_cluster_sizes.png", dpi=150)
    plt.close(fig)

    # 6. Normalized segment profile heatmap
    hm_cols = ["avg_ltv_usd", "avg_orders", "avg_order_value_usd", "avg_recency_days", "avg_return_pct", "avg_web_events_90d", "avg_tickets", "descriptive_churn_rate_pct"]
    hm_labels = ["Avg LTV", "Avg Orders", "Avg AOV", "Avg Recency", "Return %", "Web Events 90d", "Avg Tickets", "Churn % (Desc.)"]
    hm_raw = profile_df.set_index("cluster_id")[hm_cols]
    hm_z = (hm_raw - hm_raw.mean()) / hm_raw.std().replace(0, 1)
    hm_z.index = [f"C{int(i)}: {label_map[int(i)]}" for i in hm_z.index]
    hm_z.columns = hm_labels
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    sns.heatmap(hm_z, annot=hm_raw.values, fmt=".1f", cmap="RdYlBu_r", center=0, linewidths=0.5, ax=ax,
                cbar_kws={"label": "Relative z-score across segments"})
    ax.set_title("Customer Segment Profile Comparison (Annotated with Actual Values)")
    fig.tight_layout()
    fig.savefig(OUT / "06_segment_profile_comparison.png", dpi=150)
    plt.close(fig)

    # 7. Revenue contribution by cluster
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    rev_ord = profile_df.sort_values("total_revenue_usd", ascending=False)
    names_rv = [f"C{int(r.cluster_id)}: {r.segment_label}" for r in rev_ord.itertuples()]
    bars_rv = ax.barh(names_rv, rev_ord["total_revenue_usd"] / 1e6, color=[palette[int(c)] for c in rev_ord["cluster_id"]])
    for b, pct, c_pct in zip(bars_rv, rev_ord["revenue_share_pct"], rev_ord["customer_share_pct"]):
        ax.text(b.get_width() + 0.03, b.get_y() + b.get_height() / 2, f"${b.get_width():.2f}M ({pct:.1f}% rev | {c_pct:.1f}% cust)", va="center", fontsize=8.5)
    ax.set_title("Clean Net Revenue Contribution by Segment ($5.32M Total)")
    ax.set_xlabel("Clean Net Revenue ($M USD)")
    ax.set_xlim(0, float(rev_ord["total_revenue_usd"].max() / 1e6) * 1.48)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / "07_revenue_contribution_by_cluster.png", dpi=150)
    plt.close(fig)

    # Save complete summary JSON
    summary = {
        "customers_input": int(len(df)),
        "customers_after_preprocessing": int(len(X_scaled)),
        "features_selected": SEG_FEATURES,
        "features_excluded_note": "customer_id and churned excluded from clustering; redundant columns omitted (adjusted_orders, escalated_tickets, etc.)",
        "raw_nulls": raw_nulls,
        "iqr_outlier_counts_raw": outlier_counts,
        "skewness_before_log1p": skew_before,
        "skewed_features_log1p_applied": skewed_cols,
        "skewness_after_log1p": skew_after,
        "pca_n_components_80pct": n_pca_80,
        "pca_explained_variance_pct": [round(float(x * 100), 2) for x in evr],
        "pca_cumulative_pct_selected": round(float(cum_evr[n_pca_80 - 1] * 100), 2),
        "pca_loadings": loadings.to_dict(),
        "best_eligible_full_scaled": best_full_row.to_dict(),
        "best_eligible_pca": best_pca_row.to_dict(),
        "pca_improved_silhouette": pca_improved,
        "chosen_space": chosen_space,
        "chosen_k": chosen_k,
        "final_silhouette_score": round(final_sil, 4),
        "final_davies_bouldin_index": round(final_db, 4),
        "segments": profile_df.to_dict(orient="records"),
        "charts": sorted(p.name for p in OUT.glob("*.png")),
    }
    (OUT / "segmentation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print verified summary
    print("=== Stage 6: Customer Segmentation Complete ===")
    print(f"Customers retained: {len(X_scaled):,} / {len(df):,} (0 deleted)")
    print(f"log1p applied to skewed features: {skewed_cols}")
    print(f"PCA components for >=80% variance: {n_pca_80} PCs ({cum_evr[n_pca_80-1]*100:.2f}% cumulative)")
    print(f"\nBest eligible Full Scaled (9D): K={int(best_full_row['k'])}, Silhouette={best_full_row['silhouette_full']:.4f}, DB={best_full_row['davies_bouldin_full']:.4f}, ARI={best_full_row['ari_stability_full']:.4f}")
    print(f"Best eligible PCA ({n_pca_80}D):        K={int(best_pca_row['k'])}, Silhouette={best_pca_row['silhouette_pca']:.4f}, DB={best_pca_row['davies_bouldin_pca']:.4f}, ARI={best_pca_row['ari_stability_pca']:.4f}")
    print(f"Did PCA improve silhouette? {pca_improved} -> Selected: {chosen_space}, K={chosen_k} (Sil={final_sil:.4f}, DB={final_db:.4f})")
    print("\n--- K-Selection Metrics (K=2..10) ---")
    print(k_df[["k", "silhouette_full", "davies_bouldin_full", "ari_stability_full", "min_cluster_pct_full", "silhouette_pca", "davies_bouldin_pca", "ari_stability_pca", "min_cluster_pct_pca"]].to_string(index=False))
    print("\n--- Cluster Profiles (churn_rate is DESCRIPTIVE ONLY post-clustering) ---")
    print(profile_df[["cluster_id", "segment_label", "customers", "customer_share_pct", "avg_ltv_usd", "median_ltv_usd", "avg_orders", "avg_recency_days", "avg_return_pct", "avg_tickets", "descriptive_churn_rate_pct", "revenue_share_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
