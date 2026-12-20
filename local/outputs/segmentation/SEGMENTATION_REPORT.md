# Stage 6: Customer Segmentation Report (StandardScaler, PCA & K-Means)

> **100% local (\$0)** segmentation pipeline built with scikit-learn from read-only SQLite view `v_customer_churn_features`. All Stage 1–5 outputs and original SQL files remain untouched.

---

## 1. Selected Features & Leakage Prevention

All **5,000 customers** were retained (0 deleted, 0 duplicate `customer_id`s, 0 missing values in the view). We selected **9 non-redundant behavioral features**:

| Feature | Meaning | Skewness Transform |
|---|---|---|
| `recency_days` | Days since last order (as of `2026-10-31`) | `log1p` (skew > 1.0) |
| `total_orders` | Distinct orders placed (365 days) | `log1p` |
| `net_lifetime_spend_usd` | Clean lifetime net revenue (LTV) | `log1p` |
| `avg_order_value_usd` | Clean average order value (excludes negative & ≥ \$5,000) | `log1p` |
| `distinct_categories` | Unique product categories purchased (1–6) | Pass-through |
| `return_rate` | Share of orders adjusted/returned (`rev_adj_flg = 'Y'`) | `log1p` |
| `total_tickets` | Total support tickets opened | `log1p` |
| `web_events_90d` | Digital events in last 90 days | Pass-through |
| `avg_session_sec_90d` | Average session duration (seconds, 90 days) | Pass-through |

**Explicitly excluded from clustering:**
- `customer_id` (pure identifier — never a numeric feature).
- `churned` (target variable — joined back **strictly after clustering** for descriptive comparison only).
- Redundant duplicates (e.g., `adjusted_orders`, `escalated_tickets`, duplicate total revenue columns).

Preprocessing runs through a **picklable scikit-learn `Pipeline` + `ColumnTransformer`**: `SimpleImputer(median)` → selective `FunctionTransformer(np.log1p)` → `StandardScaler`.

---

## 2. PCA Dimensionality Reduction (In Beginner-Friendly Terms)

**Principal Component Analysis (PCA)** rotates correlated numeric columns into a smaller set of uncorrelated summary axes ("principal components") ordered by how much variation they capture.

| Component | Variance Explained | Cumulative |
|---|---:|---:|
| PC1 | 40.59% | 40.59% |
| PC2 | 15.30% | 55.89% |
| PC3 | 12.91% | 68.80% |
| PC4 | 10.47% | 79.27% |
| **PC5** *(selected for ≥ 80%)* | **9.84%** | **89.11%** |
| PC6–PC9 | 10.89% | 100.00% |

### Did PCA Actually Improve Clustering? (Tested — Never Assumed!)
Yes! Across our eligible cluster search (`K >= 3`, min cluster size ≥ 5% preferred), **`PCA_5D` outperformed `Full_Scaled_9D` on every measured metric at `K=3`:**
- **Silhouette Score (higher is better):** **`0.3007`** (PCA 5D) vs. `0.2682` (Full 9D)
- **Davies-Bouldin Index (lower is better):** **`1.2542`** (PCA 5D) vs. `1.2544` (Full 9D)
- **5-Seed ARI Stability (closer to 1.0 = more consistent):** **`0.9988`** (PCA 5D) vs. `0.8522` (Full 9D)
- **Smallest cluster share:** **`6.54%` (327 customers)** (PCA 5D) vs. `3.34%` (Full 9D)

---

## 3. Choosing the Number of Clusters (`K = 2..10`)

Rather than defaulting to `K=4`, we compared `K=2..10` across Elbow/Inertia, Silhouette, Davies-Bouldin, 5-seed ARI stability, and minimum cluster size (`k_selection_metrics.csv`).

| K | Silhouette (9D) | Silhouette (PCA 5D) | Davies-Bouldin (PCA 5D) | ARI Stability (PCA 5D) | Min Cluster % (PCA 5D) |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.2530 | 0.2867 | 1.3254 | 0.9990 | 46.28% |
| **3** ⭐ | 0.2682 | **0.3007** | **1.2542** | **0.9988** | **6.54%** |
| 4 | 0.2467 | 0.2862 | 1.2961 | 0.9990 | 3.34% |
| 5 | 0.1996 | 0.2391 | 1.3236 | 0.8927 | 3.30% |
| 6 | 0.2056 | 0.2474 | 1.2416 | 0.9975 | 3.22% |
| 7–10 | 0.1800–0.1847 | 0.2236–0.2319 | 1.1898–1.2523 | 0.9713–0.9958 | 3.14%–3.26% |

**Why `K = 3` in `PCA_5D` won:** Highest Silhouette score overall (`0.3007`), near-perfect seed stability (`0.9988`), and zero tiny outlier clusters (`min = 6.54%`). Reproducibility verified (`np.array_equal` = `True` with `random_state=42`, `n_init=30`).

---

## 4. Segment Profiles & Business Labels

*(Note: `churn_rate` is strictly a **post-clustering descriptive comparison**, never used to form clusters.)*

| Cluster | Label | Customers | % Cust | Avg LTV | Median LTV | Avg Orders | Avg Recency | Avg Return % | Avg Tickets | Churn % *(Desc.)* | Revenue Share |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C0** | **High-Value Loyal Customers** | 2,250 | 45.00% | \$1,973.88 | \$1,501.94 | 10.42 | 35.3 d | 9.40% | 0.30 | **3.87%** | **83.47%** |
| **C1** | **Low-Engagement Customers** | 2,423 | 48.46% | \$349.34 | \$246.37 | 2.18 | 142.4 d | 3.33% | 0.67 | 29.30% | 15.91% |
| **C2** | **High-Return Lapsing Customers** | 327 | 6.54% | \$101.01 | \$40.01 | 1.78 | 149.1 d | **75.31%** | 0.57 | **51.38%** | 0.62% |

### What Distinguishes Each Segment
- **C0 — High-Value Loyal Customers (45.0% of base, 83.5% of revenue):** Frequent repeat buyers (`10.42` orders), recently active (`35.3` days), low support load (`0.30` tickets), and only `3.87%` churn.
- **C1 — Low-Engagement Customers (48.5% of base, 15.9% of revenue):** Occasional shoppers (`2.18` orders) who haven't bought in ~4.7 months (`142.4` days), low return rate (`3.33%`), elevated churn (`29.30%`).
- **C2 — High-Return Lapsing Customers (6.5% of base, 0.6% of revenue):** Very high adjustment/return behavior (**75.31%**!), tiny clean LTV (\$101.01 avg / \$40.01 median), dormant (~5 months), highest churn (`51.38%`).

---

## 5. Proposed Business Recommendations *(Hypotheses — Not Proven Outcomes)*

> **Important:** Clustering reveals patterns; it does **not** prove any campaign will cause higher revenue or lower churn. Validate strategies via A/B tests before scaling.

- **C0 (High-Value Loyal):** Protect retention with VIP loyalty perks, early access, and priority support routing for any escalated ticket (remember Stage 4 showed escalated tickets spike risk even for high-LTV buyers!).
- **C1 (Low-Engagement):** Test low-cost win-back emails/push reminders featuring personalized recommendations based on their past category purchase rather than blanket heavy discounts.
- **C2 (High-Return Lapsing):** Investigate **root causes of the 75% return rate** (sizing guidance, product descriptions, fulfillment damage) and avoid broad discount campaigns that attract unprofitable returns.

---

## 6. Deliverables & Verification

All Stage 6 artifacts live inside `local/outputs/segmentation/`:
- `segment_customers.py`, `segmentation_pipeline.joblib`, `segmentation_metrics.json`
- `processed_customer_features.csv`, `customer_cluster_assignments.csv`, `cluster_profiles.csv`, `k_selection_metrics.csv`, `pca_explained_variance.csv`
- Charts: `01_elbow_curve.png`, `02_silhouette_comparison.png`, `03_pca_explained_variance.png`, `04_pca_2d_clusters.png`, `05_cluster_sizes.png`, `06_segment_profile_comparison.png`, `07_revenue_contribution_by_cluster.png`
- `SEGMENTATION_REPORT.md`

```powershell
cd project-01-data-science-agent
python local/outputs/segmentation/segment_customers.py
```

### Limitations
1. K-Means assumes roughly spherical clusters in Euclidean space; modest silhouette (`0.30`) reflects continuous behavioral gradients rather than sharply separated islands.
2. Compared to the notebook's unlogged 6-feature Spark `K=4` example (`local/stage6_segmentation.py`), adding `log1p` + `avg_order_value_usd`, `distinct_categories`, and `avg_session_sec_90d` produced cleaner separation at `K=3` in 5D PCA space.
3. Cloud-only Managed Service for Apache Spark 4.0 was not executed (\$0 local mode).
