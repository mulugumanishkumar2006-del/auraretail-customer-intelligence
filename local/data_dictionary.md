# AuraRetail Local Data Dictionary & Canonical Metric Definitions

> Companion reference addressing `G-09` (standalone local glossary). Original BigQuery tables remain intentionally undescribed to demonstrate the **Semantic Gap** bridged by Google Cloud Knowledge Catalog in Project 2.

## Canonical Business Definitions (Single Source of Truth)

| Metric | Exact SQL Definition | Verified Value (`seed=42`) |
|---|---|---:|
| **Clean Valid Order** | `rev_adj_flg = 'N' AND net_amount_usd > 0` | **26,363 orders** |
| **Raw Distinct Orders** | `COUNT(DISTINCT order_id)` (includes returns & negative glitches) | **29,300 orders** |
| **Clean Net Revenue** | `ROUND(SUM(CASE WHEN rev_adj_flg = 'N' AND net_amount_usd > 0 THEN net_amount_usd ELSE 0 END), 2)` | **\$5,320,722.41** |
| **Naive Revenue (WRONG!)** | `SUM(net_amount_usd)` (mixes returns & negative glitches) | \$5,867,848.45 *(+\$547,126.04 / +10.28% error!)* |
| **Clean Avg Order Value (AOV)** | `AVG(net_amount_usd)` where `net_amount_usd > 0 AND net_amount_usd < 5000` (used in `v_customer_churn_features`) | Computed per customer |
| **Churn Rate** | `AVG(churned)` at snapshot `anchor_date = 2026-10-31` | **19.30%** (965 / 5,000) |

## Cryptic Legacy Columns Verified Against `data/generate_auraretail_data.py`

| Table | Column | Type | Verified Meaning | Modeling / Reporting Guidance |
|---|---|---|---|---|
| `customers` | `cust_tier_cd` | `INTEGER` (cast to `TEXT` in view) | **`1` = Enterprise VIP**, **`2` = Gold**, **`3` = Standard** | Treat as **categorical**! Do **not** assume higher number = higher tier. |
| `customers` | `chnl_src_id` | `INTEGER` (cast to `TEXT` in view) | **`10` = Organic**, **`20` = Paid**, **`30` = Referral**, **`40` = Partner** | Treat as **categorical**, never continuous numeric. |
| `orders` | `rev_adj_flg` | `TEXT` | **`'Y'` = returned / adjusted / chargeback**, **`'N'` = clean valid order** | Always filter `rev_adj_flg = 'N'` for clean revenue. |
| `orders` | `net_amount_usd` | `REAL` | `gross_amount_usd - discount_usd` | Contains 78 negative glitches (`< 0`) and 34 outliers `> $3,000`. Always apply clean rule. |
| `external` | `refund_policy.pdf` | Unstructured PDF | Policy exceptions for VIP refunds (referenced in Prompt 6) | Not present in SQLite/BigQuery; solved in Part 2 via Knowledge Catalog & Context Sets. |
