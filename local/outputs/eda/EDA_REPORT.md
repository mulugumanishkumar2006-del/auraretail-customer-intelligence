# Stage 3: AuraRetail Exploratory Data Analysis (EDA) Report

> Generated entirely locally (\$0) from `data/generated/*.csv` and read-only views in `data/generated/auraretail.db` via `local/stage3_comprehensive_eda.py`. All numbers below come verbatim from verified execution output.

---

## 1. Executive Summary

Exploratory Data Analysis inspected **5,000 customers**, **29,300 orders**, **2,493 support tickets**, **43,614 web events**, and **6 marketing campaigns**. The three strongest actionable signals uncovered before modeling are:

1. **Inactivity & support friction dominate churn:** `recency_days` (`r = +0.5354`) and `escalated_tickets` (`r = +0.3593`) are the strongest linear drivers of churn. Customers who opened *any* support ticket churn at **35.81%** vs. **14.03%** for those without tickets (**2.55× higher**).
2. **Data hygiene cuts revenue errors materially:** Out of 29,300 orders, **2,865 (9.78%)** are adjusted/returned (`rev_adj_flg = 'Y'`) and **78 (0.27%)** have negative amounts (6 overlap both flags), leaving **26,363 clean orders** totaling **\$5,320,722.41**.
3. **Revenue concentrates in high-tier customers and Electronics:** Enterprise VIP (`cust_tier_cd = 1`) customers average **\$1,694.74 LTV** and **12.09% churn**, vs. Standard (`3`) at **\$804.11 LTV** and **23.68% churn**. `Electronics` generates **\$1,947,064.94** (36.6% of clean net revenue) from nearly the same order count as `Accessories` (\$387,465.87).

---

## 2. Data Quality & Hygiene Audit

| Table | Rows | Cols | Duplicate PKs | Full Dup Rows | Missing Values |
|---|---:|---:|---:|---:|---|
| `customers.csv` | 5,000 | 11 | 0 | 0 | `age_band`: **194 (3.88%)**; `last_campaign_id`: **2,132 (42.64%)** |
| `orders.csv` | 29,300 | 11 | 0 | 0 | None |
| `support_tickets.csv` | 2,493 | 7 | 0 | 0 | `csat_score`: **154 (6.18%)** |
| `web_events.csv` | 43,614 | 6 | 0 | 0 | None |
| `sample_marketing_campaigns.csv` | 6 | 8 | 0 | 0 | None |

### Order Anomalies (Reconciled to Exact Row Count)
- **Total raw orders:** 29,300
- **Adjusted/returned (`rev_adj_flg = 'Y'`):** **2,865 (9.78%)**, summing to **\$560,871.23**
- **Negative POS glitches (`net_amount_usd < 0`):** **78 (0.27%)**, summing to **-\$16,718.52** (min = **-\$990.84**)
- **Overlap (both negative AND `rev_adj_flg = 'Y'`):** **6 orders**
- **Clean valid orders (`rev_adj_flg = 'N'` AND `net_amount_usd > 0`):** `29,300 - 2,865 - 78 + 6 =` **26,363 orders** (**\$5,320,722.41**)
- **Extreme positive outliers:** Positive order median = **\$133.98** (Q1 = \$75.22, Q3 = \$241.66, IQR upper fence = \$491.31). **2,080 orders** exceed the IQR fence, **34 exceed \$3,000**, **12 are ≥ \$5,000**, and max = **\$12,829.09**.

---

## 3. Customer Demographics, Loyalty Tiers & Churn Imbalance

- **Class imbalance:** **4,035 active (80.70%)** vs. **965 churned (19.30%)** — confirming why accuracy alone is misleading and we must track ROC-AUC, PR-AUC, Precision, Recall, and F1 with class weighting in Stage 4.
- **Loyalty tier (`cust_tier_cd`):**
  - Tier `1` (Enterprise VIP): 943 customers | **\$1,694.74** avg LTV | 7.01 avg orders | 8.12% return | **12.09%** churn
  - Tier `2` (Gold): 1,667 customers | **\$1,080.24** avg LTV | 5.88 avg orders | 10.80% return | **17.10%** churn
  - Tier `3` (Standard): 2,390 customers | **\$804.11** avg LTV | 5.39 avg orders | 11.78% return | **23.68%** churn
- **Age band & channel:** Churn stays relatively flat across age bands (`18.05%`–`20.47%`; imputed `'Unknown'` = `18.56%`) and primary channels (`18.71%` Mobile App → `20.23%` Partner Marketing).
- **Email opt-in:** Opted-in customers (`3,588`) churn at **18.56%** vs. **21.18%** for opted-out customers (`1,412`).

*Chart:* `01_demographics_tiers_churn.png`

---

## 4. Regional, Category & Monthly Revenue Trends

- **By Region (clean net revenue):**
  - North America: **\$2,184,521.99** (10,788 orders, \$202.50 AOV)
  - Europe: **\$1,473,235.06** (7,375 orders, \$199.76 AOV)
  - APAC: **\$1,075,378.00** (5,302 orders, \$202.82 AOV)
  - LATAM: **\$587,587.36** (2,898 orders, \$202.76 AOV)
- **By Product Category (clean net revenue & return rate):**
  - `Electronics`: **\$1,947,064.94** (\$447.60 AOV, 9.58% return)
  - `Home_Living`: **\$1,093,074.48** (\$250.48 AOV, 10.16% return)
  - `Footwear`: **\$864,246.73** (\$197.81 AOV, 9.73% return)
  - `Apparel`: **\$596,314.90** (\$135.07 AOV, 9.97% return)
  - `Beauty`: **\$432,555.49** (\$97.64 AOV, 9.23% return)
  - `Accessories`: **\$387,465.87** (\$87.37 AOV, 9.99% return)
- **Monthly Trend:** Full months (`2026-01` → `2026-10`) range between **\$419,324.91** (`2026-10`) and **\$547,181.26** (`2026-08`). Note that `2025-11` (**\$39,550.99**, 246 orders) and `2025-12` (**\$295,264.00**) are ramp-up/partial coverage periods from the 365-day simulation window.

*Charts:* `02_revenue_region_category_trend.png`, `03_orders_outliers_glitches.png`

---

## 5. Support Tickets & CSAT Scores

- **Ticket volume by category:** `Billing_Dispute` (538), `Refund_Delay` (504), `Damaged_Item` (498), `Delivery_Lost` (495), `Sizing_Exchange` (458). Escalation rates cluster tightly between **35.32%** and **37.77%**.
- **Escalation severity:**
  - Non-escalated (`1,570` tickets): **24.40 hrs** avg resolution | **3.58** avg CSAT (95 missing)
  - Escalated (`923` tickets): **43.22 hrs** avg resolution | **1.93** avg CSAT (59 missing) — a **−1.65 star drop**!
- **Churn link:** **Has Tickets** (1,209 customers) = **35.81% churn** vs. **No Tickets** (3,791 customers) = **14.03% churn**.

*Chart:* `04_support_tickets_csat.png`

---

## 6. Website Engagement Patterns (Last 90 Days)

- **Event mix (43,614 events):** `page_view` (34.13%), `product_view` (27.77%), `add_to_cart` (14.19%), `search` (9.92%), `checkout_start` (8.07%), `wishlist_add` (5.92%).
- **Device share:** `mobile` (**57.89%**), `desktop` (**34.32%**), `tablet` (**7.79%**). Avg session duration stays ~237–240s across event types and devices.
- **Engagement vs. churn:** Active customers average **9.42 events**, **1.35 add-to-cart**, **0.76 checkout starts**, and **223.3s** session duration — vs. churned customers' **5.80 events**, **0.79 add-to-cart**, **0.48 checkout starts**, and **186.8s**.

*Chart:* `05_web_engagement_patterns.png`

---

## 7. Marketing Campaign Merge Audit

- **Join performed:** `LEFT JOIN` on `customers.last_campaign_id` (standardized to `'NONE'` when NULL) = `sample_marketing_campaigns.campaign_id`.
- **Row-count integrity:** **5,000 rows** before and after join (zero fan-out).
- **Attribution coverage:** **2,868 attributed (57.36%)** | **2,132 missing attribution / `'NONE'` (42.64%)**.
- **Key hygiene:** **0 unmatched non-null campaign IDs** and **0 unused campaigns** in the CSV.
- **Targeting caveat:** Among attributed customers, only **32.50%** matched their campaign's `target_tier_cd` (important note for interpreting campaign performance — assignment in the synthetic data is not strictly tier-gated).
- **Churn comparison:** Attributed = **18.31%** churn vs. No campaign = **20.64%** churn. *(Correlation only, not causal proof of lift!)*

| Campaign | Name | Channel | Target Tier | Customers | Churn % | Avg LTV | Customer Rev / Spend |
|---|---|---|---|---:|---:|---:|---:|
| `CMP-001` | Spring_VIP_Winback | Email | 1 | 495 | 17.17% | \$1,058.62 | 10.92× |
| `CMP-002` | App_Push_Flash20 | Mobile_Push | 2 | 445 | 20.45% | \$958.35 | 6.88× |
| `CMP-003` | Summer_Loyalty_Boost | Omnichannel | 1 | 479 | 17.95% | \$1,108.40 | 5.59× |
| `CMP-004` | BackToSchool_Bundle | Paid_Social | 3 | 472 | 15.68% | \$1,010.27 | 6.44× |
| `CMP-005` | Q4_Early_Retention | Email | 2 | 491 | 17.31% | \$1,080.41 | 6.55× |
| `CMP-006` | Dormant_Cart_Rescue | SMS | 3 | 486 | 21.40% | \$1,138.70 | 14.19× |

*Chart:* `06_marketing_campaign_merge.png`

---

## 8. Business Implications & Next Step (Stage 4)

1. **Prioritize fast ticket resolution & escalation prevention:** Cutting escalation delays directly targets the cohort with 35.81% churn and 1.93 CSAT.
2. **Use early-warning behavioral signals:** Recency, declining 90-day web events, and ticket counts strongly separate churners from active shoppers.
3. **Never report uncleaned revenue:** Excluding `rev_adj_flg = 'Y'` and negative POS glitches prevents overstating business revenue.
4. **Model readiness (Stage 4):** With zero duplicate PKs, verified campaign joins, and clear class imbalance (19.3%), we are ready to evaluate churn classification models using stratified splits, class weights, precision/recall/F1, ROC-AUC, and PR-AUC.
