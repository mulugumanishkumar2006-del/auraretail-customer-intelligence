#!/usr/bin/env python3
"""Stage 7: Semantic Gap Audit (Mirrors Stage 6 INFORMATION_SCHEMA check).

Quantifies the exact business errors that happen when an analyst or ungrounded AI
agent queries raw AuraRetail tables WITHOUT semantic metadata (descriptions,
enum mappings, business glossary, and policy context).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "generated"
OUT = ROOT / "local" / "outputs"
DB_PATH = GEN / "auraretail.db"


def run_semantic_audit() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    try:
        # 1. Naive vs Governed Total Revenue (impact of rev_adj_flg='Y' & negative glitches)
        rev_audit = pd.read_sql_query(
            """
            SELECT
              ROUND(SUM(net_amount_usd), 2) AS naive_total_revenue_usd,
              ROUND(SUM(CASE WHEN rev_adj_flg = 'Y' THEN net_amount_usd ELSE 0 END), 2) AS adjusted_orders_revenue_usd,
              SUM(CASE WHEN rev_adj_flg = 'Y' THEN 1 ELSE 0 END) AS adjusted_orders_count,
              ROUND(SUM(CASE WHEN net_amount_usd < 0 THEN net_amount_usd ELSE 0 END), 2) AS negative_glitches_sum_usd,
              SUM(CASE WHEN net_amount_usd < 0 THEN 1 ELSE 0 END) AS negative_glitches_count,
              ROUND(SUM(CASE WHEN rev_adj_flg = 'N' AND net_amount_usd > 0 THEN net_amount_usd ELSE 0 END), 2)
                AS governed_clean_net_revenue_usd
            FROM orders
            """,
            conn,
        ).iloc[0].to_dict()

        overstatement_usd = round(
            float(rev_audit["naive_total_revenue_usd"] - rev_audit["governed_clean_net_revenue_usd"]), 2
        )
        overstatement_pct = round(
            float(overstatement_usd / rev_audit["governed_clean_net_revenue_usd"] * 100), 2
        )

        # 2. cust_tier_cd inversion trap (1=Enterprise VIP vs 3=Standard!)
        tier_audit = pd.read_sql_query(
            """
            SELECT
              c.cust_tier_cd,
              COUNT(DISTINCT c.customer_id) AS customers,
              ROUND(AVG(v.net_lifetime_spend_usd), 2) AS avg_clean_ltv_usd,
              ROUND(SUM(v.net_lifetime_spend_usd), 2) AS total_clean_revenue_usd,
              ROUND(AVG(c.churned) * 100, 2) AS churn_rate_pct
            FROM customers c
            JOIN v_customer_churn_features v ON c.customer_id = v.customer_id
            GROUP BY c.cust_tier_cd
            ORDER BY c.cust_tier_cd
            """,
            conn,
        )

        # 3. chnl_src_id undocumented integer codes
        chnl_audit = pd.read_sql_query(
            """
            SELECT
              chnl_src_id,
              COUNT(*) AS customers,
              ROUND(AVG(churned) * 100, 2) AS churn_rate_pct
            FROM customers
            GROUP BY chnl_src_id
            ORDER BY chnl_src_id
            """,
            conn,
        )
    finally:
        conn.close()

    # Exact schema metadata catalog (mirroring BigQuery INFORMATION_SCHEMA check in notebook)
    metadata_audit = [
        {
            "table_name": "customers",
            "column_name": "cust_tier_cd",
            "data_type": "INTEGER",
            "raw_description": "MISSING SEMANTIC DESCRIPTION",
            "verified_meaning": "Customer loyalty tier: 1 = Enterprise VIP, 2 = Gold, 3 = Standard (verified in generate_auraretail_data.py)",
            "risk_if_undocumented": "Agent/analyst may assume higher number = higher tier (3=VIP), inverting revenue & retention targeting!",
        },
        {
            "table_name": "customers",
            "column_name": "chnl_src_id",
            "data_type": "INTEGER",
            "raw_description": "MISSING SEMANTIC DESCRIPTION",
            "verified_meaning": "Acquisition source code: 10 = Organic, 20 = Paid, 30 = Referral, 40 = Partner",
            "risk_if_undocumented": "Undocumented integer IDs may be treated as continuous numeric features instead of categorical codes.",
        },
        {
            "table_name": "orders",
            "column_name": "rev_adj_flg",
            "data_type": "TEXT",
            "raw_description": "MISSING SEMANTIC DESCRIPTION",
            "verified_meaning": "Revenue adjustment flag: 'Y' = returned / adjusted / chargeback; 'N' = clean valid order",
            "risk_if_undocumented": f"Naive SUM(net_amount_usd) overstates revenue by ${overstatement_usd:,.2f} (+{overstatement_pct:.2f}%).",
        },
        {
            "table_name": "orders",
            "column_name": "net_amount_usd",
            "data_type": "REAL",
            "raw_description": "MISSING SEMANTIC DESCRIPTION",
            "verified_meaning": "gross_amount_usd - discount_usd; contains 78 negative data-entry glitches & 34 bulk outliers > $3,000",
            "risk_if_undocumented": "Unfiltered averages and revenue totals get distorted by glitches and B2B spikes.",
        },
        {
            "table_name": "external_policy",
            "column_name": "refund_policy.pdf",
            "data_type": "UNSTRUCTURED_DOC",
            "raw_description": "NOT IN SQL DATABASE",
            "verified_meaning": "External policy defining VIP exception eligibility (referenced in Prompt 6 / Stage 8)",
            "risk_if_undocumented": "SQL-only agents cannot answer policy-dependent questions like 'eligible for refund exception'.",
        },
    ]

    tier_1_rev = float(tier_audit.loc[tier_audit["cust_tier_cd"] == 1, "total_clean_revenue_usd"].iloc[0])
    tier_3_rev = float(tier_audit.loc[tier_audit["cust_tier_cd"] == 3, "total_clean_revenue_usd"].iloc[0])

    result = {
        "revenue_semantics_impact": {
            **rev_audit,
            "naive_overstatement_usd": overstatement_usd,
            "naive_overstatement_pct": overstatement_pct,
        },
        "cust_tier_cd_distribution": tier_audit.to_dict(orient="records"),
        "cust_tier_cd_inversion_risk": {
            "tier_1_enterprise_vip_total_rev_usd": tier_1_rev,
            "tier_3_standard_total_rev_usd": tier_3_rev,
            "wrong_assumption_impact_avg_ltv_delta_usd": round(
                float(
                    tier_audit.loc[tier_audit["cust_tier_cd"] == 1, "avg_clean_ltv_usd"].iloc[0]
                    - tier_audit.loc[tier_audit["cust_tier_cd"] == 3, "avg_clean_ltv_usd"].iloc[0]
                ),
                2,
            ),
        },
        "chnl_src_id_distribution": chnl_audit.to_dict(orient="records"),
        "metadata_audit_rows": metadata_audit,
    }

    pd.DataFrame(metadata_audit).to_csv(OUT / "stage7_semantic_gap_audit.csv", index=False)
    (OUT / "stage7_semantic_gap_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("=== Stage 7: Semantic Gap Audit Complete ===")
    print(f"Naive SUM(net_amount_usd)           : ${rev_audit['naive_total_revenue_usd']:,.2f}")
    print(f"Governed Clean Net Revenue          : ${rev_audit['governed_clean_net_revenue_usd']:,.2f}")
    print(f"Overstatement from missing rules    : ${overstatement_usd:,.2f} (+{overstatement_pct:.2f}%)")
    print(f"  - Adjusted orders (rev_adj_flg='Y'): {int(rev_audit['adjusted_orders_count']):,} rows (${rev_audit['adjusted_orders_revenue_usd']:,.2f})")
    print(f"  - Negative glitches (< 0)          : {int(rev_audit['negative_glitches_count']):,} rows (${rev_audit['negative_glitches_sum_usd']:,.2f})")
    print("\ncust_tier_cd Audit (1=Enterprise VIP, 2=Gold, 3=Standard):")
    print(tier_audit.to_string(index=False))
    print("\nchnl_src_id Audit (10=Organic, 20=Paid, 30=Referral, 40=Partner):")
    print(chnl_audit.to_string(index=False))
    print("\nDocumented Metadata Gaps:", len(metadata_audit), "items -> saved to local/outputs/stage7_semantic_gap_audit.csv")
    return result


if __name__ == "__main__":
    run_semantic_audit()
