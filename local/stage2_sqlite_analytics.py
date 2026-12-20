#!/usr/bin/env python3
"""Stage 2: Load AuraRetail CSVs into local SQLite and mirror sql/01_create_analytics_views.sql.

SQLite equivalents for BigQuery SQL functions:
  - COUNTIF(cond)                  -> SUM(CASE WHEN cond THEN 1 ELSE 0 END)
  - SAFE_DIVIDE(a, b)              -> CASE WHEN b = 0 THEN NULL ELSE CAST(a AS REAL) / b END
  - DATE_DIFF(DATE '2026-10-31', d, DAY) -> CAST(julianday('2026-10-31') - julianday(d) AS INTEGER)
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


def build_sqlite_db() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    try:
        tables = {
            "customers": GEN / "customers.csv",
            "orders": GEN / "orders.csv",
            "support_tickets": GEN / "support_tickets.csv",
            "web_events": GEN / "web_events.csv",
            "marketing_campaigns": GEN / "sample_marketing_campaigns.csv",
        }

        row_counts = {}
        for tbl, csv_path in tables.items():
            # Keep empty strings as NULL to match BigQuery CSV ingestion semantics
            df = pd.read_csv(csv_path)
            df.to_sql(tbl, conn, if_exists="replace", index=False)
            row_counts[tbl] = int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])

        # Create indexes on join keys for fast view queries
        conn.executescript(
            """
            CREATE INDEX idx_customers_id ON customers(customer_id);
            CREATE INDEX idx_orders_cust ON orders(customer_id);
            CREATE INDEX idx_orders_date ON orders(order_date);
            CREATE INDEX idx_tickets_cust ON support_tickets(customer_id);
            CREATE INDEX idx_events_cust ON web_events(customer_id);
            """
        )

        # Execute standalone SQLite-compatible view script (original sql/ file preserved verbatim)
        sqlite_sql_path = ROOT / "local" / "sql" / "01_create_analytics_views_sqlite.sql"
        conn.executescript(sqlite_sql_path.read_text(encoding="utf-8"))

        # Verify views
        c360 = pd.read_sql_query("SELECT * FROM v_customer_churn_features", conn)
        daily_rev = pd.read_sql_query("SELECT * FROM v_daily_region_revenue ORDER BY order_date, region", conn)

        # Sanity assertions
        assert len(c360) == row_counts["customers"], "v_customer_churn_features lost or duplicated rows!"
        assert c360["customer_id"].nunique() == row_counts["customers"], "Duplicate customer_id in view!"
        assert int(c360.isna().sum().sum()) == 0, f"Unexpected NULLs in v_customer_churn_features: {c360.isna().sum().to_dict()}"
        assert int(c360["total_orders"].sum()) == row_counts["orders"], "Order join total mismatch!"
        assert int(c360["total_tickets"].sum()) == row_counts["support_tickets"], "Ticket join total mismatch!"
        assert int(c360["web_events_90d"].sum()) == row_counts["web_events"], "Event join total mismatch!"

        # Regional summary query (mirrors 9:00 AM Data Canvas join)
        region_summary = pd.read_sql_query(
            """
            SELECT
              region,
              COUNT(*) AS customers,
              ROUND(SUM(net_lifetime_spend_usd), 2) AS total_clean_net_revenue_usd,
              ROUND(AVG(net_lifetime_spend_usd), 2) AS avg_ltv_usd,
              ROUND(AVG(churned) * 100, 2) AS churn_rate_pct,
              ROUND(AVG(return_rate) * 100, 2) AS avg_return_rate_pct
            FROM v_customer_churn_features
            GROUP BY region
            ORDER BY total_clean_net_revenue_usd DESC
            """,
            conn,
        )

        tier_summary = pd.read_sql_query(
            """
            SELECT
              cust_tier_cd,
              COUNT(*) AS customers,
              ROUND(AVG(net_lifetime_spend_usd), 2) AS avg_ltv_usd,
              ROUND(AVG(churned) * 100, 2) AS churn_rate_pct
            FROM v_customer_churn_features
            GROUP BY cust_tier_cd
            ORDER BY cust_tier_cd
            """,
            conn,
        )

        # Save materialized view snapshots for inspection/downstream speed
        c360.to_csv(OUT / "v_customer_churn_features.csv", index=False)
        daily_rev.to_csv(OUT / "v_daily_region_revenue.csv", index=False)

        summary = {
            "db_path": str(DB_PATH.relative_to(ROOT)),
            "table_row_counts": row_counts,
            "v_customer_churn_features": {
                "rows": int(len(c360)),
                "columns": list(c360.columns),
                "null_cells": int(c360.isna().sum().sum()),
                "total_orders_reconciled": int(c360["total_orders"].sum()),
                "total_tickets_reconciled": int(c360["total_tickets"].sum()),
                "total_web_events_reconciled": int(c360["web_events_90d"].sum()),
                "total_clean_net_revenue_usd": round(float(c360["net_lifetime_spend_usd"].sum()), 2),
                "churn_rate": round(float(c360["churned"].mean()), 4),
            },
            "v_daily_region_revenue": {
                "rows": int(len(daily_rev)),
                "date_min": str(daily_rev["order_date"].min()),
                "date_max": str(daily_rev["order_date"].max()),
                "regions": sorted(daily_rev["region"].unique().tolist()),
                "total_daily_net_revenue_usd": round(float(daily_rev["daily_net_revenue"].sum()), 2),
            },
            "region_summary": region_summary.to_dict(orient="records"),
            "tier_summary": tier_summary.to_dict(orient="records"),
        }

        # Reconcile total revenue between the two views
        rev_diff = abs(
            summary["v_customer_churn_features"]["total_clean_net_revenue_usd"]
            - summary["v_daily_region_revenue"]["total_daily_net_revenue_usd"]
        )
        summary["revenue_reconciliation_diff_usd"] = round(rev_diff, 2)
        assert rev_diff < 1.0, f"Revenue mismatch between views: {rev_diff}"

        (OUT / "stage2_sqlite_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        print("=== Stage 2: SQLite Database & Views Built ===")
        print(f"DB: {DB_PATH} ({DB_PATH.stat().st_size / (1024*1024):.2f} MB)")
        print("Table row counts:", row_counts)
        print(f"v_customer_churn_features: {len(c360):,} rows x {c360.shape[1]} cols | NULL cells: {summary['v_customer_churn_features']['null_cells']}")
        print(f"  Reconciled orders={summary['v_customer_churn_features']['total_orders_reconciled']:,}, tickets={summary['v_customer_churn_features']['total_tickets_reconciled']:,}, events={summary['v_customer_churn_features']['total_web_events_reconciled']:,}")
        print(f"v_daily_region_revenue: {len(daily_rev):,} rows ({summary['v_daily_region_revenue']['date_min']} -> {summary['v_daily_region_revenue']['date_max']})")
        print(f"  Total clean net revenue (both views reconciled, diff=${rev_diff:.2f}): ${summary['v_customer_churn_features']['total_clean_net_revenue_usd']:,.2f}")
        print("\nRegional Summary (Data Canvas Equivalent):")
        print(region_summary.to_string(index=False))
        print("\nTier Summary (cust_tier_cd):")
        print(tier_summary.to_string(index=False))
        return summary
    finally:
        conn.close()


if __name__ == "__main__":
    build_sqlite_db()
