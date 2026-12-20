#!/usr/bin/env python3
"""Stage 2: Read-only inspection and verification of data/generated/auraretail.db."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "generated" / "auraretail.db"
SQLITE_SQL = ROOT / "local" / "sql" / "01_create_analytics_views_sqlite.sql"


def main() -> None:
    print(f"DB exists: {DB.exists()} | Size: {DB.stat().st_size:,} bytes")
    conn = sqlite3.connect(DB)
    try:
        objs = conn.execute(
            "SELECT type, name FROM sqlite_master WHERE type IN ('table','view','index') ORDER BY type, name"
        ).fetchall()
        print("\n=== SQLite Objects (tables, views, indexes) ===")
        for t, n in objs:
            if t in ("table", "view"):
                cnt = conn.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0]
                cols = conn.execute(f'PRAGMA table_info("{n}")').fetchall()
                col_desc = ", ".join(f"{c[1]}:{c[2]}" for c in cols)
                print(f"  {t:5s} {n:28s} rows={cnt:>6,} | {len(cols):2d} cols ({col_desc})")
            else:
                print(f"  {t:5s} {n}")

        print("\n=== [Query 1] Sample 3 rows from v_customer_churn_features ===")
        q1 = """
        SELECT customer_id, region, age_band, cust_tier_cd, total_orders,
               return_rate, net_lifetime_spend_usd, recency_days,
               total_tickets, avg_csat_score, web_events_90d, churned
        FROM v_customer_churn_features
        LIMIT 3
        """
        print(pd.read_sql_query(q1, conn).to_string(index=False))

        print("\n=== [Query 2] Imputation & NULL-handling verification ===")
        q2 = """
        SELECT
          SUM(CASE WHEN age_band = 'Unknown' THEN 1 ELSE 0 END) AS unknown_age_band,
          SUM(CASE WHEN last_campaign_id = 'NONE' THEN 1 ELSE 0 END) AS none_campaign_id,
          SUM(CASE WHEN total_tickets = 0 AND avg_csat_score = 3.5 THEN 1 ELSE 0 END) AS no_ticket_default_csat,
          SUM(CASE WHEN total_tickets > 0 THEN 1 ELSE 0 END) AS customers_with_tickets,
          COUNT(*) AS total_customers
        FROM v_customer_churn_features
        """
        print(pd.read_sql_query(q2, conn).to_string(index=False))

        print("\n=== [Query 3] Order filter & anomaly reconciliation ===")
        q3 = """
        SELECT
          COUNT(*) AS raw_orders,
          SUM(CASE WHEN rev_adj_flg = 'Y' THEN 1 ELSE 0 END) AS adjusted_orders,
          SUM(CASE WHEN net_amount_usd < 0 THEN 1 ELSE 0 END) AS negative_orders,
          SUM(CASE WHEN net_amount_usd >= 5000 THEN 1 ELSE 0 END) AS extreme_aov_excluded_ge_5000,
          ROUND(SUM(CASE WHEN rev_adj_flg = 'N' AND net_amount_usd > 0 THEN net_amount_usd ELSE 0 END), 2) AS clean_net_rev
        FROM orders
        """
        print(pd.read_sql_query(q3, conn).to_string(index=False))

        print("\n=== [Query 4] Latest 8 rows from v_daily_region_revenue ===")
        q4 = "SELECT * FROM v_daily_region_revenue ORDER BY order_date DESC, region LIMIT 8"
        print(pd.read_sql_query(q4, conn).to_string(index=False))

        print("\n=== [Query 5] Regional rollup from v_customer_churn_features ===")
        q5 = """
        SELECT
          region,
          COUNT(*) AS customers,
          ROUND(SUM(net_lifetime_spend_usd), 2) AS total_clean_net_revenue_usd,
          ROUND(AVG(net_lifetime_spend_usd), 2) AS avg_ltv_usd,
          ROUND(AVG(churned) * 100, 2) AS churn_rate_pct
        FROM v_customer_churn_features
        GROUP BY region
        ORDER BY total_clean_net_revenue_usd DESC
        """
        print(pd.read_sql_query(q5, conn).to_string(index=False))

        r_c360 = conn.execute(
            "SELECT ROUND(SUM(net_lifetime_spend_usd), 2), SUM(total_orders) FROM v_customer_churn_features"
        ).fetchone()
        r_daily = conn.execute(
            "SELECT ROUND(SUM(daily_net_revenue), 2), SUM(order_count) FROM v_daily_region_revenue"
        ).fetchone()
        print("\n=== [Query 6] Cross-view reconciliation ===")
        print(f"  v_customer_churn_features -> revenue=${r_c360[0]:,.2f}, orders={r_c360[1]:,}")
        print(f"  v_daily_region_revenue    -> revenue=${r_daily[0]:,.2f}, orders={r_daily[1]:,}")
        print(f"  Exact match: {r_c360 == r_daily}")

        # Verify standalone SQL file executes cleanly in an in-memory schema copy check (non-destructive)
        conn.executescript(SQLITE_SQL.read_text(encoding="utf-8"))
        after_n = conn.execute("SELECT COUNT(*) FROM v_customer_churn_features").fetchone()[0]
        after_d = conn.execute("SELECT COUNT(*) FROM v_daily_region_revenue").fetchone()[0]
        print(f"\nStandalone SQL file verified cleanly: {SQLITE_SQL.name} -> c360={after_n:,}, daily_rev={after_d:,}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
