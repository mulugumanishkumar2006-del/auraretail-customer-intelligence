#!/usr/bin/env python3
"""Stage 1: Verify generated AuraRetail CSVs (schemas, row counts, data quality)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "generated"


def main() -> None:
    files = {
        "customers": ("customers.csv", "customer_id"),
        "orders": ("orders.csv", "order_id"),
        "support_tickets": ("support_tickets.csv", "ticket_id"),
        "web_events": ("web_events.csv", "event_id"),
        "campaigns": ("sample_marketing_campaigns.csv", "campaign_id"),
    }

    customers_df = pd.read_csv(GEN / "customers.csv")
    valid_cust_ids = set(customers_df["customer_id"])

    for name, (fname, pk) in files.items():
        path = GEN / fname
        df = pd.read_csv(path)
        size_kb = path.stat().st_size / 1024
        print(f"=== {name} ({fname} | {size_kb:,.1f} KB) ===")
        print(
            f"Rows: {len(df):,} | Cols: {df.shape[1]} | "
            f"Duplicate {pk}: {int(df[pk].duplicated().sum())} | "
            f"Full dup rows: {int(df.duplicated().sum())}"
        )
        for col in df.columns:
            nulls = int(df[col].isna().sum())
            pct = (nulls / len(df) * 100.0) if len(df) else 0.0
            print(
                f"  {col:22s} dtype={str(df[col].dtype):8s} "
                f"nulls={nulls:4d} ({pct:4.1f}%) nunique={df[col].nunique():6d}"
            )

        if name == "customers":
            print(
                f"  churned rate: {df['churned'].mean():.4f} | "
                f"counts: {df['churned'].value_counts().sort_index().to_dict()}"
            )
            print(f"  cust_tier_cd counts: {df['cust_tier_cd'].value_counts().sort_index().to_dict()}")
            print(f"  chnl_src_id counts: {df['chnl_src_id'].value_counts().sort_index().to_dict()}")
            print(f"  signup_date range: {df['signup_date'].min()} -> {df['signup_date'].max()}")
            print(f"  region counts: {df['region'].value_counts().to_dict()}")
        elif name == "orders":
            neg_gross = int((df["gross_amount_usd"] < 0).sum())
            neg_net = int((df["net_amount_usd"] < 0).sum())
            s = df["net_amount_usd"]
            orphans = int((~df["customer_id"].isin(valid_cust_ids)).sum())
            print(f"  order_date range: {df['order_date'].min()} -> {df['order_date'].max()}")
            print(f"  negative gross_amount_usd: {neg_gross} | negative net_amount_usd: {neg_net}")
            print(
                f"  net_amount_usd min={s.min():.2f} p50={s.median():.2f} "
                f"p99={s.quantile(0.99):.2f} max={s.max():.2f}"
            )
            print(f"  rev_adj_flg counts: {df['rev_adj_flg'].value_counts().to_dict()}")
            print(f"  orphan customer_ids: {orphans}")
        elif name == "support_tickets":
            orphans = int((~df["customer_id"].isin(valid_cust_ids)).sum())
            print(f"  created_date range: {df['created_date'].min()} -> {df['created_date'].max()}")
            print(f"  is_escalated counts: {df['is_escalated'].value_counts().sort_index().to_dict()}")
            print(
                f"  csat_score min={df['csat_score'].min():.1f} "
                f"max={df['csat_score'].max():.1f} mean={df['csat_score'].mean():.2f}"
            )
            print(f"  orphan customer_ids: {orphans}")
        elif name == "web_events":
            orphans = int((~df["customer_id"].isin(valid_cust_ids)).sum())
            print(f"  event_timestamp range: {df['event_timestamp'].min()} -> {df['event_timestamp'].max()}")
            print(f"  event_type counts: {df['event_type'].value_counts().to_dict()}")
            print(f"  orphan customer_ids: {orphans}")
        print()

    tracked = (ROOT / "data" / "sample_marketing_campaigns.csv").read_text(encoding="utf-8").strip()
    generated = (GEN / "sample_marketing_campaigns.csv").read_text(encoding="utf-8").strip()
    print(f"campaigns CSV matches tracked sample_marketing_campaigns.csv: {tracked == generated}")


if __name__ == "__main__":
    main()
