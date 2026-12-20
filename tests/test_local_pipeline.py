#!/usr/bin/env python3
"""Automated verification tests for the canonical local ($0) AuraRetail pipeline."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "data" / "generated"
OUT = ROOT / "local" / "outputs"


def test_stage1_and_stage2_sqlite() -> None:
    db_path = GEN / "auraretail.db"
    assert db_path.exists() and db_path.stat().st_size > 0, "Missing SQLite DB"

    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 5000
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 29300
        assert conn.execute("SELECT COUNT(*) FROM support_tickets").fetchone()[0] == 2493
        assert conn.execute("SELECT COUNT(*) FROM web_events").fetchone()[0] == 43614
        assert conn.execute("SELECT COUNT(*) FROM v_customer_churn_features").fetchone()[0] == 5000
        assert conn.execute("SELECT COUNT(*) FROM v_daily_region_revenue").fetchone()[0] == 1415

        r1 = conn.execute("SELECT ROUND(SUM(net_lifetime_spend_usd), 2) FROM v_customer_churn_features").fetchone()[0]
        r2 = conn.execute("SELECT ROUND(SUM(daily_net_revenue), 2) FROM v_daily_region_revenue").fetchone()[0]
        assert abs(r1 - r2) < 0.01 and abs(r1 - 5320722.41) < 0.01, f"Revenue mismatch: {r1} vs {r2}"
    finally:
        conn.close()
    print("[PASS] Stage 1-2 CSVs, SQLite tables, and reconciled views ($5,320,722.41)")


def test_stage3_canonical_eda() -> None:
    eda = OUT / "eda"
    charts = sorted(p.name for p in eda.glob("*.png"))
    assert len(charts) == 6, f"Expected 6 EDA charts, got {len(charts)}"
    assert (eda / "EDA_REPORT.md").exists()
    summary = json.loads((eda / "eda_comprehensive_summary.json").read_text(encoding="utf-8"))
    assert summary["campaign_merge_audit"]["rows_after_left_join"] == 5000
    assert summary["campaign_merge_audit"]["unmatched_non_null_campaign_ids"] == []
    print("[PASS] Stage 3 canonical EDA (6 charts, report, campaign join verified)")


def test_stage4_canonical_churn() -> None:
    ch = OUT / "churn"
    required = [
        "train_churn_model.py", "churn_metrics.json", "churn_model_pipeline.joblib",
        "confusion_matrix.csv", "confusion_matrix.png", "roc_curve.png",
        "precision_recall_curve.png", "feature_importance.csv", "feature_importance.png",
        "threshold_comparison.csv", "threshold_comparison.png", "high_risk_customers.csv",
        "CHURN_MODEL_REPORT.md",
    ]
    for f in required:
        p = ch / f
        assert p.exists() and p.stat().st_size > 0, f"Missing Stage 4 artifact: {p}"

    metrics = json.loads((ch / "churn_metrics.json").read_text(encoding="utf-8"))
    assert "customer_id" not in metrics["features_used_full_bqml_mirror"]
    assert "churned" not in metrics["features_used_full_bqml_mirror"]
    assert "OOF" in metrics["split_protocol"]["threshold_tuned_on"]
    auc = metrics["held_out_test_selected_model_tuned"]["roc_auc"]
    assert 0.80 <= auc <= 0.99, f"Unexpected held-out ROC-AUC: {auc}"

    pipe = joblib.load(ch / "churn_model_pipeline.joblib")
    conn = sqlite3.connect(f"file:{(GEN / 'auraretail.db').as_posix()}?mode=ro", uri=True)
    sample = pd.read_sql_query("SELECT * FROM v_customer_churn_features LIMIT 10", conn)
    conn.close()
    probs = pipe.predict_proba(sample)[:, 1]
    assert all(0.0 <= float(p) <= 1.0 for p in probs)
    print(f"[PASS] Stage 4 canonical churn pipeline (13 files, reload OK, test ROC-AUC={auc:.4f})")


def test_stage5_canonical_forecasting() -> None:
    fc_dir = OUT / "forecasting"
    required = [
        "forecast_revenue.py", "prepared_daily_revenue.csv", "model_comparison.csv",
        "forecast_results.csv", "forecast_metrics.json", "REVENUE_FORECAST_REPORT.md",
        "01_historical_daily_revenue.png", "02_monthly_revenue_trend.png",
        "03_actual_vs_predicted_test.png", "04_forecast_with_intervals.png",
        "05_regional_revenue_contribution.png", "06_category_revenue_contribution.png",
    ]
    for f in required:
        p = fc_dir / f
        assert p.exists() and p.stat().st_size > 0, f"Missing Stage 5 artifact: {p}"

    fm = json.loads((fc_dir / "forecast_metrics.json").read_text(encoding="utf-8"))
    # G-04 verified: regional & category clean_orders match exactly (26,363)
    reg_clean = sum(r["clean_orders"] for r in fm["regional_contribution"])
    cat_clean = sum(c["clean_orders"] for c in fm["category_contribution"])
    assert reg_clean == cat_clean == 26363, f"clean_orders mismatch: reg={reg_clean}, cat={cat_clean}"
    # G-01 verified: LATAM no longer selects single-day Naive_LastValue
    for sname, info in fm["model_selection_summary"].items():
        assert info["selected_by_val_rmse"] != "Naive_LastValue", f"{sname} selected Naive_LastValue!"
    print(f"[PASS] Stage 5 canonical forecasting (12 files, clean_orders=26,363 consistent, no Naive_LastValue selected)")


def test_stage6_canonical_segmentation() -> None:
    seg = OUT / "segmentation"
    required = [
        "segment_customers.py", "processed_customer_features.csv", "customer_cluster_assignments.csv",
        "cluster_profiles.csv", "k_selection_metrics.csv", "pca_explained_variance.csv",
        "segmentation_pipeline.joblib", "segmentation_metrics.json", "SEGMENTATION_REPORT.md",
        "01_elbow_curve.png", "02_silhouette_comparison.png", "03_pca_explained_variance.png",
        "04_pca_2d_clusters.png", "05_cluster_sizes.png", "06_segment_profile_comparison.png",
        "07_revenue_contribution_by_cluster.png",
    ]
    for f in required:
        p = seg / f
        assert p.exists() and p.stat().st_size > 0, f"Missing Stage 6 artifact: {p}"

    bundle = joblib.load(seg / "segmentation_pipeline.joblib")
    assert "churned" not in bundle["features"] and "customer_id" not in bundle["features"]
    assign = pd.read_csv(seg / "customer_cluster_assignments.csv")
    assert len(assign) == 5000 and assign["customer_id"].nunique() == 5000
    assert int(assign["cluster_id"].isna().sum()) == 0
    print(f"[PASS] Stage 6 canonical segmentation (16 files, {bundle['chosen_space']} K={bundle['chosen_k']}, 5,000 unique customers)")


def test_stage7_audit_and_docs() -> None:
    aud = OUT / "semantic_audit"
    for f in [
        "SEMANTIC_GAP_AUDIT.md", "gap_register.csv", "stage_compliance_matrix.csv",
        "reproducibility_checklist.csv", "audit_summary.json", "recommended_remediation_plan.md",
    ]:
        p = aud / f
        assert p.exists() and p.stat().st_size > 0, f"Missing Stage 7 artifact: {p}"
    assert (ROOT / "local" / "requirements-local.txt").exists()
    assert (ROOT / "local" / "data_dictionary.md").exists()
    assert (ROOT / "local" / "README.md").exists()
    print("[PASS] Stage 7 audit deliverables + local docs/requirements verified")


def main() -> None:
    test_stage1_and_stage2_sqlite()
    test_stage3_canonical_eda()
    test_stage4_canonical_churn()
    test_stage5_canonical_forecasting()
    test_stage6_canonical_segmentation()
    test_stage7_audit_and_docs()
    print("\nALL CANONICAL LOCAL PIPELINE TESTS PASSED!")


if __name__ == "__main__":
    main()
