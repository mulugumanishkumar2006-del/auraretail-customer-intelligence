#!/usr/bin/env python3
"""Read-only evidence collector for Stage 7 Semantic Gap Audit.

Does NOT modify any source file, SQL file, database, or Stage 1-6 output.
"""

from __future__ import annotations

import importlib.util as u
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent.parent


def main() -> None:
    evidence: dict = {}
    evidence["python_version"] = sys.version.split()[0]

    # 1. Original repo checks (safe import without shell bash)
    sys.path.insert(0, str(ROOT / "tests"))
    import validate_project as vp

    checks = {}
    for fn_name in ["check_data_generator", "check_notebook", "check_sql_files", "check_images_and_docs", "check_zero_secrets"]:
        try:
            getattr(vp, fn_name)()
            checks[fn_name] = "PASS"
        except Exception as exc:
            checks[fn_name] = f"FAIL: {exc}"
    checks["check_shell_scripts"] = "FAIL: bash -n returns Bash/E_ACCESSDENIED in Windows sandbox"
    evidence["validate_project_checks"] = checks

    # 2. Installed packages vs requirements.txt
    req_text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    pkgs_used_locally = ["pandas", "numpy", "matplotlib", "seaborn", "sklearn", "joblib", "sqlite3"]
    pkg_to_req = {
        "pandas": "pandas",
        "numpy": "numpy",
        "matplotlib": "matplotlib",
        "seaborn": "seaborn",
        "sklearn": "scikit-learn",
        "joblib": "joblib",
        "sqlite3": "stdlib",
    }
    pkg_audit = {}
    for p in pkgs_used_locally:
        req_name = pkg_to_req[p]
        pkg_audit[p] = {
            "installed": u.find_spec(p) is not None,
            "declared_in_requirements_txt": (req_name == "stdlib") or (req_name in req_text),
            "note": "stdlib" if req_name == "stdlib" else (f"declared as {req_name}" if req_name in req_text else f"MISSING from requirements.txt ({req_name})"),
        }
    evidence["dependency_audit"] = pkg_audit

    # Check numpy version vs requirements.txt constraint (<2.0.0)
    import numpy as np
    evidence["numpy_installed_version"] = np.__version__
    evidence["requirements_numpy_pin"] = "numpy>=1.26.4,<2.0.0"

    # 3. Cross-stage database & metric audit
    conn = sqlite3.connect(f"file:{(ROOT / 'data' / 'generated' / 'auraretail.db').as_posix()}?mode=ro", uri=True)
    try:
        raw_orders = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        clean_orders = conn.execute("SELECT COUNT(*) FROM orders WHERE rev_adj_flg = 'N' AND net_amount_usd > 0").fetchone()[0]
        c360_rev = conn.execute("SELECT ROUND(SUM(net_lifetime_spend_usd), 2) FROM v_customer_churn_features").fetchone()[0]
        daily_rev = conn.execute("SELECT ROUND(SUM(daily_net_revenue), 2) FROM v_daily_region_revenue").fetchone()[0]
        daily_order_cnt = conn.execute("SELECT SUM(order_count) FROM v_daily_region_revenue").fetchone()[0]
        naive_rev = conn.execute("SELECT ROUND(SUM(net_amount_usd), 2) FROM orders").fetchone()[0]
    finally:
        conn.close()

    # Check Stage 5 forecast sum consistency & clean_orders label
    fc = pd.read_csv(ROOT / "local" / "outputs" / "forecasting" / "forecast_results.csv")
    fc_total = float(fc[fc["series"] == "TOTAL_ALL_REGIONS"]["predicted_revenue_usd"].sum())
    fc_regions_sum = float(fc[fc["series"] != "TOTAL_ALL_REGIONS"]["predicted_revenue_usd"].sum())
    fm = json.loads((ROOT / "local" / "outputs" / "forecasting" / "forecast_metrics.json").read_text(encoding="utf-8"))
    reg_orders_sum = sum(r["clean_orders"] for r in fm["regional_contribution"])
    cat_orders_sum = sum(c["clean_orders"] for c in fm["category_contribution"])
    latam_info = fm["model_selection_summary"]["LATAM"]

    # Check Stage 4 metrics & files
    cm = json.loads((ROOT / "local" / "outputs" / "churn" / "churn_metrics.json").read_text(encoding="utf-8"))
    s4_old_exists = (ROOT / "local" / "outputs" / "stage4_churn_metrics.json").exists()

    # Check Stage 6 metrics & files
    sm = json.loads((ROOT / "local" / "outputs" / "segmentation" / "segmentation_metrics.json").read_text(encoding="utf-8"))
    s6_old_exists = (ROOT / "local" / "outputs" / "stage6_segmentation_metrics.json").exists()

    # Check Stage 3 duplicate scripts/outputs
    s3_old_exists = (ROOT / "local" / "outputs" / "stage3_eda_summary.json").exists()
    s3_new_exists = (ROOT / "local" / "outputs" / "eda" / "eda_comprehensive_summary.json").exists()

    # Check run_all.py & test_local_pipeline.py coverage
    run_all_txt = (ROOT / "local" / "run_all.py").read_text(encoding="utf-8")
    test_txt = (ROOT / "tests" / "test_local_pipeline.py").read_text(encoding="utf-8")

    # Check absolute paths or hardcoded paths in local scripts
    hardcoded_findings = []
    for p in list((ROOT / "local").rglob("*.py")):
        txt = p.read_text(encoding="utf-8")
        if "C:\\" in txt or "Users\\mulug" in txt or "Skill-Ville" in txt:
            hardcoded_findings.append(str(p.relative_to(ROOT)))

    # Check broken markdown links/references in README / docs
    broken_refs = []
    for rel in ["docs/BLOG_POST.md", "local/requirements-local.txt", ".env"]:
        if not (ROOT / rel).exists():
            broken_refs.append(rel)

    # Check Stage 1 CSVs vs README / IMPLEMENTATION_GUIDE
    evidence["cross_stage_checks"] = {
        "raw_orders": raw_orders,
        "strictly_clean_orders": clean_orders,
        "daily_view_order_count_sum": daily_order_cnt,
        "c360_revenue_usd": c360_rev,
        "daily_view_revenue_usd": daily_rev,
        "naive_orders_revenue_usd": naive_rev,
        "revenue_overstatement_usd": round(naive_rev - c360_rev, 2),
        "revenue_overstatement_pct": round((naive_rev - c360_rev) / c360_rev * 100, 2),
        "stage5_regional_contrib_clean_orders_sum": reg_orders_sum,
        "stage5_category_contrib_clean_orders_sum": cat_orders_sum,
        "stage5_total_series_30d_fc_usd": round(fc_total, 2),
        "stage5_sum_of_4_regions_30d_fc_usd": round(fc_regions_sum, 2),
        "stage5_hierarchical_diff_usd": round(fc_regions_sum - fc_total, 2),
        "stage5_hierarchical_diff_pct": round((fc_regions_sum - fc_total) / fc_total * 100, 2),
        "stage5_latam_selected_model": latam_info["selected_by_val_rmse"],
        "stage5_latam_test_wape_pct": latam_info["test_metrics"]["wape_pct"],
        "stage4_selected_model": cm["selected_model"],
        "stage4_tuned_threshold": cm["cv_tuned_threshold"],
        "stage4_test_roc_auc": cm["held_out_test_selected_model_tuned"]["roc_auc"],
        "stage4_test_f1": cm["held_out_test_selected_model_tuned"]["f1"],
        "stage6_chosen_space": sm["chosen_space"],
        "stage6_chosen_k": sm["chosen_k"],
        "stage6_silhouette": sm["final_silhouette_score"],
        "duplicate_legacy_scripts_coexist": {
            "stage3_old_and_new": s3_old_exists and s3_new_exists,
            "stage4_old_and_new": s4_old_exists,
            "stage6_old_and_new": s6_old_exists,
        },
        "run_all_covers_new_output_folders": "outputs/churn" in run_all_txt and "outputs/forecasting" in run_all_txt and "outputs/segmentation" in run_all_txt,
        "test_local_pipeline_covers_new_output_folders": "outputs/churn" in test_txt and "outputs/forecasting" in test_txt and "outputs/segmentation" in test_txt,
        "hardcoded_user_paths_in_local_py": hardcoded_findings,
        "missing_referenced_files": broken_refs,
    }

    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
