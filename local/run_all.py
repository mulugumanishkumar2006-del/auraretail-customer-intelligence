#!/usr/bin/env python3
"""Canonical end-to-end runner for the local ($0) AuraRetail pipeline (Stages 1-7)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = ROOT / "local"

STEPS = [
    (
        "Stage 1: Generate Deterministic Dataset",
        [
            sys.executable,
            str(ROOT / "data" / "generate_auraretail_data.py"),
            "--customers", "5000",
            "--seed", "42",
            "--output-dir", str(ROOT / "data" / "generated"),
            "--campaigns-csv", str(ROOT / "data" / "generated" / "sample_marketing_campaigns.csv"),
        ],
    ),
    ("Stage 1: Verify Dataset", [sys.executable, str(LOCAL / "stage1_verify_data.py")]),
    ("Stage 2: Build SQLite DB & Views", [sys.executable, str(LOCAL / "stage2_sqlite_analytics.py")]),
    ("Stage 2: Verify SQLite Views", [sys.executable, str(LOCAL / "stage2_sqlite_verify.py")]),
    ("Stage 3: Comprehensive EDA & Campaign Merge", [sys.executable, str(LOCAL / "stage3_comprehensive_eda.py")]),
    ("Stage 4: Leak-Safe Churn Prediction & XAI", [sys.executable, str(LOCAL / "outputs" / "churn" / "train_churn_model.py")]),
    ("Stage 5: Revenue Forecasting & BI", [sys.executable, str(LOCAL / "outputs" / "forecasting" / "forecast_revenue.py")]),
    ("Stage 6: PCA + K-Means Segmentation", [sys.executable, str(LOCAL / "outputs" / "segmentation" / "segment_customers.py")]),
    ("Stage 7: Read-Only Semantic Audit Checks", [sys.executable, str(LOCAL / "outputs" / "semantic_audit" / "run_audit_checks.py")]),
]


def main() -> None:
    for label, cmd in STEPS:
        print(f"\n{'=' * 72}\n>>> {label}\n{'=' * 72}")
        subprocess.run(cmd, check=True)
    print("\nALL CANONICAL LOCAL AURARETAIL STAGES (1-7) COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
